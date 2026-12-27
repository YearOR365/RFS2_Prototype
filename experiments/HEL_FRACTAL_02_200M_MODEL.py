from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rfs2.reader import RFS2Reader


@dataclass(frozen=True)
class HELFractalConfig:
    context_bytes: int = 256
    width: int = 768
    domain_rank: int = 120
    operator_rank: int = 32

    @property
    def bit_levels(self) -> int:
        return 3

    @property
    def context_levels(self) -> int:
        return int(math.log2(self.context_bytes))

    @property
    def total_levels(self) -> int:
        return self.bit_levels + self.context_levels

    @property
    def domain_positions(self) -> int:
        # One address for each context byte and one address for the target byte.
        return self.context_bytes + 1

    def validate(self) -> None:
        if self.context_bytes < 8 or self.context_bytes & (self.context_bytes - 1):
            raise ValueError("context_bytes must be a power of two and at least 8")
        if self.width < 64 or self.width > 1024:
            raise ValueError("width must be between 64 and 1024")
        if self.domain_rank <= 0 or self.domain_rank > self.width:
            raise ValueError("domain_rank must be in 1..width")
        if self.operator_rank <= 0 or self.operator_rank > self.width:
            raise ValueError("operator_rank must be in 1..width")


class FractalComposer(nn.Module):
    """Shared four-relation operator, recursively reused at every tree node.

    The four source relations are ordered-left, ordered-right, pair interaction
    and carry. The full base kernels are shared across all positions and scales.
    Each scale contributes only a low-rank correction to those shared kernels.
    """

    def __init__(self, width: int, total_levels: int, rank: int) -> None:
        super().__init__()
        self.width = width
        self.total_levels = total_levels
        self.rank = rank

        self.base_kernels = nn.Parameter(torch.empty(4, width, width))
        self.level_left = nn.Parameter(
            torch.empty(total_levels, 4, width, rank)
        )
        self.level_right = nn.Parameter(
            torch.empty(total_levels, 4, rank, width)
        )
        self.level_bias = nn.Parameter(torch.zeros(total_levels, 4, width))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for role in range(4):
            nn.init.xavier_uniform_(self.base_kernels[role])
        nn.init.normal_(self.level_left, mean=0.0, std=0.001)
        nn.init.normal_(self.level_right, mean=0.0, std=0.001)
        nn.init.zeros_(self.level_bias)

    def forward(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        level: int,
    ) -> torch.Tensor:
        if level < 0 or level >= self.total_levels:
            raise ValueError(f"Recursive level {level} is outside the configured graph")
        if left.shape != right.shape or left.shape[-1] != self.width:
            raise ValueError("Fractal child states must have identical [..., width] shapes")

        sources = (
            torch.roll(left, shifts=1, dims=-1),
            torch.roll(right, shifts=3, dims=-1),
            torch.roll(left * right, shifts=5, dims=-1),
            torch.roll(left + right, shifts=7, dims=-1),
        )

        merged = torch.zeros_like(left)
        for role, source in enumerate(sources):
            base = F.linear(source, self.base_kernels[role])
            low_rank_code = torch.matmul(source, self.level_left[level, role])
            correction = torch.matmul(low_rank_code, self.level_right[level, role])
            merged = merged + base + correction + self.level_bias[level, role]

        return torch.tanh(merged)


class HELFractalModel(nn.Module):
    """HEL Fractal 0.2: a recursive, domain-addressed byte model.

    There is no Transformer, attention, BPE, learned 256-row embedding table or
    dense per-context-node operator. Byte leaves reference eight shared source
    domains and receive address-specific low-rank residuals. The same recursive
    composer is reused across the bit tree and the context tree.
    """

    def __init__(self, config: HELFractalConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        width = config.width
        positions = config.domain_positions
        rank = config.domain_rank

        # Eight binary source domains. Each is reused at every context position.
        self.bit_atoms = nn.Parameter(torch.empty(8, 2, width))
        self.bit_base_domains = nn.Parameter(torch.empty(8, width, width))
        self.bit_shared_right = nn.Parameter(torch.empty(8, width, rank))

        # One low-rank left factor per (context-position, bit-lane) address.
        # The right factor is shared by all positions of the same bit-lane.
        self.leaf_domain_left = nn.Parameter(
            torch.empty(positions, 8, width, rank)
        )

        self.composer = FractalComposer(
            width=width,
            total_levels=config.total_levels,
            rank=config.operator_rank,
        )

        # A small derived-byte readout; no independently learned 256-symbol table.
        self.query_gain = nn.Parameter(torch.ones(width))
        self.query_shift = nn.Parameter(torch.full((width,), 0.05))
        self.query_bias = nn.Parameter(torch.zeros(width))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0)))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        width = self.config.width
        with torch.no_grad():
            self.bit_atoms.normal_(mean=0.0, std=0.08)
            for bit_lane in range(8):
                self.bit_base_domains[bit_lane].copy_(torch.eye(width))
                self.bit_base_domains[bit_lane].add_(
                    torch.randn_like(self.bit_base_domains[bit_lane]), alpha=0.002
                )
            self.bit_shared_right.normal_(mean=0.0, std=1.0 / math.sqrt(width))
            self.leaf_domain_left.normal_(mean=0.0, std=0.001)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def config_dict(self) -> dict[str, int]:
        return asdict(self.config)

    def _bits(self, byte_ids: torch.Tensor) -> torch.Tensor:
        if byte_ids.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError("byte_ids must be an integer tensor")
        values = byte_ids.to(dtype=torch.int64)
        if values.device.type == "cpu" and values.numel():
            if int(values.min()) < 0 or int(values.max()) > 255:
                raise ValueError("byte_ids must be in the range 0..255")
        shifts = torch.arange(8, device=values.device, dtype=torch.int64)
        return torch.bitwise_and(
            torch.bitwise_right_shift(values.unsqueeze(-1), shifts), 1
        )

    def _compose_bit_lanes(self, states: torch.Tensor) -> torch.Tensor:
        # states: [..., 8, width], with an ordered least-significant-bit first axis.
        for level in range(self.config.bit_levels):
            states = self.composer(
                states[..., 0::2, :],
                states[..., 1::2, :],
                level=level,
            )
        return states.squeeze(-2)

    def encode_context(self, byte_ids: torch.Tensor) -> torch.Tensor:
        expected = self.config.context_bytes
        if byte_ids.ndim != 2 or byte_ids.shape[1] != expected:
            raise ValueError(
                f"context bytes must have shape [batch, {expected}]"
            )

        bits = self._bits(byte_ids)
        bit_lanes = torch.arange(8, device=byte_ids.device)
        atoms = self.bit_atoms[bit_lanes.view(1, 1, 8), bits]
        # atoms: [batch, context-position, bit-lane, width]

        base = torch.einsum(
            "bpki,koi->bpko",
            atoms,
            self.bit_base_domains,
        )
        shared_code = torch.einsum(
            "bpki,kir->bpkr",
            atoms,
            self.bit_shared_right,
        )
        address_residual = torch.einsum(
            "bpkr,pkor->bpko",
            shared_code,
            self.leaf_domain_left[:expected],
        )

        states = torch.tanh(base + address_residual)
        batch, positions, bit_count, width = states.shape
        states = states.reshape(batch * positions, bit_count, width)
        states = self._compose_bit_lanes(states)
        return states.reshape(batch, positions, width)

    def symbol_prototypes(self, device: torch.device) -> torch.Tensor:
        symbols = torch.arange(256, device=device, dtype=torch.uint8)
        bits = self._bits(symbols)
        bit_lanes = torch.arange(8, device=device)
        atoms = self.bit_atoms[bit_lanes.view(1, 8), bits]

        base = torch.einsum(
            "nki,koi->nko",
            atoms,
            self.bit_base_domains,
        )
        shared_code = torch.einsum(
            "nki,kir->nkr",
            atoms,
            self.bit_shared_right,
        )
        target_residual = torch.einsum(
            "nkr,kor->nko",
            shared_code,
            self.leaf_domain_left[self.config.context_bytes],
        )
        states = torch.tanh(base + target_residual)
        return self._compose_bit_lanes(states)

    def score_nodes(
        self,
        node_states: torch.Tensor,
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        query = torch.tanh(
            node_states * self.query_gain
            + torch.roll(node_states, shifts=7, dims=-1) * self.query_shift
            + self.query_bias
        )
        logits = torch.matmul(query, prototypes.transpose(0, 1))
        scale = torch.exp(self.logit_scale.clamp(math.log(0.5), math.log(32.0)))
        return logits * (scale / math.sqrt(self.config.width))

    def training_loss(
        self,
        windows: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Multi-scale continuation objective for [batch, context_bytes + 1]."""
        expected = self.config.context_bytes + 1
        if windows.ndim != 2 or windows.shape[1] != expected:
            raise ValueError(f"Expected byte windows with shape [batch, {expected}]")
        if windows.dtype != torch.uint8:
            windows = windows.to(dtype=torch.uint8)

        nodes = self.encode_context(windows[:, :-1])
        prototypes = self.symbol_prototypes(nodes.device)
        losses: list[torch.Tensor] = []
        scale_reports: dict[str, torch.Tensor] = {}

        for context_level in range(self.config.context_levels + 1):
            span = 1 << context_level
            targets = windows[:, span::span].to(dtype=torch.long)
            if targets.shape[1] != nodes.shape[1]:
                raise RuntimeError(
                    f"Span {span} has {nodes.shape[1]} nodes but "
                    f"{targets.shape[1]} continuation targets"
                )
            logits = self.score_nodes(nodes, prototypes)
            loss = F.cross_entropy(
                logits.reshape(-1, 256),
                targets.reshape(-1),
            )
            losses.append(loss)
            scale_reports[f"span_{span}"] = loss.detach()

            if context_level < self.config.context_levels:
                nodes = self.composer(
                    nodes[:, 0::2, :],
                    nodes[:, 1::2, :],
                    level=self.config.bit_levels + context_level,
                )

        return torch.stack(losses).mean(), scale_reports

    @torch.no_grad()
    def next_byte_logits(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim != 2 or context.shape[1] != self.config.context_bytes:
            raise ValueError(
                f"context must have shape [batch, {self.config.context_bytes}]"
            )
        nodes = self.encode_context(context.to(dtype=torch.uint8))
        for context_level in range(self.config.context_levels):
            nodes = self.composer(
                nodes[:, 0::2, :],
                nodes[:, 1::2, :],
                level=self.config.bit_levels + context_level,
            )
        prototypes = self.symbol_prototypes(nodes.device)
        return self.score_nodes(nodes, prototypes)[:, 0, :]

    def fractal_graph_manifest(self, version_id: str) -> dict[str, Any]:
        config = self.config
        def tensor_ref(tensor_name: str, region_template: dict[str, Any]) -> dict[str, Any]:
            return {
                "object_id": "hel.fractal.02",
                "version_id": version_id,
                "tensor": tensor_name,
                "region_template": region_template,
                "dtype": "F32",
                "layout": "row_major",
                "digest_ref": "RFS2.tensor_descriptor.raw_sha256",
                "digest_scope": "source_tensor",
            }

        source_ref = tensor_ref(
            "param.bit_base_domains",
            {"bit_lane": "{bit_lane}", "rows": "all", "columns": "all"},
        )

        domain_family = {
            "id": "leaf.bit_source_domains",
            "op": "DOMAIN_REF",
            "address_axes": {
                "context_position": {
                    "start": 0,
                    "stop_exclusive": config.domain_positions,
                    "meaning": "0..context_bytes-1 are context leaves; context_bytes is target prototype leaf",
                },
                "bit_lane": {
                    "start": 0,
                    "stop_exclusive": 8,
                    "bit_order": "least_significant_bit_first",
                },
            },
            "domain_count": config.domain_positions * 8,
            "source": source_ref,
            "transform": {
                "op": "TRANSFORM",
                "kind": "bit_atom_linear_source",
                "source_ref": tensor_ref(
                    "param.bit_atoms",
                    {"bit_lane": "{bit_lane}", "bit_value": "{zero_or_one}"},
                ),
                "execution": "bit_base_domains[bit_lane] @ bit_atom",
            },
            "residual": {
                "op": "LOW_RANK",
                "left_factor_ref": tensor_ref(
                    "param.leaf_domain_left",
                    {
                        "context_position": "{context_position}",
                        "bit_lane": "{bit_lane}",
                        "rows": "all",
                        "columns": "all",
                    },
                ),
                "right_factor_ref": tensor_ref(
                    "param.bit_shared_right",
                    {"bit_lane": "{bit_lane}", "rows": "all", "columns": "all"},
                ),
                "rank": config.domain_rank,
                "execution": "U[position,bit] @ (V[bit].T @ bit_atom)",
                "semantics": "trainable address-specific correction to a shared bit source domain",
            },
            "identity_fields": [
                "object_id",
                "version_id",
                "tensor",
                "region_template",
                "dtype",
                "layout",
                "digest_ref",
            ],
        }

        return {
            "format": "RFS2-FRACTAL-COMPUTE-GRAPH",
            "schema_version": 2,
            "graph_semantics": "HEL-local executor graph; not the .rfsrf wire schema",
            "executor": "HELFractalModel",
            "root": "representation.context_tree",
            "acyclic": True,
            "representation_mode": "recursive_domain_reference_plus_shared_low_rank_residuals",
            "domain_families": [domain_family],
            "operator_domains": {
                "base": {
                    "op": "LEAF",
                    "source_ref": tensor_ref(
                        "param.composer.base_kernels",
                        {"relation_role": "{role}", "rows": "all", "columns": "all"},
                    ),
                    "shape": [4, config.width, config.width],
                    "reuse": "all internal nodes at all recursive scales",
                    "roles": ["ordered_left", "ordered_right", "pair_interaction", "carry"],
                },
                "scale_corrections": {
                    "op": "LOW_RANK",
                    "left_factor_ref": tensor_ref(
                        "param.composer.level_left",
                        {"recursive_level": "{level}", "relation_role": "{role}", "rows": "all", "columns": "all"},
                    ),
                    "right_factor_ref": tensor_ref(
                        "param.composer.level_right",
                        {"recursive_level": "{level}", "relation_role": "{role}", "rows": "all", "columns": "all"},
                    ),
                    "rank": config.operator_rank,
                    "scope": "one compact correction per recursive scale and relation role",
                },
                "scale_addresses": {
                    "bit_tree_levels": [0, config.bit_levels - 1],
                    "context_tree_levels": [
                        config.bit_levels,
                        config.total_levels - 1,
                    ],
                },
            },
            "representations": {
                "byte_tree": {
                    "op": "RECURSIVE_COMPOSE",
                    "leaf_source": "leaf.bit_source_domains",
                    "branching": 2,
                    "leaf_count_per_byte": 8,
                    "levels": config.bit_levels,
                    "operator": "operator_domains",
                },
                "context_tree": {
                    "op": "RECURSIVE_COMPOSE",
                    "source": "representation.byte_tree",
                    "branching": 2,
                    "leaf_count": config.context_bytes,
                    "levels": config.context_levels,
                    "operator": "operator_domains",
                    "ordering": "original_UTF8_byte_order",
                },
                "target_prototypes": {
                    "op": "DERIVED_RECURSIVE_VIEW",
                    "source": "leaf.bit_source_domains",
                    "domain_position": config.context_bytes,
                    "symbol_count": 256,
                    "learned_256_row_embedding": False,
                },
                "readout": {
                    "op": "SIMILARITY",
                    "source": "representation.context_tree",
                    "candidates": "representations.target_prototypes",
                    "parameters": [
                        "param.query_gain",
                        "param.query_shift",
                        "param.query_bias",
                        "param.logit_scale",
                    ],
                },
            },
            "parameter_tensors": [
                "param.bit_atoms",
                "param.bit_base_domains",
                "param.bit_shared_right",
                "param.leaf_domain_left",
                "param.composer.base_kernels",
                "param.composer.level_left",
                "param.composer.level_right",
                "param.composer.level_bias",
                "param.query_gain",
                "param.query_shift",
                "param.query_bias",
                "param.logit_scale",
            ],
            "tensor_catalog": {
                f"param.{name}": {
                    "shape": list(tensor.shape),
                    "dtype": "F32",
                    "layout": "row_major",
                    "digest_ref": "RFS2.tensor_descriptor.raw_sha256",
                }
                for name, tensor in self.state_dict().items()
            },
            "source_identity_contract": [
                "object_id",
                "version_id",
                "tensor",
                "region",
                "dtype",
                "layout",
                "digest_ref",
            ],
            "execution_contract": {
                "input": "UTF-8 raw bytes, no tokenizer",
                "recursive_rule": "one shared four-relation composer reused for all bit and context nodes",
                "position_domains": "one source-reference family for 256 context positions plus one target position",
                "prediction": "multi-scale byte continuation from spans 1..context_bytes",
                "transformer": False,
                "attention": False,
                "bpe": False,
                "adamw": False,
                "dense_per_context_node_operator": False,
                "native_compact_compute_scope": "inside HELFractalModel executor only",
            },
            "rfs2_boundary": {
                "archive": ".rfs2 stores ordinary parameter tensor leaves and model metadata",
                "domain_refs": "typed references are recorded in metadata; Python forward uses fixed module bindings, not a generic graph resolver",
                "rfsrf": ".rfsrf DOMAIN_REF support is not claimed or required by this checkpoint",
                "reader": "standard RFS2Reader verifies and reads tensors; it does not execute this graph",
            },
        }

    def parameter_report(self) -> dict[str, int]:
        counts = {name: parameter.numel() for name, parameter in self.named_parameters()}
        counts["__total__"] = sum(counts.values())
        return counts


def load_fractal_rfs2(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[HELFractalModel, dict[str, Any], dict[str, torch.Tensor]]:
    target_device = torch.device(device)
    with RFS2Reader(checkpoint_path) as reader:
        reader.verify_integrity()
        metadata = reader.manifest.get("model", {})
        if not isinstance(metadata, dict) or metadata.get("model_format") != "HEL-FRACTAL-MODEL":
            raise ValueError("The RFS2 archive does not contain a HEL fractal model")
        if metadata.get("model_version") != "0.2.0":
            raise ValueError("Unsupported HEL fractal model version")

        config_data = metadata.get("model_config")
        if not isinstance(config_data, dict):
            raise ValueError("Fractal checkpoint has no model_config")
        config = HELFractalConfig(**config_data)
        model = HELFractalModel(config)

        graph = metadata.get("representation_graph")
        if not isinstance(graph, dict) or graph.get("format") != "RFS2-FRACTAL-COMPUTE-GRAPH":
            raise ValueError("Fractal checkpoint has no supported executor graph")
        if graph.get("schema_version") != 2:
            raise ValueError("Unsupported HEL fractal executor graph schema")
        if graph.get("graph_semantics") != "HEL-local executor graph; not the .rfsrf wire schema":
            raise ValueError("Checkpoint graph boundary declaration is missing")
        families = graph.get("domain_families")
        if not isinstance(families, list) or not families:
            raise ValueError("Checkpoint graph has no source-domain family")
        family = families[0]
        if family.get("domain_count") != config.domain_positions * 8:
            raise ValueError("Checkpoint source-domain address count differs from model config")
        if family.get("residual", {}).get("rank") != config.domain_rank:
            raise ValueError("Checkpoint source-domain residual rank differs from model config")
        operator_domains = graph.get("operator_domains", {})
        if operator_domains.get("scale_corrections", {}).get("rank") != config.operator_rank:
            raise ValueError("Checkpoint operator residual rank differs from model config")
        if metadata.get("parameter_count") != model.parameter_count():
            raise ValueError("Checkpoint parameter count differs from executable model")

        state: dict[str, torch.Tensor] = {}
        for parameter_name, current in model.state_dict().items():
            tensor_name = f"param.{parameter_name}"
            descriptor = reader.tensors.get(tensor_name)
            if descriptor is None:
                raise ValueError(f"Missing fractal parameter tensor: {tensor_name}")
            if descriptor.get("dtype") != "F32" or descriptor.get("shape") != list(current.shape):
                raise ValueError(f"Fractal parameter schema mismatch: {tensor_name}")
            raw = reader.read_tensor(tensor_name)
            loaded = torch.frombuffer(bytearray(raw), dtype=torch.float32)
            state[parameter_name] = loaded.reshape(current.shape).clone()

        model.load_state_dict(state, strict=True)
        runtime_state: dict[str, torch.Tensor] = {}
        for name in reader.tensors:
            if name.startswith("state.rng."):
                descriptor = reader.tensors[name]
                if descriptor.get("dtype") != "U8":
                    raise ValueError(f"Invalid RNG tensor dtype: {name}")
                raw = reader.read_tensor(name)
                runtime_state[name] = torch.frombuffer(
                    bytearray(raw), dtype=torch.uint8
                ).clone()

    model.to(target_device)
    return model, metadata, runtime_state
