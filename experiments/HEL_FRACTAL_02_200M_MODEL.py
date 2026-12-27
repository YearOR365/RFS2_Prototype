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
    width: int = 4080

    @property
    def bit_levels(self) -> int:
        return 3

    @property
    def context_levels(self) -> int:
        return int(math.log2(self.context_bytes))

    @property
    def total_levels(self) -> int:
        return self.bit_levels + self.context_levels

    def validate(self) -> None:
        if self.context_bytes < 8 or self.context_bytes & (self.context_bytes - 1):
            raise ValueError("context_bytes must be a power of two and at least 8")
        if self.width < 64 or self.width > 4096:
            raise ValueError("width must be between 64 and 4096")


class FractalComposer(nn.Module):
    """One shared binary composition law reused at every recursive node.

    Four ordered relations are evaluated by four global kernels: left source,
    right source, pair interaction and carry (sum). Only a small bias residual
    is scale-specific; there are no node-specific or position-specific matrices.
    """

    def __init__(self, width: int, total_levels: int) -> None:
        super().__init__()
        self.width = width
        self.total_levels = total_levels
        self.base_kernels = nn.Parameter(torch.empty(4, width, width))
        self.level_bias = nn.Parameter(torch.zeros(total_levels, 4, width))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for role in range(4):
            nn.init.xavier_uniform_(self.base_kernels[role])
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

        relations = (
            torch.roll(left, shifts=1, dims=-1),
            torch.roll(right, shifts=3, dims=-1),
            torch.roll(left * right, shifts=5, dims=-1),
            torch.roll(left + right, shifts=7, dims=-1),
        )

        merged = torch.zeros_like(left)
        for role, relation in enumerate(relations):
            merged = merged + F.linear(
                relation,
                self.base_kernels[role],
                self.level_bias[level, role],
            )
        return torch.tanh(merged)


class HELFractalModel(nn.Module):
    """HEL Fractal 0.2: shared-domain, self-similar recursive byte model.

    The trainable parameter bank consists of eight bit-lane source matrices and
    four recursive composition kernels. These twelve matrices are reused across
    every byte position and every internal tree node. Context positions are
    represented by their ordered path in the recursive tree, not by local weights.

    There is no Transformer, attention, BPE, learned 256-row embedding table,
    per-position residual matrix or per-node operator matrix.
    """

    def __init__(self, config: HELFractalConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        width = config.width

        # Eight source domains correspond exactly to the eight bit lanes of a byte.
        self.bit_atoms = nn.Parameter(torch.empty(8, 2, width))
        self.bit_base_domains = nn.Parameter(torch.empty(8, width, width))

        # One four-relation composer is shared by the bit tree and context tree.
        self.composer = FractalComposer(width, config.total_levels)

        # Small global readout vectors; byte prototypes are derived recursively.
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
                domain = self.bit_base_domains[bit_lane]
                domain.zero_()
                domain.diagonal().fill_(1.0)
                domain.add_(torch.randn_like(domain), alpha=0.001)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_report(self) -> dict[str, int]:
        report = {
            name: parameter.numel()
            for name, parameter in self.named_parameters()
        }
        report["__total__"] = sum(report.values())
        return report

    def config_dict(self) -> dict[str, int]:
        return asdict(self.config)

    def bit_domain_values(self) -> torch.Tensor:
        """Evaluate the sixteen (bit-lane, bit-value) source domains once."""
        return torch.einsum(
            "kvi,koi->kvo",
            self.bit_atoms,
            self.bit_base_domains,
        )

    @staticmethod
    def _bits(byte_ids: torch.Tensor) -> torch.Tensor:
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
            torch.bitwise_right_shift(values.unsqueeze(-1), shifts),
            1,
        )

    def _compose_bit_lanes(self, states: torch.Tensor) -> torch.Tensor:
        # states: [..., 8, width], least-significant bit lane first.
        for level in range(self.config.bit_levels):
            states = self.composer(
                states[..., 0::2, :],
                states[..., 1::2, :],
                level=level,
            )
        return states.squeeze(-2)

    def encode_context(
        self,
        byte_ids: torch.Tensor,
        prototypes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if byte_ids.ndim != 2 or byte_ids.shape[1] != self.config.context_bytes:
            raise ValueError(
                f"context bytes must have shape [batch, {self.config.context_bytes}]"
            )
        if prototypes is None:
            prototypes = self.symbol_prototypes(byte_ids.device)
        return prototypes[byte_ids.to(dtype=torch.long)]

    def symbol_prototypes(
        self,
        device: torch.device,
        bit_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build all 256 byte prototypes by reusing the 16 binary source states.

        Each two-bit subtree has only four possible inputs. Each four-bit half
        has sixteen possible inputs. Those shared subtrees are composed once,
        then the final eight-bit root is evaluated for all 256 byte values.
        """
        if bit_values is None:
            bit_values = self.bit_domain_values()
        if bit_values.device != device:
            bit_values = bit_values.to(device=device)

        symbols = torch.arange(256, device=device, dtype=torch.uint8)
        bits = self._bits(symbols)
        pair_lanes = torch.arange(0, 8, 2, device=device)
        pair_values = torch.arange(4, device=device)
        left_values = pair_values // 2
        right_values = pair_values % 2

        pair_left = bit_values[
            pair_lanes.view(4, 1),
            left_values.view(1, 4),
        ]
        pair_right = bit_values[
            (pair_lanes + 1).view(4, 1),
            right_values.view(1, 4),
        ]
        pair_states = self.composer(pair_left, pair_right, level=0)

        left_four_bit = self.composer(
            pair_states[0].view(4, 1, -1).expand(4, 4, -1),
            pair_states[1].view(1, 4, -1).expand(4, 4, -1),
            level=1,
        ).reshape(16, self.config.width)
        right_four_bit = self.composer(
            pair_states[2].view(4, 1, -1).expand(4, 4, -1),
            pair_states[3].view(1, 4, -1).expand(4, 4, -1),
            level=1,
        ).reshape(16, self.config.width)

        pair_codes = bits[:, 0::2] * 2 + bits[:, 1::2]
        left_indices = pair_codes[:, 0] * 4 + pair_codes[:, 1]
        right_indices = pair_codes[:, 2] * 4 + pair_codes[:, 3]
        return self.composer(
            left_four_bit[left_indices],
            right_four_bit[right_indices],
            level=2,
        )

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
        """Multi-scale continuation loss for [batch, context_bytes + 1]."""
        expected = self.config.context_bytes + 1
        if windows.ndim != 2 or windows.shape[1] != expected:
            raise ValueError(f"Expected byte windows with shape [batch, {expected}]")
        if windows.dtype != torch.uint8:
            windows = windows.to(dtype=torch.uint8)

        bit_values = self.bit_domain_values()
        prototypes = self.symbol_prototypes(windows.device, bit_values)
        nodes = self.encode_context(windows[:, :-1], prototypes)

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
        bit_values = self.bit_domain_values()
        prototypes = self.symbol_prototypes(context.device, bit_values)
        nodes = self.encode_context(context.to(dtype=torch.uint8), prototypes)
        for context_level in range(self.config.context_levels):
            nodes = self.composer(
                nodes[:, 0::2, :],
                nodes[:, 1::2, :],
                level=self.config.bit_levels + context_level,
            )
        return self.score_nodes(nodes, prototypes)[:, 0, :]

    def fractal_graph_manifest(self, version_id: str) -> dict[str, Any]:
        def tensor_ref(
            tensor_name: str,
            region_template: dict[str, Any],
        ) -> dict[str, Any]:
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

        return {
            "format": "RFS2-FRACTAL-COMPUTE-GRAPH",
            "schema_version": 3,
            "graph_semantics": "HEL fixed executor schema; not the .rfsrf wire schema",
            "version_id": version_id,
            "executor": "HELFractalModel",
            "root": "representation.context_tree",
            "acyclic": True,
            "representation_mode": "globally_shared_bit_domains_plus_one_recursive_composition_law",
            "domain_families": [
                {
                    "id": "leaf.binary_source_domains",
                    "op": "DOMAIN_REF",
                    "address_axes": {
                        "bit_lane": {
                            "start": 0,
                            "stop_exclusive": 8,
                            "meaning": "the eight ordered bit lanes of one UTF-8 byte",
                        },
                        "bit_value": {
                            "start": 0,
                            "stop_exclusive": 2,
                            "meaning": "binary zero or one",
                        },
                    },
                    "domain_count": 16,
                    "source_ref": tensor_ref(
                        "param.bit_base_domains",
                        {"bit_lane": "{bit_lane}", "rows": "all", "columns": "all"},
                    ),
                    "transform": {
                        "op": "TRANSFORM",
                        "source_ref": tensor_ref(
                            "param.bit_atoms",
                            {"bit_lane": "{bit_lane}", "bit_value": "{bit_value}"},
                        ),
                        "execution": "bit_base_domains[bit_lane] @ bit_atom[bit_lane, bit_value]",
                    },
                    "reuse_scope": "all context byte leaves and all 256 derived target prototypes",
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
            ],
            "operator_domains": {
                "shared_composer": {
                    "op": "LEAF",
                    "source_ref": tensor_ref(
                        "param.composer.base_kernels",
                        {"relation_role": "{role}", "rows": "all", "columns": "all"},
                    ),
                    "shape": [4, self.config.width, self.config.width],
                    "roles": [
                        "ordered_left",
                        "ordered_right",
                        "pair_interaction",
                        "carry_sum",
                    ],
                    "reuse_scope": "every internal node in both recursive trees and at every level",
                },
                "scale_residuals": {
                    "op": "RESIDUAL",
                    "source_ref": tensor_ref(
                        "param.composer.level_bias",
                        {
                            "recursive_level": "{level}",
                            "relation_role": "{role}",
                            "channels": "all",
                        },
                    ),
                    "shape": [
                        self.config.total_levels,
                        4,
                        self.config.width,
                    ],
                    "semantics": "one small bias residual shared by all nodes of the same recursive level",
                },
                "level_assignment": {
                    "bit_tree_levels": [0, self.config.bit_levels - 1],
                    "context_tree_levels": [
                        self.config.bit_levels,
                        self.config.total_levels - 1,
                    ],
                    "same_base_operator_at_all_levels": True,
                },
            },
            "representations": {
                "byte_tree": {
                    "op": "RECURSIVE_COMPOSE",
                    "leaf_source": "leaf.binary_source_domains",
                    "leaf_count_per_byte": 8,
                    "branching": 2,
                    "levels": self.config.bit_levels,
                    "operator": "operator_domains.shared_composer",
                    "position_specific_parameters": False,
                },
                "context_tree": {
                    "op": "RECURSIVE_COMPOSE",
                    "source": "representation.byte_tree",
                    "leaf_count": self.config.context_bytes,
                    "branching": 2,
                    "levels": self.config.context_levels,
                    "operator": "operator_domains.shared_composer",
                    "ordering": "original_UTF8_byte_order",
                    "position_specific_parameters": False,
                },
                "target_prototypes": {
                    "op": "DERIVED_RECURSIVE_VIEW",
                    "source": "leaf.binary_source_domains",
                    "domain_count": 256,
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
                "param.composer.base_kernels",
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
            "execution_contract": {
                "input": "UTF-8 raw bytes; eight ordered binary leaves per byte",
                "recursive_rule": "one shared four-relation composer reused for every node and scale",
                "position_encoding": "ordered path in the recursive context tree; no position-specific weights",
                "continuation": "multi-scale byte prediction at spans 1..context_bytes",
                "transformer": False,
                "attention": False,
                "bpe": False,
                "adamw": False,
                "per_node_parameter_matrices": False,
                "per_position_parameter_matrices": False,
            },
            "rfs2_boundary": {
                "archive": ".rfs2 stores ordinary parameter tensor leaves and model metadata",
                "graph": "HEL fixed executor schema, not a generic RFS2 Family Compute Graph interpreter",
                "domain_refs": "typed references are recorded in metadata; Python forward uses fixed module bindings",
                "rfsrf": ".rfsrf DOMAIN_REF support is not claimed or required by this checkpoint",
                "reader": "standard RFS2Reader verifies and reads tensors; it does not execute this graph",
            },
        }

    def parameter_report(self) -> dict[str, int]:
        report = {
            name: parameter.numel()
            for name, parameter in self.named_parameters()
        }
        report["__total__"] = sum(report.values())
        return report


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
        if not isinstance(graph, dict) or graph.get("schema_version") != 3:
            raise ValueError("Fractal checkpoint has no supported executor graph")
        version_id = graph.get("version_id")
        if not isinstance(version_id, str) or not version_id:
            raise ValueError("Fractal checkpoint graph has no version identity")
        if graph != model.fractal_graph_manifest(version_id):
            raise ValueError("Fractal graph manifest does not match executable model schema")
        if metadata.get("parameter_count") != model.parameter_count():
            raise ValueError("Checkpoint parameter count differs from executable model")

        with torch.no_grad():
            for parameter_name, current in model.named_parameters():
                tensor_name = f"param.{parameter_name}"
                descriptor = reader.tensors.get(tensor_name)
                if descriptor is None:
                    raise ValueError(f"Missing fractal parameter tensor: {tensor_name}")
                if descriptor.get("dtype") != "F32" or descriptor.get("shape") != list(current.shape):
                    raise ValueError(f"Fractal parameter schema mismatch: {tensor_name}")

                raw = reader.read_tensor(tensor_name)
                buffer = bytearray(raw)
                del raw
                loaded = torch.frombuffer(buffer, dtype=torch.float32)
                if loaded.numel() != current.numel():
                    raise ValueError(f"Fractal parameter payload size mismatch: {tensor_name}")
                current.copy_(loaded.reshape(current.shape))
                del loaded
                del buffer

        runtime_state: dict[str, torch.Tensor] = {}
        for name in reader.tensors:
            if name.startswith("state.rng."):
                descriptor = reader.tensors[name]
                if descriptor.get("dtype") != "U8":
                    raise ValueError(f"Invalid RNG tensor dtype: {name}")
                raw = reader.read_tensor(name)
                runtime_state[name] = torch.frombuffer(
                    bytearray(raw),
                    dtype=torch.uint8,
                ).clone()

    model.to(target_device)
    return model, metadata, runtime_state
