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
    context_bytes: int = 128
    width: int = 128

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
        if self.width < 16 or self.width > 512:
            raise ValueError("width must be between 16 and 512")


class FractalComposer(nn.Module):
    """One shared binary composition rule, reused at every recursive scale.

    The output of a node depends on two ordered source domains, a fixed reversible
    channel transform, one shared rule, a scale residual and a node-local residual.
    No dense projection matrix is used by this operator.
    """

    def __init__(self, width: int, total_levels: int) -> None:
        super().__init__()
        self.base_rule = nn.Parameter(torch.zeros(4, width))
        with torch.no_grad():
            self.base_rule[0].fill_(0.85)
            self.base_rule[1].fill_(0.85)
            self.base_rule[2].fill_(0.20)
        self.level_residual = nn.Parameter(torch.zeros(total_levels, 4, width))

    def forward(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        level: int,
        node_residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if level < 0 or level >= self.level_residual.shape[0]:
            raise ValueError(f"Recursive level {level} is outside the configured graph")
        if left.shape != right.shape:
            raise ValueError("Fractal child states must have identical shapes")

        rule = self.base_rule + self.level_residual[level]
        left_view = torch.roll(left, shifts=1, dims=-1)
        right_view = torch.roll(right, shifts=3, dims=-1)
        cross_view = torch.roll(left * right, shifts=5, dims=-1)
        merged = (
            rule[0] * left_view
            + rule[1] * right_view
            + rule[2] * cross_view
            + rule[3]
        )
        if node_residual is not None:
            merged = merged + node_residual
        return torch.tanh(merged)


class HELFractalModel(nn.Module):
    """A recursive byte-structure model; no Transformer, attention, BPE or dense layers.

    Bytes are decomposed into eight binary leaves. A single shared composition rule
    builds byte nodes and then recursively composes the byte sequence. Every scale
    references the same base rule and carries both scale-level and node-local residuals.
    """

    def __init__(self, config: HELFractalConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        self.bit_atoms = nn.Parameter(torch.randn(2, config.width) * 0.20)
        self.composer = FractalComposer(config.width, config.total_levels)

        # Residuals are attached to individual nodes in the byte-bit tree.
        self.bit_node_residuals = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(4, config.width)),
                nn.Parameter(torch.zeros(2, config.width)),
                nn.Parameter(torch.zeros(1, config.width)),
            ]
        )

        # Every internal context-tree node has its own bounded residual.
        self.context_node_residuals = nn.ParameterList(
            [
                nn.Parameter(
                    torch.zeros(config.context_bytes // (2 ** (level + 1)), config.width)
                )
                for level in range(config.context_levels)
            ]
        )

        # Candidate bytes are recursively generated from the same two binary atoms.
        # This is not a separately trained 256-entry embedding or dense LM head.
        self.query_gain = nn.Parameter(torch.ones(config.width))
        self.query_shift = nn.Parameter(torch.full((config.width,), 0.05))
        self.query_bias = nn.Parameter(torch.zeros(config.width))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0), dtype=torch.float32))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def config_dict(self) -> dict[str, int]:
        return asdict(self.config)

    def encode_bytes(self, byte_ids: torch.Tensor) -> torch.Tensor:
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
        bits = torch.bitwise_and(torch.bitwise_right_shift(values.unsqueeze(-1), shifts), 1)
        states = torch.where(
            bits.unsqueeze(-1).bool(),
            self.bit_atoms[1],
            self.bit_atoms[0],
        )

        for level in range(self.config.bit_levels):
            # The [node_count, width] residual naturally broadcasts over both
            # [batch, sequence, node_count, width] and [byte_candidates, node_count, width].
            residual = self.bit_node_residuals[level]
            states = self.composer(
                states[..., 0::2, :],
                states[..., 1::2, :],
                level=level,
                node_residual=residual,
            )
        return states.squeeze(-2)

    def symbol_prototypes(self, device: torch.device) -> torch.Tensor:
        symbols = torch.arange(256, device=device, dtype=torch.uint8)
        return self.encode_bytes(symbols)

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
        scores = torch.matmul(query, prototypes.transpose(0, 1))
        scale = torch.exp(self.logit_scale.clamp(math.log(0.5), math.log(32.0)))
        return scores * (scale / math.sqrt(self.config.width))

    def training_loss(
        self, windows: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Multi-scale continuation objective for windows shaped [batch, context+1]."""
        expected = self.config.context_bytes + 1
        if windows.ndim != 2 or windows.shape[1] != expected:
            raise ValueError(f"Expected byte windows with shape [batch, {expected}]")
        if windows.dtype != torch.uint8:
            windows = windows.to(dtype=torch.uint8)

        nodes = self.encode_bytes(windows[:, :-1])
        prototypes = self.symbol_prototypes(nodes.device)
        losses: list[torch.Tensor] = []
        scale_reports: dict[str, torch.Tensor] = {}

        for scale in range(self.config.context_levels + 1):
            span = 1 << scale
            targets = windows[:, span::span].to(dtype=torch.long)
            if targets.shape[1] != nodes.shape[1]:
                raise RuntimeError(
                    f"Fractal scale {span} has {nodes.shape[1]} nodes but "
                    f"{targets.shape[1]} continuation targets"
                )
            logits = self.score_nodes(nodes, prototypes)
            loss = F.cross_entropy(
                logits.reshape(-1, 256),
                targets.reshape(-1),
            )
            losses.append(loss)
            scale_reports[f"span_{span}"] = loss.detach()

            if scale < self.config.context_levels:
                residual = self.context_node_residuals[scale].unsqueeze(0)
                nodes = self.composer(
                    nodes[:, 0::2, :],
                    nodes[:, 1::2, :],
                    level=self.config.bit_levels + scale,
                    node_residual=residual,
                )

        total = torch.stack(losses).mean()
        return total, scale_reports

    @torch.no_grad()
    def next_byte_logits(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim != 2 or context.shape[1] != self.config.context_bytes:
            raise ValueError(
                f"context must have shape [batch, {self.config.context_bytes}]"
            )
        nodes = self.encode_bytes(context.to(dtype=torch.uint8))
        for scale in range(self.config.context_levels):
            residual = self.context_node_residuals[scale].unsqueeze(0)
            nodes = self.composer(
                nodes[:, 0::2, :],
                nodes[:, 1::2, :],
                level=self.config.bit_levels + scale,
                node_residual=residual,
            )
        prototypes = self.symbol_prototypes(nodes.device)
        return self.score_nodes(nodes, prototypes)[:, 0, :]

    def fractal_graph_manifest(self) -> dict[str, Any]:
        nodes: list[dict[str, Any]] = [
            {
                "id": "symbol.binary_atoms",
                "op": "LEAF",
                "tensor": "param.bit_atoms",
                "semantics": ["bit_zero", "bit_one"],
            },
            {
                "id": "operator.shared",
                "op": "LEAF",
                "tensor": "param.composer.base_rule",
                "semantics": "shared_ordered_binary_composition_rule",
            },
            {
                "id": "operator.scale_residuals",
                "op": "RESIDUAL",
                "tensor": "param.composer.level_residual",
                "shape": list(self.composer.level_residual.shape),
                "semantics": "scale_specific_corrections_to_shared_operator",
            },
        ]

        for level in range(self.config.total_levels):
            nodes.append(
                {
                    "id": f"operator.level.{level}",
                    "op": "DOMAIN_REF",
                    "source": "operator.shared",
                    "transform": {
                        "kind": "ordered_binary_compose",
                        "left_channel_roll": 1,
                        "right_channel_roll": 3,
                        "cross_channel_roll": 5,
                        "nonlinearity": "tanh",
                        "scale_index": level,
                    },
                    "scale_residual": {
                        "node": "operator.scale_residuals",
                        "index": level,
                    },
                }
            )

        for level, residual in enumerate(self.bit_node_residuals):
            nodes.append(
                {
                    "id": f"residual.byte_tree.{level}",
                    "op": "RESIDUAL",
                    "tensor": f"param.bit_node_residuals.{level}",
                    "shape": list(residual.shape),
                    "scope": "all byte-symbol bit trees at this node scale",
                }
            )
        for level, residual in enumerate(self.context_node_residuals):
            nodes.append(
                {
                    "id": f"residual.context_tree.{level}",
                    "op": "RESIDUAL",
                    "tensor": f"param.context_node_residuals.{level}",
                    "shape": list(residual.shape),
                    "scope": "position-addressed context nodes at this recursive scale",
                }
            )

        nodes.extend(
            [
                {
                    "id": "representation.byte_tree",
                    "op": "RECURSIVE_COMPOSE",
                    "leaf": "symbol.binary_atoms",
                    "operator_levels": [
                        f"operator.level.{i}" for i in range(self.config.bit_levels)
                    ],
                    "residual_nodes": [
                        f"residual.byte_tree.{i}" for i in range(self.config.bit_levels)
                    ],
                    "leaf_encoding": "raw_byte_to_eight_ordered_binary_leaves",
                },
                {
                    "id": "representation.context_tree",
                    "op": "RECURSIVE_COMPOSE",
                    "source": "representation.byte_tree",
                    "operator_levels": [
                        f"operator.level.{i}"
                        for i in range(
                            self.config.bit_levels, self.config.total_levels
                        )
                    ],
                    "residual_nodes": [
                        f"residual.context_tree.{i}"
                        for i in range(self.config.context_levels)
                    ],
                    "branching": 2,
                    "topology": "balanced_ordered_binary_tree",
                },
                {
                    "id": "prediction.byte_prototypes",
                    "op": "DERIVED_RECURSIVE_VIEW",
                    "source": "representation.byte_tree",
                    "domain": {"byte_values": 256},
                },
                {
                    "id": "prediction.readout",
                    "op": "SIMILARITY",
                    "source": "representation.context_tree",
                    "candidates": "prediction.byte_prototypes",
                    "parameters": [
                        "param.query_gain",
                        "param.query_shift",
                        "param.query_bias",
                        "param.logit_scale",
                    ],
                    "learned_dense_projection": False,
                },
            ]
        )

        parameter_names = [
            "param.bit_atoms",
            "param.composer.base_rule",
            "param.composer.level_residual",
            "param.query_gain",
            "param.query_shift",
            "param.query_bias",
            "param.logit_scale",
        ]
        parameter_names.extend(
            f"param.bit_node_residuals.{i}"
            for i in range(len(self.bit_node_residuals))
        )
        parameter_names.extend(
            f"param.context_node_residuals.{i}"
            for i in range(len(self.context_node_residuals))
        )

        return {
            "format": "RFS2-FRACTAL-COMPUTE-GRAPH",
            "schema_version": 1,
            "root": "representation.context_tree",
            "acyclic": True,
            "representation_mode": "recursive_shared_operator_with_scale_and_node_residuals",
            "parameter_tensors": parameter_names,
            "nodes": nodes,
            "execution_contract": {
                "input": "UTF-8 bytes, each represented by eight binary leaves",
                "recursion": "balanced binary composition; same base operator at every scale",
                "continuation": "multi-scale byte continuation from every recursive region",
                "attention": False,
                "transformer": False,
                "bpe": False,
                "dense_trainable_layers": False,
            },
        }


def load_fractal_rfs2(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[HELFractalModel, dict[str, Any], dict[str, torch.Tensor]]:
    """Load a HEL fractal model and RNG state from an RFS2 2.0 archive."""
    target_device = torch.device(device)
    with RFS2Reader(checkpoint_path) as reader:
        reader.verify_integrity()
        metadata = reader.manifest.get("model", {})
        if not isinstance(metadata, dict) or metadata.get("model_format") != "HEL-FRACTAL-MODEL":
            raise ValueError("The RFS2 archive does not contain a HEL fractal model")
        config_data = metadata.get("model_config")
        if not isinstance(config_data, dict):
            raise ValueError("Fractal checkpoint has no model_config")
        config = HELFractalConfig(**config_data)
        model = HELFractalModel(config)
        graph = metadata.get("representation_graph")
        if graph != model.fractal_graph_manifest():
            raise ValueError("Fractal graph manifest does not match the executable model schema")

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
