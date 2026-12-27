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
class HELFractal200MConfig:
    context_bytes: int = 128
    width: int = 128
    field_count: int = 30

    @property
    def bit_levels(self) -> int:
        return 3

    @property
    def context_levels(self) -> int:
        return int(math.log2(self.context_bytes))

    @property
    def context_node_counts(self) -> tuple[int, ...]:
        return tuple(
            self.context_bytes // (2 ** (level + 1))
            for level in range(self.context_levels)
        )

    @property
    def context_node_total(self) -> int:
        return sum(self.context_node_counts)

    def validate(self) -> None:
        if self.context_bytes != 128:
            raise ValueError(
                "HEL Fractal 200M v0.2 is parameter-calibrated for context_bytes=128."
            )
        if self.width != 128:
            raise ValueError(
                "HEL Fractal 200M v0.2 is parameter-calibrated for width=128."
            )
        if self.field_count != 30:
            raise ValueError(
                "HEL Fractal 200M v0.2 is parameter-calibrated for field_count=30."
            )

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class SymbolFractalComposer(nn.Module):
    """Small recursive bit-to-byte composer used to derive all 256 byte prototypes."""

    def __init__(self, width: int, levels: int) -> None:
        super().__init__()
        self.base_rule = nn.Parameter(torch.zeros(4, width))
        self.level_residual = nn.Parameter(torch.zeros(levels, 4, width))
        with torch.no_grad():
            self.base_rule[0].fill_(0.85)
            self.base_rule[1].fill_(0.85)
            self.base_rule[2].fill_(0.20)

    def forward(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        level: int,
        node_residual: torch.Tensor,
    ) -> torch.Tensor:
        rule = self.base_rule + self.level_residual[level]
        merged = (
            rule[0] * torch.roll(left, shifts=1, dims=-1)
            + rule[1] * torch.roll(right, shifts=3, dims=-1)
            + rule[2] * torch.roll(left * right, shifts=5, dims=-1)
            + rule[3]
            + node_residual
        )
        return torch.tanh(merged)


class HELFractal200M(nn.Module):
    """A 200M-parameter recursive multi-field fractal byte model.

    The context is a balanced ordered binary tree. Every node executes the same
    shared operator family, corrected by a scale residual and an address-specific
    node residual. Thirty coupled fractal fields are evaluated at every context
    node. There is no Transformer, attention, token embedding table, BPE, recurrent
    sequence layer, or dense feed-forward block.
    """

    def __init__(self, config: HELFractal200MConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        width = config.width
        fields = config.field_count
        levels = config.context_levels

        # Raw byte -> eight ordered binary leaves -> one width-dimensional byte state.
        self.bit_atoms = nn.Parameter(torch.randn(2, width) * 0.20)
        self.symbol_composer = SymbolFractalComposer(width, config.bit_levels)
        self.bit_node_residuals = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(node_count, width))
                for node_count in (4, 2, 1)
            ]
        )

        # One operator family, shared by every context-tree node and scale.
        # The three matrix terms correspond to left, right and multiplicative
        # left-right interaction. Each field owns a distinct operator sheet.
        self.context_base_operator = nn.Parameter(
            torch.empty(fields, 3, width, width)
        )
        self.context_level_operator_residuals = nn.Parameter(
            torch.zeros(levels, fields, 3, width, width)
        )

        # Address-specific corrections are packed by tree level. Keeping one tensor
        # per level avoids constructing a giant temporary stack during execution.
        self.context_node_operator_residuals = nn.ParameterList(
            [
                nn.Parameter(
                    torch.zeros(node_count, fields, 3, width, width)
                )
                for node_count in config.context_node_counts
            ]
        )

        # Additive state corrections complement the matrix-valued operator residuals.
        self.context_base_bias = nn.Parameter(torch.zeros(fields, width))
        self.context_level_bias = nn.Parameter(torch.zeros(levels, fields, width))
        self.context_node_bias_residuals = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(node_count, fields, width))
                for node_count in config.context_node_counts
            ]
        )

        # Four field-interference planes couple the parallel recursive fields:
        # left child, right child, multiplicative interaction and composed output.
        self.field_interference = nn.Parameter(
            torch.zeros(4, fields, fields, width)
        )

        # Shared recursive similarity readout; byte candidates remain derived from
        # the two binary atoms rather than a learned 256-row embedding table.
        self.query_gain = nn.Parameter(torch.ones(fields, width))
        self.query_shift = nn.Parameter(torch.full((fields, width), 0.05))
        self.query_bias = nn.Parameter(torch.zeros(fields, width))
        self.field_weights = nn.Parameter(torch.ones(fields))
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(8.0), dtype=torch.float32)
        )

        # The single-byte auxiliary scale uses the binary byte representation.
        self.symbol_query_gain = nn.Parameter(torch.ones(width))
        self.symbol_query_shift = nn.Parameter(torch.full((width,), 0.05))
        self.symbol_query_bias = nn.Parameter(torch.zeros(width))

        self._initialize_context_operator()

    def _initialize_context_operator(self) -> None:
        width = self.config.width
        identity = torch.eye(width, dtype=torch.float32)
        with torch.no_grad():
            # Slight field-specific perturbations break symmetry between fields.
            for field in range(self.config.field_count):
                noise = torch.randn(3, width, width) * (0.01 / math.sqrt(width))
                self.context_base_operator[field, 0].copy_(0.85 * identity + noise[0])
                self.context_base_operator[field, 1].copy_(0.85 * identity + noise[1])
                self.context_base_operator[field, 2].copy_(0.20 * identity + noise[2])

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def config_dict(self) -> dict[str, int]:
        return self.config.to_dict()

    def expected_parameter_count(self) -> int:
        width = self.config.width
        fields = self.config.field_count
        levels = self.config.context_levels
        node_count = self.config.context_node_total

        context_matrices = fields * 3 * width * width * (1 + levels + node_count)
        context_biases = fields * width * (1 + levels + node_count)
        field_coupling = 4 * fields * fields * width

        symbol_parameters = (
            2 * width
            + 4 * width
            + self.config.bit_levels * 4 * width
            + sum((4, 2, 1)) * width
        )
        readout_parameters = (
            3 * fields * width
            + fields
            + 1
            + 3 * width
        )
        return (
            context_matrices
            + context_biases
            + field_coupling
            + symbol_parameters
            + readout_parameters
        )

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
        bits = torch.bitwise_and(
            torch.bitwise_right_shift(values.unsqueeze(-1), shifts), 1
        )
        states = torch.where(
            bits.unsqueeze(-1).bool(),
            self.bit_atoms[1],
            self.bit_atoms[0],
        )

        for level in range(self.config.bit_levels):
            residual = self.bit_node_residuals[level].unsqueeze(0).unsqueeze(0)
            states = self.symbol_composer(
                states[..., 0::2, :],
                states[..., 1::2, :],
                level,
                residual,
            )
        return states.squeeze(-2)

    def symbol_prototypes(self, device: torch.device) -> torch.Tensor:
        symbols = torch.arange(256, device=device, dtype=torch.uint8)
        return self.encode_bytes(symbols)

    def _mix_fields(self, values: torch.Tensor, plane: int) -> torch.Tensor:
        interaction = self.field_interference[plane]
        return values + torch.einsum(
            "bngw,fgw->bnfw",
            values,
            interaction,
        )

    def compose_context_level(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        level: int,
    ) -> torch.Tensor:
        if level < 0 or level >= self.config.context_levels:
            raise ValueError(f"Invalid context-tree level: {level}")
        if left.shape != right.shape:
            raise ValueError("Fractal child states must have identical shapes")
        if left.ndim not in (3, 4):
            raise ValueError("Context child states must be [B,N,W] or [B,N,F,W]")

        if left.ndim == 3:
            left = left.unsqueeze(2).expand(-1, -1, self.config.field_count, -1)
            right = right.unsqueeze(2).expand(-1, -1, self.config.field_count, -1)
        elif left.shape[2] != self.config.field_count:
            raise ValueError("Fractal field dimension does not match model configuration")

        if left.shape[1] != self.config.context_node_counts[level]:
            raise ValueError(
                f"Level {level} expects {self.config.context_node_counts[level]} nodes, "
                f"received {left.shape[1]}"
            )

        left = self._mix_fields(left, 0)
        right = self._mix_fields(right, 1)
        cross = self._mix_fields(left * right, 2)

        shared = (
            self.context_base_operator
            + self.context_level_operator_residuals[level]
        )
        local = self.context_node_operator_residuals[level]

        merged = (
            torch.einsum("bnfw,fwd->bnfd", left, shared[:, 0])
            + torch.einsum("bnfw,nfwd->bnfd", left, local[:, :, 0])
            + torch.einsum("bnfw,fwd->bnfd", right, shared[:, 1])
            + torch.einsum("bnfw,nfwd->bnfd", right, local[:, :, 1])
            + torch.einsum("bnfw,fwd->bnfd", cross, shared[:, 2])
            + torch.einsum("bnfw,nfwd->bnfd", cross, local[:, :, 2])
        )

        bias = (
            self.context_base_bias.unsqueeze(0).unsqueeze(0)
            + self.context_level_bias[level].unsqueeze(0).unsqueeze(0)
            + self.context_node_bias_residuals[level].unsqueeze(0)
        )
        merged = torch.tanh(merged + bias)
        return self._mix_fields(merged, 3)

    def score_symbol_nodes(
        self,
        nodes: torch.Tensor,
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        query = torch.tanh(
            nodes * self.symbol_query_gain
            + torch.roll(nodes, shifts=7, dims=-1) * self.symbol_query_shift
            + self.symbol_query_bias
        )
        scores = torch.matmul(query, prototypes.transpose(0, 1))
        scale = torch.exp(
            self.logit_scale.clamp(math.log(0.5), math.log(32.0))
        )
        return scores * (scale / math.sqrt(self.config.width))

    def score_field_nodes(
        self,
        nodes: torch.Tensor,
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        query = torch.tanh(
            nodes * self.query_gain.unsqueeze(0).unsqueeze(0)
            + torch.roll(nodes, shifts=7, dims=-1)
            * self.query_shift.unsqueeze(0).unsqueeze(0)
            + self.query_bias.unsqueeze(0).unsqueeze(0)
        )
        field_scores = torch.einsum(
            "bnfw,sw->bnfs",
            query,
            prototypes,
        )
        scores = torch.einsum(
            "bnfs,f->bns",
            field_scores,
            self.field_weights,
        ) / math.sqrt(self.config.field_count)
        scale = torch.exp(
            self.logit_scale.clamp(math.log(0.5), math.log(32.0))
        )
        return scores * (scale / math.sqrt(self.config.width))

    def training_loss(
        self,
        windows: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        expected = self.config.context_bytes + 1
        if windows.ndim != 2 or windows.shape[1] != expected:
            raise ValueError(f"Expected byte windows with shape [batch, {expected}]")
        if windows.dtype != torch.uint8:
            windows = windows.to(dtype=torch.uint8)

        byte_nodes = self.encode_bytes(windows[:, :-1])
        prototypes = self.symbol_prototypes(byte_nodes.device)

        losses: list[torch.Tensor] = []
        scale_reports: dict[str, torch.Tensor] = {}

        # Span 1: a byte-local binary-tree representation predicts its successor.
        targets = windows[:, 1::1].to(dtype=torch.long)
        logits = self.score_symbol_nodes(byte_nodes, prototypes)
        loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
        losses.append(loss)
        scale_reports["span_1"] = loss.detach()

        nodes = byte_nodes
        for level in range(self.config.context_levels):
            nodes = self.compose_context_level(
                nodes[:, 0::2, :],
                nodes[:, 1::2, :],
                level,
            )
            span = 1 << (level + 1)
            targets = windows[:, span::span].to(dtype=torch.long)
            logits = self.score_field_nodes(nodes, prototypes)
            loss = F.cross_entropy(
                logits.reshape(-1, 256),
                targets.reshape(-1),
            )
            losses.append(loss)
            scale_reports[f"span_{span}"] = loss.detach()

        return torch.stack(losses).mean(), scale_reports

    @torch.no_grad()
    def next_byte_logits(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim != 2 or context.shape[1] != self.config.context_bytes:
            raise ValueError(
                f"context must have shape [batch, {self.config.context_bytes}]"
            )
        nodes = self.encode_bytes(context.to(dtype=torch.uint8))
        for level in range(self.config.context_levels):
            nodes = self.compose_context_level(
                nodes[:, 0::2, :],
                nodes[:, 1::2, :],
                level,
            )
        return self.score_field_nodes(
            nodes,
            self.symbol_prototypes(nodes.device),
        )[:, 0, :]

    def fractal_graph_manifest(self) -> dict[str, Any]:
        nodes: list[dict[str, Any]] = [
            {
                "id": "symbol.binary_atoms",
                "op": "LEAF",
                "tensor": "param.bit_atoms",
                "semantics": ["bit_zero", "bit_one"],
            },
            {
                "id": "operator.context.shared",
                "op": "LEAF",
                "tensor": "param.context_base_operator",
                "semantics": "shared_three_term_ordered_binary_matrix_composition",
            },
            {
                "id": "operator.context.scale_residuals",
                "op": "RESIDUAL",
                "tensor": "param.context_level_operator_residuals",
                "semantics": "scale_specific_matrix_corrections_to_shared_operator",
            },
            {
                "id": "operator.context.field_interference",
                "op": "COUPLING",
                "tensor": "param.field_interference",
                "semantics": [
                    "left_child_field_interference",
                    "right_child_field_interference",
                    "multiplicative_child_interference",
                    "composed_output_field_interference",
                ],
            },
            {
                "id": "representation.byte_tree",
                "op": "RECURSIVE_COMPOSE",
                "leaf": "symbol.binary_atoms",
                "levels": self.config.bit_levels,
                "leaf_encoding": "raw_byte_to_eight_ordered_binary_leaves",
            },
        ]

        for level, node_count in enumerate(self.config.context_node_counts):
            nodes.append(
                {
                    "id": f"operator.context.level.{level}",
                    "op": "DOMAIN_REF",
                    "source": "operator.context.shared",
                    "scale_residual": {
                        "tensor": "param.context_level_operator_residuals",
                        "index": level,
                    },
                    "node_residual_tensor": f"param.context_node_operator_residuals.{level}",
                    "node_bias_tensor": f"param.context_node_bias_residuals.{level}",
                    "node_count": node_count,
                    "field_count": self.config.field_count,
                    "matrix_terms": ["left", "right", "left_times_right"],
                    "activation": "tanh",
                    "field_interference": "operator.context.field_interference",
                }
            )

        nodes.append(
            {
                "id": "representation.context_tree",
                "op": "RECURSIVE_COMPOSE",
                "source": "representation.byte_tree",
                "operator_levels": [
                    f"operator.context.level.{level}"
                    for level in range(self.config.context_levels)
                ],
                "branching": 2,
                "topology": "balanced_ordered_binary_tree",
                "field_count": self.config.field_count,
            }
        )
        nodes.extend(
            [
                {
                    "id": "prediction.byte_prototypes",
                    "op": "DERIVED_RECURSIVE_VIEW",
                    "source": "representation.byte_tree",
                    "domain": {"byte_values": 256},
                },
                {
                    "id": "prediction.readout",
                    "op": "MULTI_FIELD_SIMILARITY",
                    "source": "representation.context_tree",
                    "candidates": "prediction.byte_prototypes",
                    "field_aggregation": "weighted_sum",
                    "learned_dense_output_table": False,
                },
            ]
        )

        return {
            "format": "RFS2-FRACTAL-COMPUTE-GRAPH",
            "schema_version": 2,
            "model_family": "HEL-FRACTAL-MULTI-FIELD",
            "root": "representation.context_tree",
            "acyclic": True,
            "representation_mode": (
                "shared_recursive_operator_plus_scale_matrix_residuals_"
                "and_address_specific_node_matrix_residuals"
            ),
            "context_tree": {
                "context_bytes": self.config.context_bytes,
                "width": self.config.width,
                "field_count": self.config.field_count,
                "node_counts_per_level": list(self.config.context_node_counts),
                "total_internal_nodes": self.config.context_node_total,
            },
            "parameter_tensors": [
                "param.bit_atoms",
                "param.symbol_composer.base_rule",
                "param.symbol_composer.level_residual",
                "param.context_base_operator",
                "param.context_level_operator_residuals",
                "param.context_base_bias",
                "param.context_level_bias",
                "param.field_interference",
                "param.query_gain",
                "param.query_shift",
                "param.query_bias",
                "param.field_weights",
                "param.logit_scale",
                "param.symbol_query_gain",
                "param.symbol_query_shift",
                "param.symbol_query_bias",
            ],
            "node_parameter_pattern": {
                "operator": "param.context_node_operator_residuals.{level}.{node}",
                "bias": "param.context_node_bias_residuals.{level}",
            },
            "nodes": nodes,
            "execution_contract": {
                "input": "UTF-8 raw bytes; eight ordered binary leaves per byte",
                "recursion": "balanced ordered binary composition",
                "shared_operator": True,
                "scale_and_node_residuals": True,
                "parallel_fields": self.config.field_count,
                "field_routing": False,
                "attention": False,
                "transformer": False,
                "bpe": False,
                "token_embedding_table": False,
                "dense_feed_forward_blocks": False,
            },
        }


def _add_tensor(
    writer: Any,
    name: str,
    tensor: torch.Tensor,
    *,
    purpose: str,
) -> None:
    cpu = tensor.detach().to(device="cpu").contiguous()
    raw = cpu.numpy().tobytes(order="C")
    writer.add_tensor(
        name,
        raw,
        dtype="F32",
        shape=list(cpu.shape),
        codec="deflate",
        metadata={"purpose": purpose},
    )


def save_fractal_200m_rfs2(
    path: str | Path,
    model: HELFractal200M,
    *,
    step: int,
    best_validation_loss: float,
    bytes_seen: int,
    config: dict[str, Any],
    dataset_metadata_sha256: str,
    dataset_split_hashes: dict[str, dict[str, str]],
    flow_config: dict[str, float],
    device: torch.device,
) -> None:
    from rfs2.writer import RFS2Writer

    model_metadata = {
        "model_format": "HEL-FRACTAL-200M-MODEL",
        "model_version": "0.2.0",
        "architecture": "recursive-multi-field-fractal-byte-composition",
        "model_config": model.config_dict(),
        "parameter_count": model.parameter_count(),
        "representation_graph": model.fractal_graph_manifest(),
        "training_state": {
            "step": int(step),
            "best_validation_loss": float(best_validation_loss),
            "bytes_seen": int(bytes_seen),
            "optimizer": "FractalGraphFlow200M",
            "optimizer_config": flow_config,
            "dataset_metadata_sha256": dataset_metadata_sha256,
            "dataset_split_hashes": dataset_split_hashes,
            "training_config": config["training"],
            "precision": "FP32",
        },
        "design_constraints": {
            "transformer": False,
            "attention": False,
            "bpe": False,
            "learned_256_byte_embedding": False,
            "dense_feed_forward_blocks": False,
            "adam": False,
            "adamw": False,
            "shared_recursive_operator": True,
            "scale_matrix_residuals": True,
            "address_specific_node_matrix_residuals": True,
            "parallel_fractal_fields": model.config.field_count,
            "field_routing": False,
        },
    }

    with RFS2Writer(
        path,
        model_metadata=model_metadata,
        max_chunk_bytes=1024 * 1024,
        deflate_level=1,
    ) as writer:
        for name, parameter in model.named_parameters():
            if name.startswith("context_node_operator_residuals."):
                level = int(name.rsplit(".", 1)[1])
                for node_index in range(parameter.shape[0]):
                    _add_tensor(
                        writer,
                        f"param.context_node_operator_residuals.{level}.{node_index}",
                        parameter[node_index],
                        purpose="address_specific_fractal_operator_matrix_residual",
                    )
            else:
                _add_tensor(
                    writer,
                    f"param.{name}",
                    parameter,
                    purpose="trainable_fractal_model_parameter",
                )

        cpu_rng = torch.get_rng_state()
        writer.add_tensor(
            "state.rng.cpu",
            cpu_rng.numpy().tobytes(order="C"),
            dtype="U8",
            shape=list(cpu_rng.shape),
            codec="deflate",
            metadata={"purpose": "resume_random_state"},
        )
        if device.type == "cuda":
            cuda_rng = torch.cuda.get_rng_state(device).cpu()
            writer.add_tensor(
                "state.rng.cuda.0",
                cuda_rng.numpy().tobytes(order="C"),
                dtype="U8",
                shape=list(cuda_rng.shape),
                codec="deflate",
                metadata={"purpose": "resume_cuda_random_state"},
            )
        writer.finalize()


def load_fractal_200m_rfs2(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[HELFractal200M, dict[str, Any], dict[str, torch.Tensor]]:
    target_device = torch.device(device)
    with RFS2Reader(checkpoint_path) as reader:
        reader.verify_integrity()
        metadata = reader.manifest.get("model", {})
        if (
            not isinstance(metadata, dict)
            or metadata.get("model_format") != "HEL-FRACTAL-200M-MODEL"
        ):
            raise ValueError("RFS2 archive does not contain a HEL Fractal 200M model")

        config_data = metadata.get("model_config")
        if not isinstance(config_data, dict):
            raise ValueError("Fractal 200M checkpoint has no model_config")
        config = HELFractal200MConfig(**config_data)
        model = HELFractal200M(config)
        if metadata.get("representation_graph") != model.fractal_graph_manifest():
            raise ValueError("Fractal 200M graph manifest does not match model schema")
        if metadata.get("parameter_count") != model.parameter_count():
            raise ValueError("Fractal 200M parameter count does not match model schema")

        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name.startswith("context_node_operator_residuals."):
                    level = int(name.rsplit(".", 1)[1])
                    for node_index in range(parameter.shape[0]):
                        tensor_name = (
                            f"param.context_node_operator_residuals.{level}.{node_index}"
                        )
                        descriptor = reader.tensors.get(tensor_name)
                        expected_shape = list(parameter[node_index].shape)
                        if (
                            descriptor is None
                            or descriptor.get("dtype") != "F32"
                            or descriptor.get("shape") != expected_shape
                        ):
                            raise ValueError(
                                f"Missing or invalid fractal node tensor: {tensor_name}"
                            )
                        raw = reader.read_tensor(tensor_name)
                        loaded = torch.frombuffer(
                            bytearray(raw), dtype=torch.float32
                        ).reshape(parameter[node_index].shape)
                        parameter[node_index].copy_(loaded)
                else:
                    tensor_name = f"param.{name}"
                    descriptor = reader.tensors.get(tensor_name)
                    if (
                        descriptor is None
                        or descriptor.get("dtype") != "F32"
                        or descriptor.get("shape") != list(parameter.shape)
                    ):
                        raise ValueError(
                            f"Missing or invalid fractal parameter tensor: {tensor_name}"
                        )
                    raw = reader.read_tensor(tensor_name)
                    loaded = torch.frombuffer(
                        bytearray(raw), dtype=torch.float32
                    ).reshape(parameter.shape)
                    parameter.copy_(loaded)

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

    if model.parameter_count() != 200_059_551:
        raise ValueError(
            f"Expected 200,059,551 parameters, found {model.parameter_count():,}"
        )
    model.to(target_device)
    return model, metadata, runtime_state


if __name__ == "__main__":
    config = HELFractal200MConfig()
    model = HELFractal200M(config)
    print(
        f"HEL Fractal 200M | parameters={model.parameter_count():,} "
        f"| expected={model.expected_parameter_count():,}"
    )
