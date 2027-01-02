from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rfs2.reader import RFS2Reader
from rfs2.tprq_archive import deserialize_hel_tprq_payload


@dataclass(frozen=True)
class HELFractalConfig:
    context_bytes: int = 128
    width: int = 128
    center_shared_signal: bool = False
    positioned_bit_atoms: bool = False
    byte_logit_bias: bool = False

    @property
    def bit_levels(self) -> int:
        return 3

    @property
    def context_levels(self) -> int:
        return (self.context_bytes - 1).bit_length()

    @property
    def total_levels(self) -> int:
        return self.bit_levels + self.context_levels

    def validate(self) -> None:
        if not isinstance(self.context_bytes, int) or self.context_bytes < 1:
            raise ValueError("context_bytes must be a positive integer")
        if not isinstance(self.width, int) or self.width < 8:
            raise ValueError("width must be an integer of at least 8; there is no configured upper bound")
        if type(self.center_shared_signal) is not bool:
            raise ValueError("center_shared_signal must be a boolean")
        if type(self.positioned_bit_atoms) is not bool:
            raise ValueError("positioned_bit_atoms must be a boolean")
        if type(self.byte_logit_bias) is not bool:
            raise ValueError("byte_logit_bias must be a boolean")


class FractalComposer(nn.Module):
    """One shared binary composition rule, reused at every recursive scale.

    The output of a node depends on two ordered source domains, a fixed reversible
    channel transform, one shared rule, a scale residual and a node-local residual.
    No dense projection matrix is used by this operator.
    """

    def __init__(
        self,
        width: int,
        total_levels: int,
        center_shared_signal: bool = False,
    ) -> None:
        super().__init__()
        if type(center_shared_signal) is not bool:
            raise ValueError("center_shared_signal must be a boolean")
        self.center_shared_signal = center_shared_signal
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

        left_view = torch.roll(left, shifts=1, dims=-1)
        right_view = torch.roll(right, shifts=3, dims=-1)
        cross_view = torch.roll(left * right, shifts=5, dims=-1)
        if self.center_shared_signal:
            # Remove only the per-node channel mean of the three shared,
            # content-dependent base_rule terms. Scale residuals, both channel
            # biases and the node-local residual remain outside this centering.
            shared_signal = (
                self.base_rule[0] * left_view
                + self.base_rule[1] * right_view
                + self.base_rule[2] * cross_view
            )
            shared_signal = shared_signal - shared_signal.mean(
                dim=-1, keepdim=True
            )
            level_rule = self.level_residual[level]
            merged = (
                shared_signal
                + level_rule[0] * left_view
                + level_rule[1] * right_view
                + level_rule[2] * cross_view
                + self.base_rule[3]
                + level_rule[3]
            )
        else:
            # Preserve the original baseline arithmetic exactly when disabled.
            rule = self.base_rule + self.level_residual[level]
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
        self._topology_version = 0

        self.bit_atoms = nn.Parameter(torch.randn(2, config.width) * 0.20)
        self.bit_position_offsets: nn.Parameter | None = None
        if config.positioned_bit_atoms:
            # Small learnable offsets distinguish the eight bit positions while
            # retaining the two shared binary base atoms as the common substrate.
            self.bit_position_offsets = nn.Parameter(
                torch.randn(8, 2, config.width) * 0.04
            )
        self.byte_logit_bias: nn.Parameter | None = None
        if config.byte_logit_bias:
            self.byte_logit_bias = nn.Parameter(torch.zeros(256))
        self.composer = FractalComposer(
            config.width,
            config.total_levels,
            center_shared_signal=config.center_shared_signal,
        )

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
                    torch.zeros(
                        (config.context_bytes + (2 ** (level + 1)) - 1)
                        // (2 ** (level + 1)),
                        config.width,
                    )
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

    def parameter_count_for_width(self, new_width: int) -> int:
        """Predict exact trainable parameter count for a channel-width change.

        All current trainable tensors are either width-independent scalars or have
        the channel dimension last. Fail closed if a future parameter breaks this
        contract, rather than underestimating a pre-allocation memory budget.
        """
        if not isinstance(new_width, int) or new_width < 1:
            raise ValueError("new_width must be a positive integer")

        fixed_parameters = 0
        parameters_per_channel = 0
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.ndim == 0 or name == "byte_logit_bias":
                fixed_parameters += parameter.numel()
            elif parameter.shape[-1] == self.config.width:
                parameters_per_channel += parameter.numel() // self.config.width
            else:
                raise RuntimeError(
                    f"Cannot safely predict width scaling for parameter {name} "
                    f"with shape {tuple(parameter.shape)}"
                )
        return fixed_parameters + parameters_per_channel * new_width

    def config_dict(self) -> dict[str, int | bool]:
        return asdict(self.config)

    def _ensure_context_capacity(self, required_bytes: int) -> None:
        """Grow the context tree geometrically; the configured size is not a hard ceiling."""
        if required_bytes < 1:
            raise ValueError("A fractal context must contain at least one byte")
        if required_bytes <= self.config.context_bytes:
            return

        # Generation commonly runs under inference_mode. Only disable it when
        # allocating new topology; ordinary per-byte appends avoid this overhead.
        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False):
                self._ensure_context_capacity(required_bytes)
            return

        new_capacity = 1 << (required_bytes - 1).bit_length()
        old_config = self.config
        new_config = HELFractalConfig(
            context_bytes=new_capacity,
            width=old_config.width,
            center_shared_signal=old_config.center_shared_signal,
            positioned_bit_atoms=old_config.positioned_bit_atoms,
            byte_logit_bias=old_config.byte_logit_bias,
        )
        old_levels = self.composer.level_residual
        if new_config.context_levels > old_config.context_levels:
            expanded_levels = old_levels.detach().new_zeros(
                (new_config.total_levels, 4, old_config.width)
            )
            with torch.no_grad():
                expanded_levels[: old_levels.shape[0]].copy_(old_levels.detach())
            self.composer.level_residual = nn.Parameter(expanded_levels)

        expanded_node_residuals: list[nn.Parameter] = []
        for level in range(new_config.context_levels):
            node_count = (
                new_capacity + (2 ** (level + 1)) - 1
            ) // (2 ** (level + 1))
            if level < len(self.context_node_residuals):
                current = self.context_node_residuals[level]
                if node_count <= current.shape[0]:
                    expanded_node_residuals.append(current)
                    continue
                expanded = current.detach().new_zeros((node_count, old_config.width))
                with torch.no_grad():
                    expanded[: current.shape[0]].copy_(current.detach())
            else:
                expanded = self.bit_atoms.detach().new_zeros(
                    (node_count, old_config.width)
                )
            expanded_node_residuals.append(nn.Parameter(expanded))

        self.context_node_residuals = nn.ParameterList(expanded_node_residuals)
        self.config = new_config

    def grow_width(self, new_width: int) -> None:
        """Expand channels while preserving old values; call only on an isolated candidate."""
        if not isinstance(new_width, int) or new_width <= self.config.width:
            raise ValueError("new_width must be an integer greater than the current width")

        old_width = self.config.width
        extra = new_width - old_width

        atoms = self.bit_atoms.detach().new_empty((2, new_width))
        atoms[:, :old_width].copy_(self.bit_atoms.detach())
        atoms[:, old_width:].normal_(mean=0.0, std=0.20)
        self.bit_atoms = nn.Parameter(atoms)
        if self.bit_position_offsets is not None:
            old_offsets = self.bit_position_offsets.detach()
            expanded_offsets = old_offsets.new_zeros((8, 2, new_width))
            expanded_offsets[:, :, :old_width].copy_(old_offsets)
            expanded_offsets[:, :, old_width:].normal_(mean=0.0, std=0.04)
            self.bit_position_offsets = nn.Parameter(expanded_offsets)

        base_rule = self.composer.base_rule.detach().new_zeros((4, new_width))
        base_rule[:, :old_width].copy_(self.composer.base_rule.detach())
        base_rule[0, old_width:].fill_(0.85)
        base_rule[1, old_width:].fill_(0.85)
        base_rule[2, old_width:].fill_(0.20)
        self.composer.base_rule = nn.Parameter(base_rule)

        level_residual = self.composer.level_residual.detach().new_zeros(
            (self.composer.level_residual.shape[0], 4, new_width)
        )
        level_residual[:, :, :old_width].copy_(self.composer.level_residual.detach())
        self.composer.level_residual = nn.Parameter(level_residual)

        self.bit_node_residuals = nn.ParameterList(
            [
                nn.Parameter(
                    torch.cat(
                        [value.detach(), value.detach().new_zeros((value.shape[0], extra))],
                        dim=-1,
                    )
                )
                for value in self.bit_node_residuals
            ]
        )
        self.context_node_residuals = nn.ParameterList(
            [
                nn.Parameter(
                    torch.cat(
                        [value.detach(), value.detach().new_zeros((value.shape[0], extra))],
                        dim=-1,
                    )
                )
                for value in self.context_node_residuals
            ]
        )

        self.query_gain = nn.Parameter(
            torch.cat(
                [self.query_gain.detach(), self.query_gain.detach().new_ones(extra)]
            )
        )
        self.query_shift = nn.Parameter(
            torch.cat(
                [
                    self.query_shift.detach(),
                    self.query_shift.detach().new_full((extra,), 0.05),
                ]
            )
        )
        self.query_bias = nn.Parameter(
            torch.cat(
                [self.query_bias.detach(), self.query_bias.detach().new_zeros(extra)]
            )
        )
        self.config = HELFractalConfig(
            context_bytes=self.config.context_bytes,
            width=new_width,
            center_shared_signal=self.config.center_shared_signal,
            positioned_bit_atoms=self.config.positioned_bit_atoms,
            byte_logit_bias=self.config.byte_logit_bias,
        )
        self._topology_version += 1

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
        if self.bit_position_offsets is None:
            states = torch.where(
                bits.unsqueeze(-1).bool(),
                self.bit_atoms[1],
                self.bit_atoms[0],
            )
        else:
            positioned_atoms = (
                self.bit_atoms.unsqueeze(0)
                + self.bit_position_offsets
            )
            zero_atoms = positioned_atoms[:, 0, :]
            one_atoms = positioned_atoms[:, 1, :]
            states = torch.where(
                bits.unsqueeze(-1).bool(),
                one_atoms,
                zero_atoms,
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
        scores = scores * (scale / math.sqrt(self.config.width))
        if self.byte_logit_bias is not None:
            scores = scores + self.byte_logit_bias
        return scores

    def training_loss(
        self, windows: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Multi-scale continuation for [batch, context_bytes + 1], including ragged trees."""
        if windows.ndim != 2 or windows.shape[1] < 2:
            raise ValueError("Expected byte windows with at least one context byte and one target")
        if windows.dtype != torch.uint8:
            windows = windows.to(dtype=torch.uint8)

        context_length = windows.shape[1] - 1
        self._ensure_context_capacity(context_length)
        nodes = self.encode_bytes(windows[:, :-1])
        prototypes = self.symbol_prototypes(nodes.device)
        losses: list[torch.Tensor] = []
        scale_reports: dict[str, torch.Tensor] = {}
        loss_scales = context_length.bit_length()

        for scale in range(loss_scales):
            span = 1 << scale
            targets = windows[:, span::span].to(dtype=torch.long)
            active_nodes = nodes[:, : targets.shape[1], :]
            if active_nodes.shape[1] != targets.shape[1]:
                raise RuntimeError(
                    f"Fractal scale {span} has {active_nodes.shape[1]} nodes "
                    f"but {targets.shape[1]} continuation targets"
                )
            logits = self.score_nodes(active_nodes, prototypes)
            loss = F.cross_entropy(
                logits.reshape(-1, 256),
                targets.reshape(-1),
            )
            losses.append(loss)
            scale_reports[f"span_{span}"] = loss.detach()

            if scale + 1 < loss_scales:
                node_count = (nodes.shape[1] + 1) // 2
                if nodes.shape[1] % 2:
                    nodes = torch.cat([nodes, torch.zeros_like(nodes[:, :1, :])], dim=1)
                residual = self.context_node_residuals[scale][:node_count].unsqueeze(0)
                nodes = self.composer(
                    nodes[:, 0::2, :],
                    nodes[:, 1::2, :],
                    level=self.config.bit_levels + scale,
                    node_residual=residual,
                )

        # A ragged final group has no power-of-two span target. Supervise its actual
        # root separately so the model learns to use every byte in the supplied context.
        if context_length & (context_length - 1):
            scale = loss_scales - 1
            while nodes.shape[1] > 1:
                node_count = (nodes.shape[1] + 1) // 2
                if nodes.shape[1] % 2:
                    nodes = torch.cat([nodes, torch.zeros_like(nodes[:, :1, :])], dim=1)
                residual = self.context_node_residuals[scale][:node_count].unsqueeze(0)
                nodes = self.composer(
                    nodes[:, 0::2, :],
                    nodes[:, 1::2, :],
                    level=self.config.bit_levels + scale,
                    node_residual=residual,
                )
                scale += 1
            root_logits = self.score_nodes(nodes, prototypes)[:, 0, :]
            root_targets = windows[:, -1].to(dtype=torch.long)
            root_loss = F.cross_entropy(root_logits, root_targets)
            losses.append(root_loss)
            scale_reports[f"span_{context_length}"] = root_loss.detach()

        total = torch.stack(losses).mean()
        return total, scale_reports

    @torch.no_grad()
    def next_byte_logits(self, context: torch.Tensor) -> torch.Tensor:
        """Predict from any non-empty byte context; no configured maximum length."""
        if context.ndim != 2 or context.shape[1] < 1:
            raise ValueError("context must have shape [batch, context_bytes>=1]")
        self._ensure_context_capacity(context.shape[1])
        nodes = self.encode_bytes(context.to(dtype=torch.uint8))
        scale = 0
        while nodes.shape[1] > 1:
            node_count = (nodes.shape[1] + 1) // 2
            if nodes.shape[1] % 2:
                nodes = torch.cat([nodes, torch.zeros_like(nodes[:, :1, :])], dim=1)
            residual = self.context_node_residuals[scale][:node_count].unsqueeze(0)
            nodes = self.composer(
                nodes[:, 0::2, :],
                nodes[:, 1::2, :],
                level=self.config.bit_levels + scale,
                node_residual=residual,
            )
            scale += 1
        prototypes = self.symbol_prototypes(nodes.device)
        return self.score_nodes(nodes, prototypes)[:, 0, :]

    def _compose_context_pair(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        scale: int,
        node_index: int,
    ) -> torch.Tensor:
        residual = self.context_node_residuals[scale][node_index]
        return self.composer(
            left.unsqueeze(0),
            right.unsqueeze(0),
            level=self.config.bit_levels + scale,
            node_residual=residual.unsqueeze(0),
        )[0]

    def new_stream_state(self) -> "HELFractalStreamState":
        return HELFractalStreamState(self)

    @torch.no_grad()
    def next_byte_logits_from_state(
        self, state: "HELFractalStreamState"
    ) -> torch.Tensor:
        if state.model is not self:
            raise ValueError("Stream state belongs to a different HEL Fractal model")
        if state.topology_version != self._topology_version:
            raise RuntimeError("Stream state is stale after a model width mutation")
        root = state.root()
        prototypes = self.symbol_prototypes(root.device)
        return self.score_nodes(root.unsqueeze(0).unsqueeze(0), prototypes)[:, 0, :]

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

        if self.bit_position_offsets is not None:
            nodes.append({
                "id": "symbol.position_offsets",
                "op": "RESIDUAL",
                "tensor": "param.bit_position_offsets",
                "shape": list(self.bit_position_offsets.shape),
                "semantics": "learnable_bit_position_specific_binary_atom_offsets",
            })
        if self.byte_logit_bias is not None:
            nodes.append({
                "id": "symbol.byte_logit_bias",
                "op": "RESIDUAL",
                "tensor": "param.byte_logit_bias",
                "shape": list(self.byte_logit_bias.shape),
                "semantics": "learned_global_byte_class_logit_prior",
            })

        for level in range(self.config.total_levels):
            transform = {
                "kind": "ordered_binary_compose",
                "left_channel_roll": 1,
                "right_channel_roll": 3,
                "cross_channel_roll": 5,
                "nonlinearity": "tanh",
                "scale_index": level,
            }
            if self.config.center_shared_signal:
                transform["shared_signal_centering"] = {
                    "operation": "subtract_per_node_channel_mean",
                    "scope": "sum_of_base_rule_left_right_cross_terms_only",
                    "axis": "channels",
                    "placement": "before_level_residual_bias_and_node_residual",
                }
            nodes.append(
                {
                    "id": f"operator.level.{level}",
                    "op": "DOMAIN_REF",
                    "source": "operator.shared",
                    "transform": transform,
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
            "representation_mode": (
                "recursive_shared_operator_with_channel_centered_shared_signal_and_residuals"
                if self.config.center_shared_signal
                else "recursive_shared_operator_with_scale_and_node_residuals"
            ),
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


class HELFractalStreamState:
    """Incremental binary-carry context tree with O(log n) live node states."""

    def __init__(self, model: HELFractalModel) -> None:
        self.model = model
        self.levels: list[torch.Tensor | None] = []
        self.length = 0
        self.topology_version = model._topology_version

    @torch.no_grad()
    def append(self, value: int) -> None:
        if self.topology_version != self.model._topology_version:
            raise RuntimeError("Stream state is stale after a model width mutation")
        if isinstance(value, bool) or int(value) != value or not 0 <= int(value) <= 255:
            raise ValueError("A stream element must be an integer byte in the range 0..255")

        self.model._ensure_context_capacity(self.length + 1)
        byte_tensor = torch.tensor(
            [int(value)],
            dtype=torch.uint8,
            device=self.model.bit_atoms.device,
        )
        node = self.model.encode_bytes(byte_tensor)[0]
        level = 0

        while True:
            if level == len(self.levels):
                self.levels.append(None)
            left = self.levels[level]
            if left is None:
                self.levels[level] = node.detach()
                break

            self.levels[level] = None
            node_index = self.length // (2 ** (level + 1))
            node = self.model._compose_context_pair(
                left,
                node,
                scale=level,
                node_index=node_index,
            ).detach()
            level += 1

        self.length += 1

    def extend(self, values: bytes | bytearray | list[int]) -> None:
        for value in values:
            self.append(int(value))

    @torch.no_grad()
    def root(self) -> torch.Tensor:
        if self.length < 1:
            raise ValueError("Cannot build a context root from an empty stream")
        if self.topology_version != self.model._topology_version:
            raise RuntimeError("Stream state is stale after a model width mutation")

        # Binary-carry levels are complete chunks ordered from left to right
        # when traversed from the highest occupied level down. Build the final
        # balanced tree from the rightmost (smallest) chunk toward the left.
        # A partial right chunk must first be padded only up to the level of the
        # next stored left chunk; padding it to the final root before joining
        # that carry changes the tree topology for ragged context lengths.
        occupied = [
            index for index, value in enumerate(self.levels) if value is not None
        ]
        if not occupied:
            raise RuntimeError("Fractal stream carry state is corrupt")

        level = occupied[0]
        node = self.levels[level]
        if node is None:
            raise RuntimeError("Fractal stream carry state is corrupt")

        for left_level in occupied[1:]:
            while level < left_level:
                node_index = (self.length - 1) // (2 ** (level + 1))
                node = self.model._compose_context_pair(
                    node,
                    torch.zeros_like(node),
                    scale=level,
                    node_index=node_index,
                )
                level += 1

            if level != left_level:
                raise RuntimeError("Fractal stream carry levels are inconsistent")
            left = self.levels[left_level]
            if left is None:
                raise RuntimeError("Stream carry state changed unexpectedly")
            node_index = (self.length - 1) // (2 ** (level + 1))
            node = self.model._compose_context_pair(
                left,
                node,
                scale=level,
                node_index=node_index,
            )
            level += 1

        target_level = (self.length - 1).bit_length()
        if level != target_level:
            raise RuntimeError("Fractal stream root has an unexpected level")
        return node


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

        model_state = model.state_dict()
        parameter_codec = metadata.get("parameter_codec")
        decoded_quantized: dict[str, Any] = {}
        exact_parameter_names: set[str] | None = None

        if parameter_codec is not None:
            if not isinstance(parameter_codec, dict):
                raise ValueError("HEL parameter_codec metadata must be an object")
            if parameter_codec.get("format") != "TPRQ-0.1-RFS2-BUNDLE":
                raise ValueError("Unsupported HEL parameter codec")
            payload_tensor_name = parameter_codec.get("payload_tensor")
            payload_bytes = parameter_codec.get("payload_bytes")
            if (
                not isinstance(payload_tensor_name, str)
                or not payload_tensor_name
                or payload_tensor_name.startswith("param.")
                or isinstance(payload_bytes, bool)
                or not isinstance(payload_bytes, int)
                or payload_bytes < 0
            ):
                raise ValueError("Invalid HEL TPRQ payload tensor descriptor")
            payload_descriptor = reader.tensors.get(payload_tensor_name)
            if (
                payload_descriptor is None
                or payload_descriptor.get("dtype") != "U8"
                or payload_descriptor.get("shape") != [payload_bytes]
                or payload_descriptor.get("nbytes") != payload_bytes
            ):
                raise ValueError("HEL TPRQ payload tensor is missing or malformed")
            payload = reader.read_tensor(payload_tensor_name)

            quantized_groups = parameter_codec.get("quantized_groups")
            if not isinstance(quantized_groups, dict) or not quantized_groups:
                raise ValueError("HEL TPRQ metadata has no quantized parameter groups")
            expected_tree_shapes: dict[str, tuple[tuple[int, ...], ...]] = {}
            for group in quantized_groups:
                if group not in ("context_node_residuals", "bit_node_residuals"):
                    raise ValueError(f"Unsupported HEL TPRQ parameter group: {group}")
                indexed: dict[int, tuple[int, ...]] = {}
                prefix = group + "."
                for name, tensor in model_state.items():
                    if name.startswith(prefix):
                        suffix = name[len(prefix):]
                        if not suffix.isdigit():
                            raise ValueError(f"Invalid HEL residual parameter name: {name}")
                        indexed[int(suffix)] = tuple(tensor.shape)
                if sorted(indexed) != list(range(len(indexed))) or not indexed:
                    raise ValueError(f"HEL residual group {group} is missing or non-contiguous")
                expected_tree_shapes[group] = tuple(
                    indexed[index] for index in range(len(indexed))
                )

            decoded_quantized = deserialize_hel_tprq_payload(
                parameter_codec,
                payload,
                expected_tree_shapes=expected_tree_shapes,
            )
            exact_names = parameter_codec.get("exact_parameter_names")
            if (
                not isinstance(exact_names, list)
                or any(not isinstance(name, str) or not name for name in exact_names)
                or len(exact_names) != len(set(exact_names))
            ):
                raise ValueError("HEL TPRQ exact_parameter_names must be unique strings")
            exact_parameter_names = set(exact_names)
            expected_exact_names = set(model_state) - set(decoded_quantized)
            if exact_parameter_names != expected_exact_names:
                raise ValueError("HEL TPRQ exact parameter list differs from the model schema")
            archived_exact_names = {
                name[len("param."):]
                for name in reader.tensors
                if name.startswith("param.")
            }
            if archived_exact_names != exact_parameter_names:
                raise ValueError("RFS2 exact parameter tensor list differs from TPRQ metadata")
            if set(decoded_quantized) & exact_parameter_names:
                raise ValueError("HEL TPRQ exact and quantized parameters overlap")

        state: dict[str, torch.Tensor] = {}
        for parameter_name, current in model_state.items():
            if parameter_name in decoded_quantized:
                array = decoded_quantized[parameter_name]
                if tuple(array.shape) != tuple(current.shape):
                    raise ValueError(
                        f"Decoded TPRQ parameter schema mismatch: {parameter_name}"
                    )
                state[parameter_name] = torch.from_numpy(array).to(
                    dtype=current.dtype
                ).clone()
                continue

            tensor_name = f"param.{parameter_name}"
            descriptor = reader.tensors.get(tensor_name)
            if descriptor is None:
                raise ValueError(f"Missing fractal parameter tensor: {tensor_name}")
            if descriptor.get("dtype") != "F32" or descriptor.get("shape") != list(current.shape):
                raise ValueError(f"Fractal parameter schema mismatch: {tensor_name}")
            if exact_parameter_names is not None and parameter_name not in exact_parameter_names:
                raise ValueError(f"Unexpected exact parameter tensor: {tensor_name}")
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
