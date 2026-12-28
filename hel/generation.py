"""RFS2-backed retrieval-grounded generation executors for HEL."""

from __future__ import annotations

import gc
import hashlib
import math
import os
from pathlib import Path
from typing import Any

import torch

from hel.elastic_fractal import (
    FractalExpertStreamState,
    available_host_memory_bytes,
    load_elastic_rfs2,
)

from hel.fractal_02_200m import load_fractal_rfs2
from hel.rfs2_graph import RFS2GraphRepository
from hel.rfs2_self_improvement import RFS2AgentCatalog


class HELGenerationExecutor:
    """Resolve graph evidence, then generate with the RFS2-native Fractal model.

    The semantic graph provides variable-depth memory and provenance. Fractal
    0.2 is a specialized autoregressive byte Executor with its own local
    context_bytes setting; that setting is not a global HEL context limit.
    """

    def __init__(
        self,
        *,
        generator_checkpoint: str | Path,
        graph_root: str | Path,
        graph_family_id: str = "hel.dynamic-growth",
        graph_revision: str | None = None,
        device: str = "auto",
        legacy_cache_bytes: int = 32 * 1024 * 1024,
        registered_agent_id: str | None = None,
        registered_agent_version: str | None = None,
    ) -> None:
        import torch

        if device == "auto":
            target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            target = torch.device(device)
        if target.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        self.generator_checkpoint = Path(generator_checkpoint).expanduser().resolve(strict=True)
        if registered_agent_version is not None and registered_agent_id is None:
            raise ValueError("registered_agent_id is required with registered_agent_version")
        self.repository = RFS2GraphRepository(str(graph_root), graph_family_id)
        self.registered_agent: dict[str, Any] | None = None
        if registered_agent_id is not None:
            catalog = RFS2AgentCatalog(self.repository)
            selected = (
                catalog.active_version(registered_agent_id)
                if registered_agent_version is None
                else catalog.get(registered_agent_id, registered_agent_version)
            )
            if selected is None:
                raise RuntimeError(
                    f"No published active generator is registered for {registered_agent_id!r}"
                )
            if selected.status != "published" or not catalog.is_published(
                selected.agent_id, selected.version
            ):
                raise RuntimeError(
                    f"Generator {selected.key} is not the active published RFS2 version"
                )
            digest = hashlib.sha256()
            with self.generator_checkpoint.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != selected.artifact_sha256:
                raise RuntimeError(
                    "Generator checkpoint SHA-256 does not match the published "
                    f"RFS2 registry artifact {selected.key}"
                )
            self.registered_agent = {
                "agent_id": selected.agent_id,
                "version": selected.version,
                "artifact_uri": selected.artifact_uri,
                "artifact_sha256": selected.artifact_sha256,
                "quality_score": selected.quality_score,
            }
        self.model, self.generator_metadata, self.runtime_state = load_fractal_rfs2(
            self.generator_checkpoint,
            device=target,
        )
        self.model.eval()
        self.device = target
        self.sampling_generator = torch.Generator(device=target)
        cuda_rng = self.runtime_state.get("state.rng.cuda.0")
        cpu_rng = self.runtime_state.get("state.rng.cpu")
        if target.type == "cuda" and cuda_rng is not None:
            self.sampling_generator.set_state(cuda_rng.cpu())
        elif target.type == "cpu" and cpu_rng is not None:
            self.sampling_generator.set_state(cpu_rng.cpu())
        else:
            self.sampling_generator.manual_seed(20261228)
        self.graph_revision = (
            self.repository.store.latest_revision()
            if graph_revision is None
            else graph_revision
        )
        self.graph = self.repository.load_state(
            self.graph_revision,
            legacy_cache_bytes=legacy_cache_bytes,
        )

    def close(self) -> None:
        """Release the lazy RFS2 graph view and its bounded reader/cache pools."""
        graph = getattr(self, "graph", None)
        if graph is not None:
            graph.close()
            self.graph = None

    def __enter__(self) -> "HELGenerationExecutor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @staticmethod
    def _fit_context(
        prompt: str,
        evidence: list[dict[str, Any]],
        context_bytes: int,
    ) -> str:
        question = str(prompt).strip()
        suffix = f"\n\nЗапрос:\n{question}\nОтвет:"
        suffix_bytes = suffix.encode("utf-8")
        if len(suffix_bytes) >= context_bytes:
            return suffix_bytes[-context_bytes:].decode("utf-8", errors="replace")

        budget = context_bytes - len(suffix_bytes)
        evidence_lines: list[str] = []
        used = 0
        # Prefer the highest-ranked evidence returned by HEL.
        for item in evidence:
            sentence = str(item.get("sentence", "")).strip()
            if not sentence:
                continue
            line = f"\n- {sentence}"
            raw = line.encode("utf-8")
            if used + len(raw) > budget:
                remaining = budget - used
                if remaining > 8:
                    raw = raw[-remaining:]
                    evidence_lines.append(raw.decode("utf-8", errors="ignore"))
                break
            evidence_lines.append(line)
            used += len(raw)

        if evidence_lines:
            prefix = "Свидетельства из памяти HEL:" + "".join(evidence_lines)
        else:
            prefix = ""
        combined = (prefix + suffix).encode("utf-8")
        return combined[-context_bytes:].decode("utf-8", errors="replace")

    def generate(
        self,
        prompt: str,
        *,
        language: str,
        max_new_bytes: int = 256,
        temperature: float = 0.8,
        top_k: int = 32,
        greedy: bool = False,
        evidence_limit: int = 8,
        expansion_depth: int = 1,
    ) -> dict[str, Any]:
        import torch

        if max_new_bytes < 0:
            raise ValueError("max_new_bytes must be non-negative")
        if not math_is_finite_positive(temperature):
            raise ValueError("temperature must be finite and positive")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")

        memory = self.graph.query(
            prompt,
            language,
            evidence_limit=evidence_limit,
            expansion_depth=expansion_depth,
        )
        evidence = list(memory["evidence"])
        context_bytes = int(self.model.config.context_bytes)
        augmented_prompt = self._fit_context(prompt, evidence, context_bytes)
        output = bytearray(augmented_prompt.encode("utf-8"))
        generated = bytearray()

        with torch.inference_mode():
            for _ in range(max_new_bytes):
                context = bytes(output[-context_bytes:])
                if len(context) < context_bytes:
                    context = (b" " * (context_bytes - len(context))) + context
                tensor = torch.tensor(
                    list(context),
                    dtype=torch.uint8,
                    device=self.device,
                ).unsqueeze(0)
                logits = self.model.next_byte_logits(tensor)[0].float()
                if greedy:
                    next_byte = int(torch.argmax(logits).item())
                else:
                    logits = logits / float(temperature)
                    if 0 < top_k < logits.numel():
                        values, _ = torch.topk(logits, top_k)
                        cutoff = values[-1]
                        logits = logits.masked_fill(logits < cutoff, float("-inf"))
                    probabilities = torch.softmax(logits, dim=-1)
                    if not torch.isfinite(probabilities).all():
                        raise RuntimeError("Generator produced non-finite byte probabilities")
                    next_byte = int(torch.multinomial(
                        probabilities, 1, generator=self.sampling_generator
                    ).item())
                output.append(next_byte)
                generated.append(next_byte)

        training_state = self.generator_metadata.get("training_state", {})
        return {
            "text": bytes(generated).decode("utf-8", errors="replace"),
            "raw_bytes": bytes(generated),
            "augmented_prompt": augmented_prompt,
            "graph_revision": self.graph_revision,
            "generator_checkpoint": str(self.generator_checkpoint),
            "generator_step": (
                training_state.get("step")
                if isinstance(training_state, dict) else None
            ),
            "device": str(self.device),
            "registered_agent": self.registered_agent,
            "memory": {
                "evidence_count": len(evidence),
                "evidence": [
                    {
                        "source_id": item["source_id"],
                        "source_sha256": item["source_sha256"],
                        "byte_start": item["byte_start"],
                        "byte_end": item["byte_end"],
                        "matched_domains": item["matched_domains"],
                    }
                    for item in evidence
                ],
                "interpretation": memory["interpretation"],
            },
        }


def math_is_finite_positive(value: float) -> bool:
    import math
    return math.isfinite(float(value)) and float(value) > 0.0



class HELElasticGenerationExecutor:
    """Autoregressive HEL executor backed by a dynamically growing RFS2 model.

    The legacy HELGenerationExecutor above remains bound to Fractal 0.2.
    This executor loads HEL Elastic Fractal RFS2 revisions and optionally
    augments prompts with evidence from the separate DG05 RFS2 semantic graph.
    """

    def __init__(
        self,
        *,
        generator_checkpoint: str | Path,
        graph_root: str | Path | None = None,
        graph_family_id: str = "hel.dynamic-growth",
        graph_revision: str | None = None,
        device: str = "auto",
        cpu_threads: int = 0,
        graph_cache_bytes: int = 32 * 1024 * 1024,
        sampling_seed: int = 20261228,
        max_host_memory_bytes: int | None = None,
    ) -> None:
        cpu_count = max(1, os.cpu_count() or 1)
        self.cpu_threads = (
            cpu_count if cpu_threads <= 0 else min(cpu_count, cpu_threads)
        )
        torch.set_num_threads(self.cpu_threads)
        try:
            torch.set_num_interop_threads(max(1, min(4, self.cpu_threads)))
        except RuntimeError:
            pass

        if device == "auto":
            if torch.cuda.is_available():
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(0)
                    target = torch.device(
                        "cuda" if free_bytes >= 768 * 1024 * 1024 else "cpu"
                    )
                except Exception:
                    target = torch.device("cpu")
            else:
                target = torch.device("cpu")
        else:
            target = torch.device(device)
        if target.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        self.generator_checkpoint = Path(generator_checkpoint).expanduser().resolve(
            strict=True
        )
        self.device = target
        self.max_host_memory_bytes = max_host_memory_bytes
        self.model: Any = None
        self.generator_metadata: dict[str, Any] | None = None
        self.runtime_state: dict[str, Any] | None = None
        self._loaded_language: str | None = None
        self.sampling_generator = torch.Generator(device=target)
        self.sampling_generator.manual_seed(int(sampling_seed))

        if graph_cache_bytes <= 0:
            raise ValueError("graph_cache_bytes must be positive")
        self.repository = None
        self.graph = None
        self.graph_revision = None
        if graph_root is not None:
            self.repository = RFS2GraphRepository(
                str(Path(graph_root).expanduser().resolve(strict=True)),
                graph_family_id,
            )
            self.graph_revision = (
                self.repository.store.latest_revision()
                if graph_revision is None
                else graph_revision
            )
            self.graph = self.repository.load_state(
                self.graph_revision,
                legacy_cache_bytes=graph_cache_bytes,
            )

    def close(self) -> None:
        graph = getattr(self, "graph", None)
        if graph is not None:
            graph.close()
            self.graph = None

    def __enter__(self) -> "HELElasticGenerationExecutor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _ensure_model_loaded(self, language: str) -> None:
        if self.model is not None and self._loaded_language == language:
            return

        # Release the previous route before loading another language. This
        # keeps VRAM/RAM proportional to the requested expert family instead
        # of the total number of language specialists in the RFS2 catalogue.
        self.model = None
        self.generator_metadata = None
        self.runtime_state = None
        if self.device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        model, metadata, runtime_state = load_elastic_rfs2(
            self.generator_checkpoint,
            device=self.device,
            include_candidate=False,
            max_host_memory_bytes=self.max_host_memory_bytes,
            language=language,
        )
        model.eval()
        self.model = model
        self.generator_metadata = metadata
        self.runtime_state = runtime_state
        self._loaded_language = language

    @staticmethod
    def _utf8_allowed_mask(
        remaining: int,
        minimum: int,
        maximum: int,
        device: Any,
    ) -> torch.Tensor:
        mask = torch.zeros(256, dtype=torch.bool, device=device)
        if remaining > 0:
            mask[minimum:maximum + 1] = True
        else:
            mask[0:0x80] = True
            mask[0xC2:0xE0] = True
            mask[0xE0:0xF0] = True
            mask[0xF0:0xF5] = True
        return mask

    @staticmethod
    def _advance_utf8_state(
        byte_value: int,
        remaining: int,
        minimum: int,
        maximum: int,
    ) -> tuple[int, int, int]:
        if remaining > 0:
            return remaining - 1, 0x80, 0xBF
        if 0xC2 <= byte_value <= 0xDF:
            return 1, 0x80, 0xBF
        if byte_value == 0xE0:
            return 2, 0xA0, 0xBF
        if 0xE1 <= byte_value <= 0xEC or 0xEE <= byte_value <= 0xEF:
            return 2, 0x80, 0xBF
        if byte_value == 0xED:
            return 2, 0x80, 0x9F
        if byte_value == 0xF0:
            return 3, 0x90, 0xBF
        if 0xF1 <= byte_value <= 0xF3:
            return 3, 0x80, 0xBF
        if byte_value == 0xF4:
            return 3, 0x80, 0x8F
        return 0, 0x80, 0xBF

    def _augment_prompt(
        self,
        prompt: str,
        language: str,
        evidence_limit: int,
        expansion_depth: int,
    ) -> tuple[str, dict[str, Any] | None]:
        if self.graph is None:
            return prompt, None

        memory = self.graph.query(
            prompt,
            language,
            evidence_limit=evidence_limit,
            expansion_depth=expansion_depth,
        )
        evidence = list(memory.get("evidence", []))
        lines: list[str] = []
        for item in evidence:
            neighbors = [
                str(value).strip()
                for value in item.get("neighboring_sentences", [])
                if str(value).strip()
            ]
            lines.extend(f"- {value}" for value in neighbors)
            sentence = str(item.get("sentence", "")).strip()
            if sentence:
                lines.append(f"- {sentence}")

        augmented = prompt
        if lines:
            augmented = (
                "Контекст памяти HEL (проверяемые фрагменты):\n"
                + "\n".join(lines)
                + "\n\nЗапрос:\n"
                + prompt
                + "\nОтвет:"
            )
        report = {
            "graph_revision": self.graph_revision,
            "evidence_count": len(evidence),
            "evidence": [
                {
                    "source_id": item.get("source_id"),
                    "source_sha256": item.get("source_sha256"),
                    "byte_start": item.get("byte_start"),
                    "byte_end": item.get("byte_end"),
                    "matched_domains": item.get("matched_domains"),
                }
                for item in evidence
            ],
            "interpretation": memory.get("interpretation"),
        }
        return augmented, report

    def _prepare_stream_states(
        self,
        initial_context: bytes,
        language: str,
    ) -> list[FractalExpertStreamState]:
        if self.model is None:
            raise RuntimeError("The HEL Elastic Fractal model is not loaded")
        routed_indices = self.model.expert_indices_for_language(language)
        if not routed_indices:
            raise RuntimeError(f"No fractal experts are routed for language {language!r}")
        routed_index_set = set(routed_indices)

        # Release accelerator memory held by experts from the previous request
        # before bringing the currently routed language specialists onto CUDA.
        for index, expert in enumerate(self.model.experts):
            if (
                index not in routed_index_set
                and next(expert.parameters()).device.type == "cuda"
            ):
                expert.to(device=torch.device("cpu"))

        routed_experts = [self.model.experts[index] for index in routed_indices]

        # Inference initially loads only the universal expert to CUDA. Move the
        # matching specialists as well when their weights plus prompt-tree
        # working set fit in current free VRAM with a safety reserve.
        if self.device.type == "cuda":
            try:
                free_gpu, _ = torch.cuda.mem_get_info(self.device)
            except Exception:
                free_gpu = 0
            estimated_weights = sum(
                sum(parameter.numel() * 4 for parameter in expert.parameters())
                for expert in routed_experts
                if next(expert.parameters()).device.type == "cpu"
            )
            estimated_tree = (
                sum(expert.width for expert in routed_experts)
                * len(initial_context) * 4 * 4
            )
            if estimated_weights + estimated_tree <= max(
                0, int(free_gpu) - 768 * 1024 * 1024
            ):
                for expert in routed_experts:
                    if next(expert.parameters()).device.type == "cpu":
                        expert.to(device=self.device)

        gpu_experts = [
            expert for expert in routed_experts
            if next(expert.parameters()).device.type == "cuda"
        ]
        if gpu_experts:
            estimated_gpu_bytes = (
                sum(expert.width for expert in gpu_experts)
                * len(initial_context) * 4 * 4
            )
            try:
                free_gpu, _ = torch.cuda.mem_get_info(self.device)
            except Exception:
                free_gpu = 0
            if estimated_gpu_bytes > max(
                0, int(free_gpu) - 512 * 1024 * 1024
            ):
                for expert in gpu_experts:
                    expert.to(device=torch.device("cpu"))

        cpu_experts = [
            expert for expert in routed_experts
            if next(expert.parameters()).device.type == "cpu"
        ]
        if cpu_experts:
            estimated_cpu_bytes = (
                sum(expert.width for expert in cpu_experts)
                * len(initial_context) * 4 * 4
            )
            available_cpu = available_host_memory_bytes()
            if (
                available_cpu is not None
                and estimated_cpu_bytes > int(available_cpu * 0.50)
            ):
                raise MemoryError(
                    "The initial prompt/context tree is estimated to need "
                    f"{estimated_cpu_bytes:,} temporary RAM bytes, but only "
                    f"{available_cpu:,} bytes are currently available. "
                    "Reduce the initial context budget or free system RAM."
                )

        return [
            FractalExpertStreamState(expert, initial_context)
            for expert in routed_experts
        ]
    def generate(
        self,
        prompt: str,
        *,
        language: str = "ru",
        max_new_bytes: int = 512,
        temperature: float = 0.8,
        top_k: int = 40,
        greedy: bool = False,
        context_budget_bytes: int = 4096,
        evidence_limit: int = 8,
        expansion_depth: int = 1,
    ) -> dict[str, Any]:
        if max_new_bytes < 0:
            raise ValueError("max_new_bytes must be non-negative")
        if not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if top_k < 0 or context_budget_bytes < 0:
            raise ValueError("top_k and context_budget_bytes must be non-negative")
        if evidence_limit < 0 or expansion_depth < 0:
            raise ValueError("evidence_limit and expansion_depth must be non-negative")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("language must be a non-empty language ID")

        self._ensure_model_loaded(language)
        prompt = str(prompt)
        augmented_prompt, memory_report = self._augment_prompt(
            prompt, language, evidence_limit, expansion_depth
        )
        raw_prompt = augmented_prompt.encode("utf-8")
        if not raw_prompt:
            raw_prompt = b"\n"

        output = bytearray(raw_prompt)
        generated = bytearray()
        initial_context = (
            bytes(output[-context_budget_bytes:])
            if context_budget_bytes else bytes(output)
        )
        if not initial_context:
            initial_context = b"\n"
        utf8_remaining = 0
        utf8_minimum = 0x80
        utf8_maximum = 0xBF
        utf8_pending_start: int | None = None

        # Build the initial recursive trees without autograd history. Unlike
        # training, generation never backpropagates through prompt encoding;
        # retaining those graphs would waste RAM/VRAM in proportion to prompt size.
        with torch.inference_mode():
            stream_states = self._prepare_stream_states(initial_context, language)
            for _ in range(max_new_bytes):
                logits = None
                for state in stream_states:
                    contribution = state.logits()
                    if contribution.device != self.device:
                        contribution = contribution.to(
                            device=self.device, non_blocking=True
                        )
                    logits = (
                        contribution if logits is None else logits + contribution
                    )
                if logits is None:
                    raise RuntimeError("No active fractal expert is available")
                logits = logits.float()
                allowed = self._utf8_allowed_mask(
                    utf8_remaining, utf8_minimum, utf8_maximum, self.device
                )
                logits = logits.masked_fill(~allowed, float("-inf"))
                if not bool(torch.isfinite(logits[allowed]).any()):
                    raise RuntimeError("HEL Elastic Fractal produced no finite valid UTF-8 logits")

                if greedy:
                    next_byte = int(torch.argmax(logits).item())
                else:
                    logits = logits / float(temperature)
                    if 0 < top_k < logits.numel():
                        values, _ = torch.topk(logits, top_k)
                        logits = logits.masked_fill(
                            logits < values[-1], float("-inf")
                        )
                    probabilities = torch.softmax(logits, dim=-1)
                    if not bool(torch.isfinite(probabilities).all()):
                        raise RuntimeError(
                            "HEL Elastic Fractal produced invalid byte probabilities"
                        )
                    next_byte = int(torch.multinomial(
                        probabilities, 1, generator=self.sampling_generator
                    ).item())

                output.append(next_byte)
                generated.append(next_byte)
                previous_remaining = utf8_remaining
                (
                    utf8_remaining,
                    utf8_minimum,
                    utf8_maximum,
                ) = self._advance_utf8_state(
                    next_byte, utf8_remaining, utf8_minimum, utf8_maximum
                )
                if previous_remaining == 0 and utf8_remaining > 0:
                    utf8_pending_start = len(generated) - 1
                elif utf8_remaining == 0:
                    utf8_pending_start = None

                for state in stream_states:
                    state.append(next_byte)

        if utf8_pending_start is not None:
            del generated[utf8_pending_start:]
            del output[len(raw_prompt) + utf8_pending_start:]

        if self.generator_metadata is None:
            raise RuntimeError("HEL Elastic Fractal checkpoint metadata is unavailable")
        training_state = self.generator_metadata.get("training_state", {})
        architecture = self.generator_metadata.get("architecture", {})
        return {
            "text": bytes(generated).decode("utf-8", errors="strict"),
            "raw_bytes": bytes(generated),
            "augmented_prompt": augmented_prompt,
            "graph_revision": self.graph_revision,
            "generator_checkpoint": str(self.generator_checkpoint),
            "generator_revision": self.generator_metadata.get("revision_id"),
            "generator_step": (
                training_state.get("global_step")
                if isinstance(training_state, dict) else None
            ),
            "active_branches": len(architecture.get("active_branch_ids", [])),
            "routed_branches": len(stream_states),
            "routed_parameters": sum(
                sum(parameter.numel() for parameter in expert.parameters())
                for expert in (
                    self.model.experts[index]
                    for index in self.model.expert_indices_for_language(language)
                )
            ),
            "active_parameters_total": self.generator_metadata.get("parameter_count_active"),
            "active_parameters_loaded": self.generator_metadata.get(
                "parameter_count_loaded_active"
            ),
            "device": str(self.device),
            "cpu_threads": self.cpu_threads,
            "initial_context_bytes": len(initial_context),
            "generated_bytes": len(generated),
            "memory": memory_report,
        }




__all__ = ["HELGenerationExecutor", "HELElasticGenerationExecutor"]
