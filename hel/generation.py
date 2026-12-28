"""Retrieval-grounded generation using HEL graph memory + Fractal 0.2."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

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
        """Release the lazy RFS2 graph readers held by this executor."""
        graph = getattr(self, "graph", None)
        if graph is not None:
            graph.close()
            self.graph = None

    def __enter__(self) -> "HELGenerationExecutor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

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


__all__ = ["HELGenerationExecutor"]
