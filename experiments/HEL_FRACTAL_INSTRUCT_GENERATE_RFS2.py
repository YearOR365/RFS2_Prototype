from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from hel.byte_sampling import UTF8Constraint, sample_token

from hel.fractal_instruct import BOS_ID, EOS_ID, HELFractalInstructModel
from hel.fractal_context import build_training_aligned_context
from hel.fractal_instruct_storage import DEFAULT_MODEL_STORE, load_model_from_rfs2, resolve_model_revision


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access it")
        return torch.device("cuda")
    if torch.cuda.is_available():
        free_bytes, _total = torch.cuda.mem_get_info()
        if free_bytes >= 768 * 1024 * 1024:
            return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate text with HEL Fractal Instruct using an RFS2 checkpoint."
    )
    parser.add_argument("--model-store-dir", type=Path, default=DEFAULT_MODEL_STORE)
    parser.add_argument("--revision", default="best")
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt")
    prompt_group.add_argument("--prompt-file", type=Path)
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument(
        "--context-policy",
        choices=("training-anchored", "full"),
        default="training-anchored",
        help="training-anchored mirrors the trainer window layout; full keeps the entire prompt and never re-anchors",
    )
    parser.add_argument(
        "--sequence-bytes",
        type=int,
        default=0,
        help="Training window size; 0 reads it from checkpoint metadata (fallback 384)",
    )
    parser.add_argument(
        "--precision",
        choices=("checkpoint", "fp32", "fp16"),
        default="checkpoint",
        help="checkpoint follows saved training AMP policy; fp32/fp16 explicitly override it",
    )
    parser.add_argument("--max-new-bytes", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--cache-budget-mib", type=int, default=0, help="0 uses an automatic per-run cache budget")
    parser.add_argument("--graph-dir", type=Path, help="Optional read-only RFS2 DG05 semantic-memory store")
    parser.add_argument("--graph-family-id", default="hel.dynamic-growth")
    parser.add_argument("--graph-revision")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--evidence-limit", type=int, default=8)
    parser.add_argument("--expansion-depth", type=int, default=1)
    parser.add_argument("--graph-cache-mib", type=int, default=32)
    parser.add_argument("--save-text", type=Path)
    args = parser.parse_args()

    if args.max_new_bytes < 1:
        raise ValueError("--max-new-bytes must be positive")
    if args.sequence_bytes < 0 or (args.sequence_bytes > 0 and args.sequence_bytes < 4):
        raise ValueError("--sequence-bytes must be 0 (metadata) or >=4")
    if args.temperature < 0:
        raise ValueError("--temperature cannot be negative")
    if args.top_k < 0:
        raise ValueError("--top-k cannot be negative")
    if args.cache_budget_mib < 0:
        raise ValueError("--cache-budget-mib cannot be negative")
    if args.evidence_limit < 0 or args.expansion_depth < 0:
        raise ValueError("evidence-limit and expansion-depth cannot be negative")
    if args.graph_cache_mib <= 0:
        raise ValueError("--graph-cache-mib must be positive")

    cores = os.cpu_count() or 1
    threads = args.cpu_threads if args.cpu_threads > 0 else cores
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(max(1, min(4, threads)))
    except RuntimeError:
        pass

    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    revision = resolve_model_revision(args.model_store_dir, args.revision)
    model, metadata = load_model_from_rfs2(args.model_store_dir, revision, device)
    model.eval()
    saved_training_config = metadata.get("training_config", {})
    saved_sequence_bytes = (
        int(saved_training_config.get("sequence_bytes", 384))
        if isinstance(saved_training_config, dict) else 384
    )
    sequence_bytes = int(args.sequence_bytes or saved_sequence_bytes or 384)
    checkpoint_amp = bool(
        saved_training_config.get("amp", False)
        if isinstance(saved_training_config, dict) else False
    )
    requested_amp = (
        checkpoint_amp if args.precision == "checkpoint"
        else args.precision == "fp16"
    )
    if args.precision == "fp16" and device.type != "cuda":
        raise ValueError("Explicit FP16 generation is supported only on CUDA")
    # The checkpoint may have been trained with AMP on CUDA; on CPU use FP32.
    use_amp = requested_amp and device.type == "cuda"
    generation_stride = sequence_bytes - max(1, sequence_bytes // 2)

    if args.prompt_file:
        prompt_text = args.prompt_file.read_text(encoding="utf-8")
    else:
        prompt_text = str(args.prompt)

    graph_report: dict[str, Any] | None = None
    if args.graph_dir is not None:
        from hel.rfs2_graph import RFS2GraphRepository

        repository = RFS2GraphRepository(
            str(args.graph_dir.expanduser().resolve(strict=True)),
            args.graph_family_id,
        )
        graph_revision = (
            repository.store.latest_revision()
            if args.graph_revision is None
            else args.graph_revision
        )
        graph_state = repository.load_state(
            graph_revision,
            legacy_cache_bytes=args.graph_cache_mib * 1024 * 1024,
        )
        try:
            memory = graph_state.query(
                prompt_text,
                args.language,
                evidence_limit=args.evidence_limit,
                expansion_depth=args.expansion_depth,
            )
        finally:
            graph_state.close()

        evidence = list(memory.get("evidence", []))
        evidence_lines: list[str] = []
        for item in evidence:
            neighbours = [
                str(value).strip()
                for value in item.get("neighboring_sentences", [])
                if str(value).strip()
            ]
            evidence_lines.extend(neighbours)
            sentence = str(item.get("sentence", "")).strip()
            if sentence:
                evidence_lines.append(sentence)

        graph_report = {
            "graph_revision": graph_revision,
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
    else:
        evidence_lines = []

    if args.raw_prompt:
        formatted_prompt = prompt_text
    else:
        sections: list[str] = []
        if evidence_lines:
            sections.append(
                "### Система:\n"
                "Используй найденные фрагменты памяти как справочный контекст. "
                "Не выдумывай факты, которых нет в запросе или памяти."
            )
            sections.append("### Контекст:\n" + "\n".join(evidence_lines))
        sections.append("### Инструкция:\n" + prompt_text.strip())
        formatted_prompt = "\n".join(sections) + "\n### Ответ:\n"

    prompt_bytes = formatted_prompt.encode("utf-8")
    prompt_ids = [BOS_ID, *prompt_bytes]
    if args.context_policy == "training-anchored":
        initial_context_ids = build_training_aligned_context(
            prompt_ids, [], sequence_bytes
        )
    else:
        initial_context_ids = prompt_ids
    input_ids = torch.tensor(
        [initial_context_ids],
        dtype=torch.long,
        device=device,
    )

    if args.cache_budget_mib > 0:
        cache_budget_bytes = args.cache_budget_mib * 1024 * 1024
    elif device.type == "cuda":
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
        cache_budget_bytes = min(1536 * 1024 * 1024, int(free_bytes * 0.50))
    else:
        cache_budget_bytes = 1024 * 1024 * 1024

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        free_start, total_gpu = torch.cuda.mem_get_info(device)
    else:
        gpu_name = None
        free_start = total_gpu = 0

    generated = bytearray()
    constraint = UTF8Constraint()
    context_resets = 0
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=use_amp,
        ):
            logits, state = model.prefill(
                input_ids,
                cache_budget_bytes=cache_budget_bytes,
            )
            stopped_on_eos = False
            for _ in range(args.max_new_bytes):
                if (
                    args.context_policy == "training-anchored"
                    and generated
                    and len(generated) % generation_stride == 0
                ):
                    # Each training target window starts a fresh local Fractal/KV state.
                    # Rebuild the same prompt + recent-answer context at the same boundary.
                    window_context_ids = build_training_aligned_context(
                        prompt_ids, list(generated), sequence_bytes
                    )
                    window_input = torch.tensor(
                        [window_context_ids], dtype=torch.long, device=device
                    )
                    logits, state = model.prefill(
                        window_input,
                        cache_budget_bytes=cache_budget_bytes,
                    )
                    context_resets += 1
                token_id = sample_token(
                    logits[0],
                    constraint,
                    greedy=args.greedy,
                    temperature=args.temperature,
                    top_k=args.top_k,
                )
                if token_id == EOS_ID:
                    stopped_on_eos = True
                    break
                before = len(generated)
                generated.append(token_id)
                constraint.accept(token_id, before)
                logits, state = model.advance(token_id, state)

    if constraint.pending:
        del generated[constraint.pending_start :]

    output_text = bytes(generated).decode("utf-8", errors="strict")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="strict")
    if args.save_text:
        args.save_text.parent.mkdir(parents=True, exist_ok=True)
        args.save_text.write_text(output_text, encoding="utf-8", newline="")

    print(output_text, flush=True)
    report = {
        "generator_checkpoint_revision": revision,
        "global_step": metadata.get("global_step"),
        "active_blocks": metadata.get("active_blocks"),
        "parameters": metadata.get("parameter_count"),
        "device": device.type,
        "seed": args.seed,
        "gpu_name": gpu_name,
        "cpu_threads": torch.get_num_threads(),
        "prompt_bytes": len(prompt_bytes),
        "initial_context_positions": len(initial_context_ids),
        "context_policy": args.context_policy,
        "sequence_bytes": sequence_bytes,
        "generation_stride_bytes": generation_stride,
        "context_resets": context_resets,
        "attention_mode": metadata.get("model_config", {}).get("attention_mode"),
        "checkpoint_training_amp": checkpoint_amp,
        "precision_policy": args.precision,
        "precision_amp_enabled": use_amp,
        "generated_bytes": len(generated),
        "stopped_on_eos": stopped_on_eos,
        "kv_cache_budget_bytes": cache_budget_bytes,
        "kv_cache_length_per_layer": [cache.length for cache in state.caches],
        "gpu_free_bytes_at_start": free_start,
        "gpu_total_bytes": total_gpu,
        "saved_text": str(args.save_text) if args.save_text else None,
        "semantic_memory": graph_report,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
