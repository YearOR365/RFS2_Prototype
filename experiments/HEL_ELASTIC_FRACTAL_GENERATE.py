from __future__ import annotations

import argparse
import json
from pathlib import Path

from hel.generation import HELElasticGenerationExecutor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate with the RFS2-native HEL Elastic Fractal executor."
    )
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="RFS2 best.rfs2 or latest.rfs2 pointer")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", type=str)
    prompt.add_argument("--prompt-file", type=Path)
    parser.add_argument("--max-new-bytes", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--context-budget-bytes", type=int, default=4096,
                        help="Initial prompt/evidence budget; 0 uses the full prompt")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=0,
                        help="0 uses all available logical CPU cores")
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--graph-dir", type=Path,
                        help="Optional RFS2 DG05 semantic-memory store")
    parser.add_argument("--graph-family-id", type=str, default="hel.dynamic-growth")
    parser.add_argument("--graph-revision", type=str)
    parser.add_argument("--language", type=str, default="ru")
    parser.add_argument("--evidence-limit", type=int, default=8)
    parser.add_argument("--expansion-depth", type=int, default=1)
    parser.add_argument("--graph-cache-mib", type=int, default=32)
    parser.add_argument("--save-text", type=Path)
    parser.add_argument("--save-bytes", type=Path)
    args = parser.parse_args()

    if args.max_new_bytes < 0:
        raise ValueError("--max-new-bytes must be non-negative")
    if args.top_k < 0 or args.context_budget_bytes < 0:
        raise ValueError("--top-k and context budget must be non-negative")
    if args.evidence_limit < 0 or args.expansion_depth < 0:
        raise ValueError("Evidence limit and expansion depth must be non-negative")
    if args.graph_cache_mib <= 0:
        raise ValueError("--graph-cache-mib must be positive")

    prompt_text = (
        args.prompt_file.read_text(encoding="utf-8")
        if args.prompt_file is not None
        else args.prompt
    )

    with HELElasticGenerationExecutor(
        generator_checkpoint=args.checkpoint,
        graph_root=args.graph_dir,
        graph_family_id=args.graph_family_id,
        graph_revision=args.graph_revision,
        device=args.device,
        cpu_threads=args.cpu_threads,
        legacy_cache_bytes=args.graph_cache_mib * 1024 * 1024,
        sampling_seed=args.seed,
    ) as executor:
        result = executor.generate(
            prompt_text,
            language=args.language,
            max_new_bytes=args.max_new_bytes,
            temperature=args.temperature,
            top_k=args.top_k,
            greedy=args.greedy,
            context_budget_bytes=args.context_budget_bytes,
            evidence_limit=args.evidence_limit,
            expansion_depth=args.expansion_depth,
        )

    text = str(result["text"])
    raw_bytes = bytes(result["raw_bytes"])
    if args.save_text is not None:
        args.save_text.parent.mkdir(parents=True, exist_ok=True)
        args.save_text.write_text(text, encoding="utf-8")
    if args.save_bytes is not None:
        args.save_bytes.parent.mkdir(parents=True, exist_ok=True)
        args.save_bytes.write_bytes(raw_bytes)

    print(text)
    report = {
        key: value
        for key, value in result.items()
        if key not in {"text", "raw_bytes", "augmented_prompt"}
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
