from __future__ import annotations

import argparse
import json
from pathlib import Path

from hel.generation import HELGenerationExecutor


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "HEL retrieval-grounded generation: query the RFS2 Dynamic Growth "
            "memory, then continue with the RFS2-native HEL Fractal 0.2 executor."
        )
    )
    parser.add_argument("--generator-checkpoint", type=Path, required=True,
                        help="Trained HEL Fractal 0.2 RFS2 checkpoint")
    parser.add_argument("--graph-dir", type=Path, required=True,
                        help="Directory holding HEL RFS2 graph revision archives")
    parser.add_argument("--family-id", type=str, default="hel.dynamic-growth")
    parser.add_argument("--graph-revision", type=str)
    parser.add_argument("--agent-id", type=str,
                        help="Require an active published RFS2 agent registry entry")
    parser.add_argument("--agent-version", type=str,
                        help="Optional exact version; it must still be the active published version")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--language", type=str, required=True)
    parser.add_argument("--max-new-bytes", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--evidence-limit", type=int, default=8)
    parser.add_argument("--expansion-depth", type=int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--legacy-cache-mib", type=int, default=32,
                        help="Bounded decompressed chunk cache for legacy RFS2 graph columns")
    args = parser.parse_args()

    executor = HELGenerationExecutor(
        generator_checkpoint=args.generator_checkpoint,
        graph_root=args.graph_dir,
        graph_family_id=args.family_id,
        graph_revision=args.graph_revision,
        device=args.device,
        legacy_cache_bytes=args.legacy_cache_mib * 1024 * 1024,
        registered_agent_id=args.agent_id,
        registered_agent_version=args.agent_version,
    )
    try:
        result = executor.generate(
            args.prompt,
            language=args.language,
            max_new_bytes=args.max_new_bytes,
            temperature=args.temperature,
            top_k=args.top_k,
            greedy=args.greedy,
            evidence_limit=args.evidence_limit,
            expansion_depth=args.expansion_depth,
        )
        print(result["text"])
        print(
            json.dumps(
                {
                    "graph_revision": result["graph_revision"],
                    "generator_checkpoint": result["generator_checkpoint"],
                    "generator_step": result["generator_step"],
                    "device": result["device"],
                    "registered_agent": result["registered_agent"],
                    "memory": result["memory"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        executor.close()


if __name__ == "__main__":
    main()
