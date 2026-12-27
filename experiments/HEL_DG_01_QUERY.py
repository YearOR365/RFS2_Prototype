from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.HEL_DG_01_MODEL import HELDynamicGraph


def render_result(result: dict[str, Any]) -> str:
    interpretation = result["interpretation"]
    lines: list[str] = []
    lines.append(
        "Контекстный охват: "
        f"{interpretation['known_surface_count']}/"
        f"{interpretation['token_count']} "
        f"({interpretation['known_surface_rate']:.1%})"
    )
    lines.append("")
    lines.append("Разбор поверхностных форм:")
    for sentence in interpretation["sentences"]:
        lines.append(f"  {sentence['text']}")
        for item in sentence["interpretations"]:
            if item["status"] == "unseen":
                lines.append(f"    • {item['form']}: нет известного домена")
            else:
                sense = item.get("sense_domain_id")
                selected = item.get("selected_domain_id")
                score = item.get("context_fit", 0.0)
                detail = (
                    f"surface={item['surface_domain_id']}, "
                    f"selected={selected}, fit={score:.3f}"
                )
                if sense is not None:
                    detail += f", sense={sense}"
                lines.append(f"    • {item['form']}: {detail}")

    lines.append("")
    lines.append("Связанные свидетельства из обучающих документов:")
    evidence = result["evidence"]
    if not evidence:
        lines.append("  Подходящих сохранённых фрагментов не найдено.")
    for index, item in enumerate(evidence, start=1):
        lines.append(
            f"  [{index}] {item['source_id']} "
            f"bytes={item['byte_start']}..{item['byte_end']} "
            f"matched={item['matched_surfaces']} surfaces/"
            f"{item['matched_domains']} domains"
        )
        lines.append(f"      {item['sentence']}")
        for neighbor in item["neighboring_sentences"]:
            lines.append(f"      ↳ {neighbor}")
    lines.append("")
    lines.append(
        "Примечание: это контекстный графовый поиск и ранняя интерпретация "
        "ролей/смыслов, а не свободная генерация и не доказательство полного понимания."
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query HEL Fractal Dynamic Growth domain/context graph."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--database",
        type=Path,
        help="Path to experiments/hel_dynamic_growth/domain_graph.sqlite3",
    )
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="Restore the HEL domain graph from an RFS2 checkpoint",
    )
    parser.add_argument("--language", default="ru", choices=("ru", "en", "zh"))
    parser.add_argument("--text")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--evidence-limit", type=int, default=8)
    parser.add_argument("--expansion-depth", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.evidence_limit < 0 or args.expansion_depth < 0:
        raise ValueError("Evidence limit and expansion depth must be non-negative")
    if args.interactive and args.text is not None:
        raise ValueError("Use either --text or --interactive, not both")
    if not args.interactive and args.text is None:
        raise ValueError("Provide --text or --interactive")

    if args.database is not None:
        database_path = args.database.expanduser().resolve(strict=True)
    else:
        checkpoint = args.checkpoint.expanduser().resolve(strict=True)
        database_path = checkpoint.with_name(checkpoint.stem + ".query.sqlite3")
        database_path.unlink(missing_ok=True)
        for suffix in ("-wal", "-shm"):
            Path(str(database_path) + suffix).unlink(missing_ok=True)
        metadata = HELDynamicGraph.restore_rfs2_checkpoint(checkpoint, database_path)
        print(
            f"Восстановлен HEL graph: epoch={metadata.get('epoch')} "
            f"domains={metadata.get('domain_count')} "
            f"relations={metadata.get('parameter_count')}"
        )

    with HELDynamicGraph(database_path) as model:
        if args.interactive:
            print("HEL Dynamic Growth context query. Для выхода введи /exit.")
            while True:
                try:
                    query_text = input("HEL> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not query_text or query_text == "/exit":
                    break
                result = model.query(
                    query_text,
                    args.language,
                    evidence_limit=args.evidence_limit,
                    expansion_depth=args.expansion_depth,
                )
                print(
                    json.dumps(result, ensure_ascii=False, indent=2)
                    if args.json
                    else render_result(result)
                )
        else:
            result = model.query(
                args.text,
                args.language,
                evidence_limit=args.evidence_limit,
                expansion_depth=args.expansion_depth,
            )
            print(
                json.dumps(result, ensure_ascii=False, indent=2)
                if args.json
                else render_result(result)
            )


if __name__ == "__main__":
    main()
