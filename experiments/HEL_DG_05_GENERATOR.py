from __future__ import annotations

import argparse
import math
import random
import sqlite3
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from experiments.HEL_DG_01_MODEL import normalize_surface, tokenize_surface


class HELGraphTextGenerator:
    """Read-only graph-conditioned sequence generator for HEL DG checkpoints."""

    def __init__(self, database_path: str | Path, language: str = "ru") -> None:
        self.database_path = Path(database_path).expanduser().resolve()
        self.language = language.lower().strip()
        if self.language not in {"ru", "en", "zh"}:
            raise ValueError("language must be one of: ru, en, zh")
        if not self.database_path.is_file():
            raise FileNotFoundError(f"HEL graph database not found: {self.database_path}")

        # Read-only SQLite URI prevents accidental mutation of the canonical graph.
        uri = self.database_path.as_uri() + "?mode=ro"
        self.connection = sqlite3.connect(uri, uri=True, timeout=15.0)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA query_only=ON")
        self.connection.execute("PRAGMA busy_timeout=15000")

        self._domain_cache: dict[int, dict[str, Any] | None] = {}
        self._sense_cache: dict[int, list[int]] = {}
        self._composite_cache: dict[int, tuple[int, int] | None] = {}
        self._surface_for_sense_cache: dict[int, int | None] = {}
        self._expansion_cache: dict[int, list[str]] = {}

        self.graph_schema = self._read_meta("schema_version")
        graph_format = self._read_meta("graph_format")
        if graph_format != "HEL-FRACTAL-DYNAMIC-DOMAIN-GRAPH":
            self.close()
            raise ValueError(f"Unsupported HEL graph format: {graph_format!r}")
        if self.graph_schema != "2":
            self.close()
            raise ValueError(f"Unsupported HEL graph schema: {self.graph_schema!r}")

        row = self.connection.execute(
            "SELECT domain_id FROM domains "
            "WHERE kind='boundary' AND language=? AND label='EOS' "
            "ORDER BY domain_id LIMIT 1",
            (self.language,),
        ).fetchone()
        self.eos_id = None if row is None else int(row["domain_id"])

    def close(self) -> None:
        connection = getattr(self, "connection", None)
        if connection is not None:
            connection.close()
            self.connection = None  # type: ignore[assignment]

    def __enter__(self) -> "HELGraphTextGenerator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _read_meta(self, key: str) -> str | None:
        row = self.connection.execute(
            "SELECT value FROM meta WHERE key=?", (key,)
        ).fetchone()
        return None if row is None else str(row["value"])

    def _domain(self, domain_id: int) -> dict[str, Any] | None:
        if domain_id not in self._domain_cache:
            row = self.connection.execute(
                "SELECT domain_id,kind,label,language,status,support_count "
                "FROM domains WHERE domain_id=?",
                (int(domain_id),),
            ).fetchone()
            self._domain_cache[domain_id] = None if row is None else dict(row)
        return self._domain_cache[domain_id]

    def _senses(self, surface_id: int, limit: int = 8) -> list[int]:
        if surface_id not in self._sense_cache:
            rows = self.connection.execute(
                "SELECT sense_id FROM senses "
                "WHERE surface_domain_id=? AND status='active' "
                "ORDER BY support_count DESC,sense_id LIMIT ?",
                (int(surface_id), int(limit)),
            ).fetchall()
            self._sense_cache[surface_id] = [int(row["sense_id"]) for row in rows]
        return self._sense_cache[surface_id][:limit]

    def _variants(self, domain_id: int) -> list[int]:
        """Relation-owner IDs for a unit: surface plus active senses."""
        domain = self._domain(domain_id)
        if domain is None:
            return []
        if domain["kind"] == "surface":
            return [domain_id, *self._senses(domain_id)]
        return [domain_id]

    def _surface_for_sense(self, sense_id: int) -> int | None:
        if sense_id not in self._surface_for_sense_cache:
            row = self.connection.execute(
                "SELECT surface_domain_id FROM senses WHERE sense_id=?",
                (int(sense_id),),
            ).fetchone()
            self._surface_for_sense_cache[sense_id] = (
                None if row is None else int(row["surface_domain_id"])
            )
        return self._surface_for_sense_cache[sense_id]

    def _unit_domain(self, domain_id: int) -> int:
        """Map a learned sense node back to its observable surface unit."""
        surface_id = self._surface_for_sense(domain_id)
        return domain_id if surface_id is None else surface_id

    def _composite(self, domain_id: int) -> tuple[int, int] | None:
        if domain_id not in self._composite_cache:
            row = self.connection.execute(
                "SELECT left_domain_id,right_domain_id FROM composites "
                "WHERE composite_domain_id=?",
                (int(domain_id),),
            ).fetchone()
            self._composite_cache[domain_id] = (
                None if row is None else
                (int(row["left_domain_id"]), int(row["right_domain_id"]))
            )
        return self._composite_cache[domain_id]

    def _matches_language(self, domain_id: int, visiting: set[int] | None = None) -> bool:
        domain = self._domain(domain_id)
        if domain is None:
            return False
        kind = str(domain["kind"])
        if kind in {"surface", "boundary"}:
            return domain["language"] == self.language
        if kind == "sense":
            surface_id = self._surface_for_sense(domain_id)
            return surface_id is not None and self._matches_language(surface_id, visiting)
        if kind != "composite":
            return False

        active = set() if visiting is None else set(visiting)
        if domain_id in active:
            return False
        active.add(domain_id)
        pair = self._composite(domain_id)
        return (
            pair is not None
            and self._matches_language(pair[0], active)
            and self._matches_language(pair[1], active)
        )

    def _expand_domain(self, domain_id: int, visiting: set[int] | None = None) -> list[str]:
        if domain_id in self._expansion_cache:
            return list(self._expansion_cache[domain_id])

        domain = self._domain(domain_id)
        if domain is None:
            return []
        kind = str(domain["kind"])

        if kind == "sense":
            surface_id = self._surface_for_sense(domain_id)
            result = [] if surface_id is None else self._expand_domain(surface_id, visiting)
        elif kind == "surface":
            result = [str(domain["label"])] if domain["language"] == self.language else []
        elif kind == "composite":
            active = set() if visiting is None else set(visiting)
            if domain_id in active:
                return []
            active.add(domain_id)
            pair = self._composite(domain_id)
            result = (
                [] if pair is None else
                self._expand_domain(pair[0], active) + self._expand_domain(pair[1], active)
            )
        else:
            result = []

        self._expansion_cache[domain_id] = list(result)
        return result

    def _resolve_prompt(self, prompt: str) -> tuple[list[int | None], int]:
        tokens = tokenize_surface(prompt)
        if not tokens:
            raise ValueError("Prompt has no tokens.")

        ids: list[int | None] = []
        last_lexical_index: int | None = None
        last_lexical_known = False

        for index, token in enumerate(tokens):
            row = self.connection.execute(
                "SELECT surface_domain_id FROM surface_index "
                "WHERE language=? AND normalized=?",
                (self.language, normalize_surface(token.form)),
            ).fetchone()
            surface_id = None if row is None else int(row["surface_domain_id"])
            ids.append(surface_id)
            is_lexical = any(
                unicodedata.category(char)[0] in {"L", "N"} for char in token.form
            )
            if is_lexical:
                last_lexical_index = index
                last_lexical_known = surface_id is not None

        if last_lexical_index is None:
            raise ValueError("Prompt must contain at least one lexical token.")
        if not last_lexical_known:
            token = tokens[last_lexical_index].form
            raise ValueError(
                f"The final lexical token {token!r} is absent from the {self.language} graph. "
                "Use a known word as the final seed, or train the graph on this vocabulary."
            )

        history = ids[: last_lexical_index + 1]
        anchor_id = history[-1]
        if anchor_id is None:
            raise RuntimeError("Internal error: selected seed has no surface ID.")
        return history, int(anchor_id)

    def _transition_candidates(self, current_id: int) -> dict[int, float]:
        source_ids = self._variants(current_id)
        if not source_ids:
            return {}

        placeholders = ",".join("?" for _ in source_ids)
        sql = (
            "SELECT fw.feature_domain_id AS candidate_id,fw.weight,"
            "fw.positive_count,fw.negative_count "
            "FROM feature_weights fw "
            "JOIN domains target ON target.domain_id=fw.feature_domain_id "
            "WHERE fw.domain_id IN (" + placeholders + ") "
            "AND fw.role='right' AND ("
            "(target.kind='surface' AND target.language=?) "
            "OR (target.kind='boundary' AND target.language=? AND target.label='EOS') "
            "OR target.kind='composite') "
            "ORDER BY fw.weight DESC,fw.positive_count DESC LIMIT 512"
        )
        rows = self.connection.execute(
            sql, [*source_ids, self.language, self.language]
        ).fetchall()

        scores: dict[int, float] = {}
        for row in rows:
            candidate_id = int(row["candidate_id"])
            if candidate_id != self.eos_id and not self._matches_language(candidate_id):
                continue
            weight = float(row["weight"])
            positive = int(row["positive_count"])
            negative = int(row["negative_count"])
            score = weight + 0.025 * math.log1p(positive) - 0.01 * math.log1p(negative)
            scores[candidate_id] = max(scores.get(candidate_id, -math.inf), score)

        # PRECEDES is a second, count-based source of transitions. Sense targets
        # are mapped back to their surface unit before they enter the decoder.
        edge_rows = self.connection.execute(
            "SELECT target_domain_id,count FROM domain_edges "
            "WHERE source_domain_id IN (" + placeholders + ") "
            "AND edge_type='PRECEDES' ORDER BY count DESC LIMIT 128",
            source_ids,
        ).fetchall()
        for row in edge_rows:
            candidate_id = self._unit_domain(int(row["target_domain_id"]))
            if candidate_id == self.eos_id or not self._matches_language(candidate_id):
                continue
            edge_score = 0.18 * math.log1p(float(row["count"]))
            scores[candidate_id] = max(scores.get(candidate_id, -math.inf), edge_score)

        return scores

    def _context_scores(
        self, candidate_ids: list[int], history: list[int | None]
    ) -> dict[int, float]:
        if not candidate_ids or not history:
            return {}

        context: list[tuple[int, str, float]] = []
        distance = 1
        while distance <= len(history):
            feature_id = history[-distance]
            if feature_id is not None:
                role = "left" if distance == 1 else f"left@{distance}"
                context.append((int(feature_id), role, 1.0 / math.sqrt(distance)))
            distance *= 2
        if not context:
            return {}

        candidate_owner: dict[int, int] = {}
        for candidate_id in candidate_ids:
            for owner_id in self._variants(candidate_id):
                candidate_owner[owner_id] = candidate_id

        owner_ids = list(candidate_owner)
        feature_ids = list(dict.fromkeys(item[0] for item in context))
        roles = list(dict.fromkeys(item[1] for item in context))
        if not owner_ids or not feature_ids:
            return {}

        owner_marks = ",".join("?" for _ in owner_ids)
        feature_marks = ",".join("?" for _ in feature_ids)
        role_marks = ",".join("?" for _ in roles)
        rows = self.connection.execute(
            "SELECT domain_id,role,feature_domain_id,weight FROM feature_weights "
            "WHERE domain_id IN (" + owner_marks + ") "
            "AND role IN (" + role_marks + ") "
            "AND feature_domain_id IN (" + feature_marks + ")",
            [*owner_ids, *roles, *feature_ids],
        ).fetchall()

        per_candidate: dict[int, dict[str, float]] = {}
        for row in rows:
            candidate_id = candidate_owner.get(int(row["domain_id"]))
            if candidate_id is None:
                continue
            role = str(row["role"])
            weight = float(row["weight"])
            current = per_candidate.setdefault(candidate_id, {})
            current[role] = max(current.get(role, -math.inf), weight)

        role_importance = {role: importance for _, role, importance in context}
        result: dict[int, float] = {}
        for candidate_id, values in per_candidate.items():
            weighted_sum = 0.0
            weight_total = 0.0
            for role, value in values.items():
                importance = role_importance[role]
                weighted_sum += value * importance
                weight_total += importance
            if weight_total:
                result[candidate_id] = weighted_sum / weight_total
        return result

    def _append_piece(self, text: str, piece: str) -> str:
        if not piece:
            return text
        if not text or text[-1].isspace():
            return text + piece
        no_space_before = set(",.;:!?%)]}»”’…،؛؟。！？")
        no_space_after = set("([{«“‘")
        if piece[0] in no_space_before or text[-1] in no_space_after:
            return text + piece
        if self.language == "zh":
            return text + piece
        return text + " " + piece

    def _sample(
        self,
        scores: dict[int, float],
        *,
        top_k: int,
        temperature: float,
        rng: random.Random,
        minimum_steps_reached: bool,
        recent_ids: list[int],
    ) -> int | None:
        if not scores:
            return None

        adjusted: list[tuple[int, float]] = []
        recent_counts = Counter(recent_ids[-12:])
        for domain_id, raw_score in scores.items():
            if domain_id == self.eos_id and not minimum_steps_reached:
                continue
            if domain_id != self.eos_id and not self._expand_domain(domain_id):
                continue
            repeat_penalty = min(3, recent_counts.get(domain_id, 0)) * 0.28
            adjusted.append((domain_id, raw_score - repeat_penalty))

        if not adjusted:
            return None
        adjusted.sort(key=lambda item: item[1], reverse=True)
        adjusted = adjusted[: max(1, top_k)]

        scaled = [score / max(0.05, temperature) for _, score in adjusted]
        maximum = max(scaled)
        weights = [math.exp(max(-60.0, value - maximum)) for value in scaled]
        return int(rng.choices([item[0] for item in adjusted], weights=weights, k=1)[0])

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 40,
        top_k: int = 20,
        temperature: float = 0.8,
        seed: int | None = 42,
        context_strength: float = 0.25,
        minimum_tokens: int = 3,
    ) -> dict[str, Any]:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive.")
        if not math.isfinite(context_strength) or context_strength < 0:
            raise ValueError("context_strength must be finite and non-negative.")
        if minimum_tokens < 0:
            raise ValueError("minimum_tokens must be non-negative.")

        history, current_id = self._resolve_prompt(prompt)
        rng = random.Random(seed)
        output = prompt
        generated_units = 0
        generated_words = 0
        recent_ids = [item for item in history if item is not None]
        stop_reason = "max_tokens"

        for _ in range(max_tokens):
            direct_scores = self._transition_candidates(current_id)
            if not direct_scores:
                stop_reason = "no_learned_outgoing_transition"
                break

            # Bound the context re-ranking query so it remains below the
            # traditional SQLite bind-variable limit even when many senses exist.
            candidate_ids = sorted(
                direct_scores, key=direct_scores.get, reverse=True
            )[:96]
            if self.eos_id in direct_scores and self.eos_id not in candidate_ids:
                candidate_ids.append(self.eos_id)
            context_scores = self._context_scores(candidate_ids, history)
            combined = {
                candidate_id: direct_scores[candidate_id]
                + context_strength * context_scores.get(candidate_id, 0.0)
                for candidate_id in candidate_ids
            }

            selected_id = self._sample(
                combined,
                top_k=top_k,
                temperature=temperature,
                rng=rng,
                minimum_steps_reached=generated_units >= minimum_tokens,
                recent_ids=recent_ids,
            )
            if selected_id is None:
                stop_reason = "no_compatible_candidate"
                break
            if selected_id == self.eos_id:
                stop_reason = "learned_sentence_end"
                break

            pieces = self._expand_domain(selected_id)
            if not pieces:
                stop_reason = "candidate_has_no_surface_form"
                break

            for piece in pieces:
                output = self._append_piece(output, piece)
                generated_words += 1
            generated_units += 1
            current_id = selected_id
            history.append(selected_id)
            recent_ids.append(selected_id)

        return {
            "text": output,
            "continuation": output[len(prompt):],
            "generated_units": generated_units,
            "generated_words": generated_words,
            "stop_reason": stop_reason,
            "language": self.language,
            "graph_schema": self.graph_schema,
            "database": str(self.database_path),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a text continuation from the HEL DG sparse semantic graph."
    )
    parser.add_argument("--database", required=True, help="Path to domain_graph.sqlite3")
    parser.add_argument("--language", choices=("ru", "en", "zh"), default="ru")
    parser.add_argument("--prompt", required=True, help="Known seed text to continue")
    parser.add_argument("--max-tokens", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-strength", type=float, default=0.25)
    parser.add_argument("--minimum-tokens", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        with HELGraphTextGenerator(args.database, args.language) as generator:
            result = generator.generate(
                args.prompt,
                max_tokens=args.max_tokens,
                top_k=args.top_k,
                temperature=args.temperature,
                seed=args.seed,
                context_strength=args.context_strength,
                minimum_tokens=args.minimum_tokens,
            )
        print(result["text"])
        print(
            "[HEL graph generator] "
            f"units={result['generated_units']} "
            f"words={result['generated_words']} "
            f"stop={result['stop_reason']} "
            f"language={result['language']} "
            "database_read_only=true",
            file=sys.stderr,
        )
        if result["generated_units"] == 0:
            return 2
        return 0
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        print(f"HEL generator error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
