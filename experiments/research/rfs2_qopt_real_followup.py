#!/usr/bin/env python3
"""Isolated real-checkpoint follow-up for RFS2 QOPT; no production files changed."""
from __future__ import annotations
import argparse, hashlib, json, math, os, platform, random, resource, sys, tempfile, time, zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.research import rfs2_qopt as qopt


def improved_feasible_sa(items, budget_units: int, iterations: int, seed: int) -> dict[str, Any]:
    """Feasible SA with O(1) move deltas, greedy multi-starts and swap neighborhoods."""
    eligible = [x for x in items if x.benefit_bytes > 0 and x.cost_units > 0]
    n, budget = len(eligible), max(0, int(budget_units))
    if not n or budget <= 0:
        return {"selected_keys": [], "estimated_savings_bytes": 0,
                "estimated_encode_cost_units": 0, "iterations": 0,
                "accepted_moves": 0, "feasible": True, "exact": False,
                "eligible_variables": n}
    rng = random.Random(seed)
    costs = [int(x.cost_units) for x in eligible]
    values = [int(x.benefit_bytes) for x in eligible]
    best_set: set[int] = set()
    best_value = best_cost = accepted_total = 0
    restarts, per_restart = 4, max(1, iterations // 4)

    def greedy_order(mode: int) -> list[int]:
        ids = list(range(n))
        if mode == 0:
            ids.sort(key=lambda i: (values[i] / costs[i], values[i], -costs[i]), reverse=True)
        elif mode == 1:
            ids.sort(key=lambda i: (values[i], -costs[i]), reverse=True)
        elif mode == 2:
            ids.sort(key=lambda i: (costs[i], -values[i]))
        else:
            rng.shuffle(ids)
        return ids

    for restart in range(restarts):
        chosen: set[int] = set()
        used = 0
        for i in greedy_order(restart):
            if used + costs[i] <= budget and (restart != 3 or rng.random() < 0.58):
                chosen.add(i)
                used += costs[i]
        selected = list(chosen)
        unselected = [i for i in range(n) if i not in chosen]
        pos_s = {v: j for j, v in enumerate(selected)}
        pos_u = {v: j for j, v in enumerate(unselected)}

        def remove_at(arr: list[int], pos: dict[int, int], idx: int) -> None:
            j = pos.pop(idx)
            last = arr.pop()
            if j < len(arr):
                arr[j] = last
                pos[last] = j

        def apply_move(removes: list[int], adds: list[int]) -> None:
            for i in removes:
                remove_at(selected, pos_s, i)
                pos_u[i] = len(unselected)
                unselected.append(i)
            for i in adds:
                remove_at(unselected, pos_u, i)
                pos_s[i] = len(selected)
                selected.append(i)

        current_value = sum(values[i] for i in selected)
        for step in range(per_restart):
            frac = step / max(1, per_restart - 1)
            temp = 0.12 * ((0.0002 / 0.12) ** frac)
            move = rng.random()
            removes: list[int] = []
            adds: list[int] = []
            if move < 0.42 or not selected:
                i = rng.randrange(n)
                (removes if i in pos_s else adds).append(i)
            elif move < 0.82 and selected and unselected:
                removes, adds = [rng.choice(selected)], [rng.choice(unselected)]
            elif move < 0.94 and len(selected) >= 2 and unselected:
                a = rng.choice(selected)
                b = rng.choice(selected)
                while b == a:
                    b = rng.choice(selected)
                removes, adds = [a, b], [rng.choice(unselected)]
            elif selected and len(unselected) >= 2:
                a = rng.choice(unselected)
                b = rng.choice(unselected)
                while b == a:
                    b = rng.choice(unselected)
                removes, adds = [rng.choice(selected)], [a, b]
            else:
                i = rng.randrange(n)
                (removes if i in pos_s else adds).append(i)

            delta_cost = sum(costs[i] for i in adds) - sum(costs[i] for i in removes)
            new_cost = used + delta_cost
            if new_cost > budget:
                continue
            delta_value = sum(values[i] for i in adds) - sum(values[i] for i in removes)
            delta_energy = -delta_value / qopt.MIB
            accept = delta_energy >= 0 or rng.random() < math.exp(
                -min(700.0, -delta_energy / max(temp, 1e-12))
            )
            if accept:
                apply_move(removes, adds)
                used = new_cost
                current_value += delta_value
                accepted_total += 1
            if current_value > best_value or (current_value == best_value and used < best_cost):
                best_value, best_cost, best_set = current_value, used, set(selected)

    improved = True
    while improved:
        improved = False
        selected_ids = list(best_set)
        unselected_ids = [i for i in range(n) if i not in best_set]
        best_delta, best_swap = 0, None
        for out_i in selected_ids:
            for in_i in unselected_ids:
                new_cost = best_cost - costs[out_i] + costs[in_i]
                delta = values[in_i] - values[out_i]
                if new_cost <= budget and delta > best_delta:
                    best_delta, best_swap = delta, (out_i, in_i, new_cost)
        if best_swap is not None:
            out_i, in_i, best_cost = best_swap
            best_set.remove(out_i)
            best_set.add(in_i)
            best_value += best_delta
            improved = True
    return {
        "selected_keys": [eligible[i].key for i in sorted(best_set)],
        "estimated_savings_bytes": int(best_value),
        "estimated_encode_cost_units": int(best_cost),
        "iterations": per_restart * restarts,
        "accepted_moves": accepted_total, "feasible": best_cost <= budget,
        "exact": False, "eligible_variables": n, "restarts": restarts,
        "neighborhoods": ["toggle", "1-for-1", "2-for-1", "1-for-2"],
        "post_search": "best-improvement 1-for-1",
    }


def prepare_cached_candidates(model, source_hashes, quantum_seconds: float, cache_file):
    """Compress each unique raw chunk once and retain DEFLATE payloads in a disk spool."""
    codec = qopt.get_codec("deflate")
    groups: dict[str, qopt.Candidate] = {}
    payloads: dict[str, tuple[int, int]] = {}
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    occurrences, tensor_chunks = 0, {}
    for tensor in model["tensors"]:
        digest, count = hashlib.sha256(), 0
        for piece in qopt.iter_tensor_chunks(model, tensor, qopt.CHUNK_BYTES):
            digest.update(piece)
            count += 1
            occurrences += 1
            key = hashlib.sha256(piece).hexdigest()
            item = groups.get(key)
            if item is None:
                start_cpu = time.thread_time()
                encoded = codec.encode(piece, 6)
                encode_cpu = time.thread_time() - start_cpu
                offset = cache_file.tell()
                cache_file.write(encoded)
                payloads[key] = (offset, len(encoded))
                item = qopt.Candidate(key, len(piece), len(encoded))
                item.occurrences = 1
                item.deflate_encode_cpu = encode_cpu
                item.benefit_bytes = len(piece) - len(encoded) - (len("deflate") - len("raw"))
                item.cost_units = max(1, math.ceil(encode_cpu / quantum_seconds)) if item.benefit_bytes > 0 else 0
                groups[key] = item
            else:
                if item.raw_size != len(piece):
                    raise RuntimeError("SHA-256 collision/inconsistent chunk size")
                item.occurrences += 1
        tensor_chunks[tensor["name"]] = count
        if digest.hexdigest() != source_hashes[tensor["name"]]:
            raise RuntimeError("Candidate scan differs from source tensor SHA-256")
    cache_file.flush()
    wall, cpu = time.perf_counter() - wall_start, time.process_time() - cpu_start
    items = list(groups.values())
    total_deflate_cpu = sum(x.deflate_encode_cpu for x in items)
    return items, payloads, {
        "candidate_unique_contents": len(items),
        "candidate_chunk_occurrences": occurrences,
        "candidate_prep_seconds": wall,
        "candidate_prep_cpu_seconds": cpu,
        "candidate_deflate_encode_cpu_seconds": sum(x.deflate_encode_cpu for x in items),
        "candidate_payload_cache_bytes": cache_file.tell(),
        "tensor_chunk_counts": tensor_chunks,
        "budget_basis_unique_chunks": True,
    }, total_deflate_cpu


class CachedPlannedWriter(qopt.RFS2Writer):
    """Research-only Writer adapter that reuses already prepared DEFLATE bytes."""
    def __init__(self, *args, codec_plan, payloads, cache_fd, **kwargs):
        self._plan, self._payloads = codec_plan, payloads
        self._cache_fd = os.dup(cache_fd)
        super().__init__(*args, **kwargs)

    def _prepare_piece(self, piece: bytes, codec: str, codec_impl: Any | None):
        del codec, codec_impl
        key = hashlib.sha256(piece).hexdigest()
        selected = self._plan.get(key, "raw")
        if selected == "deflate":
            offset, length = self._payloads[key]
            encoded = os.pread(self._cache_fd, length, offset)
            if len(encoded) != length:
                raise RuntimeError("Truncated prepared DEFLATE payload")
        else:
            encoded = piece
        return encoded, selected, key, zlib.crc32(piece) & 0xFFFFFFFF, len(piece)

    def close(self):
        try:
            super().close()
        finally:
            fd = getattr(self, "_cache_fd", None)
            if fd is not None:
                os.close(fd)
                self._cache_fd = None


def write_cached_variant(model, source_hashes, items, payloads, cache_file,
                         output_dir: Path, label: str, selected_keys: set[str],
                         prep_seconds: float, optimizer_seconds: float,
                         optimizer_result: dict[str, Any]) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / f"{label}.rfs2"
    codec_plan = {item.key: ("deflate" if item.key in selected_keys else "raw") for item in items}
    logical_bytes = sum(t["raw_bytes"] for t in model["tensors"])
    metadata = {"benchmark": "RFS2_QOPT_FOLLOWUP", "source_model": model["label"],
                "source_sha256": model["sha256"], "strategy": label}
    start = time.perf_counter()
    with CachedPlannedWriter(
        archive_path, codec_plan=codec_plan, payloads=payloads, cache_fd=cache_file.fileno(),
        max_chunk_bytes=qopt.CHUNK_BYTES, deflate_level=6, paged_index=True,
        model_metadata=metadata,
    ) as writer:
        for tensor in model["tensors"]:
            writer.add_tensor_stream(
                tensor["name"], qopt.iter_tensor_chunks(model, tensor, qopt.SOURCE_BLOCK_BYTES),
                dtype=tensor["dtype"], shape=tensor["shape"], codec="auto",
            )
        writer.finalize()
        writer_workers = writer.parallel_workers
    write_seconds = time.perf_counter() - start
    archive_bytes, archive_sha = archive_path.stat().st_size, qopt.hash_file(archive_path)
    tensor_results = []
    read_start = time.perf_counter()
    with qopt.RFS2Reader(archive_path) as reader:
        reader.verify_integrity()
        if set(reader.tensors) != set(source_hashes):
            raise RuntimeError("RFS2 tensor inventory differs from source checkpoint")
        for tensor in model["tensors"]:
            digest, count = hashlib.sha256(), 0
            for block in reader.iter_tensor_chunks(tensor["name"]):
                digest.update(block)
                count += len(block)
            restored = digest.hexdigest()
            exact = (count == tensor["raw_bytes"] and restored == source_hashes[tensor["name"]]
                     and restored == reader.tensors[tensor["name"]].get("raw_sha256"))
            if not exact:
                raise RuntimeError("Tensor reconstruction mismatch: " + tensor["name"])
            tensor_results.append({"name": tensor["name"], "nbytes": tensor["raw_bytes"],
                                   "source_sha256": source_hashes[tensor["name"]],
                                   "restored_sha256": restored, "exact": True})
    read_seconds = time.perf_counter() - read_start
    if qopt.hash_file(archive_path) != archive_sha:
        raise RuntimeError("Archive changed during validation")
    selected = [x for x in items if x.key in selected_keys]
    result = {
        "strategy": label, "archive_bytes": archive_bytes, "archive_sha256": archive_sha,
        "write_seconds": write_seconds, "read_seconds": read_seconds,
        "write_mib_s": logical_bytes / qopt.MIB / write_seconds,
        "read_mib_s": logical_bytes / qopt.MIB / read_seconds,
        "candidate_preparation_seconds": prep_seconds, "optimizer_seconds": optimizer_seconds,
        "full_cycle_seconds": prep_seconds + optimizer_seconds + write_seconds + read_seconds,
        "selected_unique_chunk_contents": len(selected_keys),
        "estimated_savings_bytes": sum(x.benefit_bytes for x in selected),
        "estimated_cpu_budget_units_used": sum(x.cost_units for x in selected),
        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        "writer_parallel_workers": writer_workers, "tensor_count": len(tensor_results),
        "tensor_hashes": tensor_results, "all_tensors_exact": len(tensor_results) == len(model["tensors"]),
        "archive_integrity_verified": True, "optimizer": optimizer_result,
    }
    archive_path.unlink(missing_ok=True)
    return result


def run_original(model_entry, output_dir, strategy, args):
    label, path, sha = model_entry
    ns = argparse.Namespace(
        model_path=str(path), model_label=label, expected_sha256=sha,
        quantum_ms=args.quantum_ms, budget_factor=args.budget_factor,
        strategy=strategy, sa_iterations=args.sa_iterations,
        output_dir=str(output_dir / "original-archives"),
        worker_json=str(output_dir / "workers" / f"{label}.{strategy}.json"),
    )
    return qopt.run_worker(ns)


def make_report(args, model_entries, results):
    keys = sorted({key for m in results for key in m["strategies"]})
    aggregate = {}
    for key in keys:
        rows = [m["strategies"][key] for m in results if key in m["strategies"]]
        logical = sum(m["logical_tensor_bytes"] for m in results if key in m["strategies"])
        archive = sum(r["archive_bytes"] for r in rows)
        wt, rt = sum(r["write_seconds"] for r in rows), sum(r["read_seconds"] for r in rows)
        aggregate[key] = {
            "archive_bytes": archive,
            "weighted_write_mib_s": logical / qopt.MIB / wt if wt else 0,
            "weighted_read_mib_s": logical / qopt.MIB / rt if rt else 0,
            "full_cycle_seconds_sum": sum(r["full_cycle_seconds"] for r in rows),
            "all_tensors_exact": all(r["all_tensors_exact"] for r in rows),
        }
    cpu_text = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_text = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return {
        "schema": "RFS2-QOPT-REAL-FOLLOWUP-1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {"cpu": cpu_text or platform.processor(),
                        "python": platform.python_version(), "platform": platform.platform()},
        "methodology": {
            "budget_factor": args.budget_factor, "quantum_ms": args.quantum_ms,
            "sa_iterations": args.sa_iterations, "chunk_bytes": qopt.CHUNK_BYTES,
            "archive_format": "RFS2 v2.1 paged index",
            "cached_variant": "one DEFLATE encode per unique raw chunk; prepared payload reused by Writer",
            "note": "Original workers are committed baseline. Cached variants use a unique-content CPU budget; compare cycle time and archive size with this budget distinction in mind."
        },
        "models": results, "aggregate": aggregate,
        "original_checkpoint_digests": [
            {"label": label, "expected_sha256": sha} for label, _, sha in model_entries
        ],
    }


def render_markdown(report):
    lines = [
        "# RFS2 QOPT — real checkpoint follow-up", "",
        f"- UTC: {report['timestamp_utc']}",
        f"- CPU: {report['environment']['cpu']}",
        f"- Python: {report['environment']['python']}",
        f"- Budget: {report['methodology']['budget_factor']:.0%}; quantum: {report['methodology']['quantum_ms']} ms.",
        "- Official pinned Safetensors files; every archive and restored tensor is SHA-256 checked.", "",
        "## Per-checkpoint results", "",
        "| Model | Strategy | Archive MiB | Write s | Read s | Candidate prep s | Search s | Full cycle s | Exact tensors |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in report["models"]:
        for name, row in m["strategies"].items():
            prep = row.get("candidate_preparation_seconds", row.get("optimizer_seconds_including_candidate_preparation", 0))
            solve = row.get("optimizer_seconds", row.get("optimizer_seconds_including_candidate_preparation", 0))
            lines.append(
                f"| {m['label']} | {name} | {row['archive_bytes']/qopt.MIB:.2f} | "
                f"{row['write_seconds']:.2f} | {row['read_seconds']:.2f} | {prep:.2f} | "
                f"{solve:.2f} | {row['full_cycle_seconds']:.2f} | "
                f"{'PASS' if row['all_tensors_exact'] else 'FAIL'} ({row['tensor_count']}) |"
            )
        lines.append("")
    lines += [
        "## Aggregate", "",
        "| Strategy | Archives MiB | Weighted write MiB/s | Weighted read MiB/s | Sum full-cycle s | Exact |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in report["aggregate"].items():
        lines.append(
            f"| {name} | {row['archive_bytes']/qopt.MIB:.2f} | "
            f"{row['weighted_write_mib_s']:.1f} | {row['weighted_read_mib_s']:.1f} | "
            f"{row['full_cycle_seconds_sum']:.2f} | "
            f"{'PASS' if row['all_tensors_exact'] else 'FAIL'} |"
        )
    lines += [
        "", "## Interpretation notes", "",
        "- standard, heuristic and quantum_inspired call the committed baseline worker unchanged.",
        "- cached_dp, cached_old_sa and cached_feasible_sa share one candidate scan per checkpoint. The scan computes DEFLATE once per unique chunk and stores encoded payloads in a temporary disk spool; selected bytes are reused during archive writing.",
        "- Candidate preparation time is counted in each cached strategy full-cycle figure.",
        "- Cached CPU budget is based on measured DEFLATE CPU for unique contents, rather than re-compressing duplicate occurrences. This reflects the deduplicated write path; budget definition therefore differs from the original baseline.",
        "- DP remains the exact oracle. SA gaps are calculated against DP using the same candidate set and CPU budget.",
        "- No production file is changed and no inference/model quality is measured.",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", nargs=3, metavar=("LABEL", "PATH", "SHA256"), required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--budget-factor", type=float, default=0.65)
    p.add_argument("--quantum-ms", type=float, default=2.0)
    p.add_argument("--sa-iterations", type=int, default=40000)
    args = p.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "workers").mkdir(exist_ok=True)
    all_results = []

    for label, source_path, expected_sha in args.model:
        entry = (label, Path(source_path), expected_sha)
        print(f"START {label}: validating real source checkpoint", flush=True)
        original = {}
        for strategy in ("standard", "heuristic", "quantum_inspired"):
            print(f"RUN committed baseline {label}/{strategy}", flush=True)
            original[strategy] = run_original(entry, output_dir, strategy, args)
            original[strategy]["full_cycle_seconds"] = (
                original[strategy]["optimizer_seconds_including_candidate_preparation"]
                + original[strategy]["write_seconds"] + original[strategy]["read_seconds"]
            )
        model = qopt.parse_safetensors(Path(source_path), label, expected_sha)
        hashes = qopt.source_tensor_hashes(model)
        logical = sum(t["raw_bytes"] for t in model["tensors"])
        quantum_seconds = args.quantum_ms / 1000.0
        with tempfile.TemporaryFile(mode="w+b") as cache:
            candidates, payloads, prep, total_deflate_cpu = prepare_cached_candidates(
                model, hashes, quantum_seconds, cache
            )
            budget_seconds = total_deflate_cpu * args.budget_factor
            budget_units = int(math.floor(budget_seconds / quantum_seconds))
            t = time.perf_counter()
            dp = qopt.exact_knapsack(candidates, budget_units)
            dp_seconds = time.perf_counter() - t
            seed = int(hashlib.sha256((label + ":" + model["sha256"]).encode()).hexdigest()[:16], 16)
            t = time.perf_counter()
            old_sa = qopt.simulated_annealing_qubo(candidates, budget_units, args.sa_iterations, seed)
            old_seconds = time.perf_counter() - t
            t = time.perf_counter()
            new_sa = improved_feasible_sa(candidates, budget_units, args.sa_iterations, seed)
            new_seconds = time.perf_counter() - t
            optimum = int(dp["estimated_savings_bytes"])
            for result in (old_sa, new_sa):
                gap = max(0, optimum - int(result["estimated_savings_bytes"]))
                result["gap_to_exact_dp_bytes"] = gap
                result["gap_to_exact_dp_percent"] = 100.0 * gap / max(1, optimum)
                result["budget_units"] = budget_units
                result["budget_seconds_measured"] = budget_seconds
            dp.update({"budget_units": budget_units, "budget_seconds_measured": budget_seconds})
            print(
                f"CANDIDATES {label}: unique={len(candidates)} budget={budget_units} "
                f"prep={prep['candidate_prep_seconds']:.2f}s DP={dp_seconds:.3f}s "
                f"oldSA={old_seconds:.3f}s newSA={new_seconds:.3f}s", flush=True
            )
            selected_plans = {
                "cached_dp": (set(dp["selected_keys"]), dp_seconds, dp),
                "cached_old_sa": (set(old_sa["selected_keys"]), old_seconds, old_sa),
                "cached_feasible_sa": (set(new_sa["selected_keys"]), new_seconds, new_sa),
            }
            strategies = dict(original)
            for name, (selected, solve_seconds, result) in selected_plans.items():
                row = write_cached_variant(
                    model, hashes, candidates, payloads, cache, output_dir / "cached-archives",
                    name, selected, prep["candidate_prep_seconds"], solve_seconds, result
                )
                row["candidate_preparation"] = prep
                row["candidate_count"] = len(candidates)
                row["logical_tensor_bytes"] = logical
                strategies[name] = row
                print(
                    f"RESULT {label}/{name}: {row['archive_bytes']/qopt.MIB:.2f} MiB "
                    f"write={row['write_seconds']:.2f}s read={row['read_seconds']:.2f}s "
                    f"cycle={row['full_cycle_seconds']:.2f}s exact={row['all_tensors_exact']}",
                    flush=True
                )
        for row in strategies.values():
            row["logical_tensor_bytes"] = logical
        all_results.append({
            "label": label, "source_sha256": model["sha256"],
            "logical_tensor_bytes": logical, "tensor_count": len(model["tensors"]),
            "candidate_preparation": prep, "budget_units": budget_units,
            "dp_optimum_savings_bytes": optimum, "strategies": strategies,
        })

    report = make_report(args, args.model, all_results)
    (output_dir / "rfs2_qopt_followup.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md = render_markdown(report)
    (output_dir / "rfs2_qopt_followup.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
