from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from core.mistral.int4_runtime import (
    RFS2Int4LayerLoader,
    RFS2Int4Linear,
    _dequantize_packed,
)
from core.mistral.hel_int4_cuda_backend import _load_cached_extension


DEFAULT_ARCHIVE = ROOT / "models" / "rfs2" / "ministral-3b-int4.rfs2"
REPORT_DIR = ROOT / "reports"
GROUP_SIZE_EXPECTED = 128
PROFILE_SCHEMA_VERSION = 1


def sync_cuda() -> None:
    torch.cuda.synchronize(torch.device("cuda:0"))


def timed_ms(fn, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        result = fn()
        del result
    sync_cuda()

    samples = []
    for _ in range(repeats):
        sync_cuda()
        start = time.perf_counter()
        result = fn()
        sync_cuda()
        samples.append((time.perf_counter() - start) * 1000.0)
        del result
    return statistics.median(samples)


def projection_entries(loader):
    entries = []
    for name, entry in loader.entries.items():
        if (
            entry.get("kind") == "groupwise_symmetric_int4"
            and name.startswith("model.layers.")
            and len(entry.get("original_shape", [])) == 2
        ):
            entries.append((name, entry))
    return sorted(entries, key=lambda item: item[0])


def compare_outputs(candidate, reference, name: str, tokens: int):
    diff = candidate.float() - reference.float()
    max_abs = float(diff.abs().max().item())
    rmse = float(torch.sqrt(torch.mean(diff.square())).item())
    ref_rms = float(torch.sqrt(torch.mean(reference.float().square())).item())
    relative_rmse = rmse / max(ref_rms, 1e-8)
    cosine = float(
        F.cosine_similarity(
            candidate.float().reshape(1, -1),
            reference.float().reshape(1, -1),
            dim=1,
        ).item()
    )
    if not torch.isfinite(candidate).all():
        raise RuntimeError(f"{name}, M={tokens}: non-finite fused output")
    if cosine < 0.999 or relative_rmse > 0.02:
        raise RuntimeError(
            f"{name}, M={tokens}: parity failed: "
            f"cosine={cosine:.8f}, relative_rmse={relative_rmse:.6g}"
        )
    return max_abs, rmse, relative_rmse, cosine


def peak_delta_mb(fn, device) -> float:
    sync_cuda()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    result = fn()
    sync_cuda()
    peak = torch.cuda.max_memory_allocated(device)
    del result
    gc.collect()
    sync_cuda()
    return max(0, peak - before) / (1024 ** 2)


def benchmark_one(loader, extension, name, device, token_counts, warmup, repeats):
    packed = loader.load_tensor(name)
    layer = RFS2Int4Linear(packed).to(device=device)
    out_features, in_features = packed.shape
    group_size = int(packed.group_size)
    rows = []

    if group_size != GROUP_SIZE_EXPECTED:
        raise RuntimeError(
            f"{name}: expected group_size=128, got {group_size}"
        )
    if in_features % 2048 != 0:
        raise RuntimeError(
            f"{name}: in_features={in_features} is not divisible by 2048"
        )

    for token_count in token_counts:
        x = None
        try:
            # Match the model's [batch, sequence, hidden] Linear input.
            # The fused candidate flattens this to [M, K], as the runtime does.
            x = torch.randn(
                1,
                token_count,
                in_features,
                device=device,
                dtype=torch.float16,
            ).contiguous()

            def baseline():
                weight = _dequantize_packed(
                    layer.qweight,
                    layer.scales,
                    (out_features, in_features),
                    group_size,
                    output_dtype=x.dtype,
                    output_device=device,
                )
                output = F.linear(x, weight, bias=None)
                del weight
                return output

            def fused():
                flattened = x.reshape(-1, in_features).contiguous()
                output = extension.linear(
                    flattened,
                    layer.qweight,
                    layer.scales,
                    out_features,
                    in_features,
                    group_size,
                )
                return output.reshape(*x.shape[:-1], out_features)

            with torch.inference_mode():
                reference = baseline()
                actual = fused()
                sync_cuda()
                parity = compare_outputs(actual, reference, name, token_count)

                # Measure temporary allocation peaks separately from timings.
                baseline_peak_mb = peak_delta_mb(baseline, device)
                fused_peak_mb = peak_delta_mb(fused, device)

                # Alternate order between context buckets to reduce systematic
                # thermal/clock bias while keeping paired A/B timings.
                if token_count % 2:
                    baseline_ms = timed_ms(baseline, warmup, repeats)
                    fused_ms = timed_ms(fused, warmup, repeats)
                else:
                    fused_ms = timed_ms(fused, warmup, repeats)
                    baseline_ms = timed_ms(baseline, warmup, repeats)

            row = {
                "tensor": name,
                "in_features": int(in_features),
                "out_features": int(out_features),
                "group_size": group_size,
                "tokens": int(token_count),
                "status": "ok",
                "baseline_ms": baseline_ms,
                "fused_ms": fused_ms,
                "baseline_over_fused": baseline_ms / max(fused_ms, 1e-9),
                "baseline_peak_delta_mb": baseline_peak_mb,
                "fused_peak_delta_mb": fused_peak_mb,
                "max_abs": parity[0],
                "rmse": parity[1],
                "relative_rmse": parity[2],
                "cosine": parity[3],
            }
            rows.append(row)
            print(
                f"[PASS] {name} | M={token_count:5d} | "
                f"baseline={baseline_ms:9.3f} ms | fused={fused_ms:9.3f} ms | "
                f"ratio={row['baseline_over_fused']:6.3f} | "
                f"cos={parity[3]:.8f}"
            )

            del reference, actual
            sync_cuda()
            del x
            torch.cuda.empty_cache()

        except torch.cuda.OutOfMemoryError as exc:
            print(
                f"[OOM] {name} | M={token_count}: {exc}. "
                "Skipping this and larger contexts for this matrix."
            )
            rows.append({
                "tensor": name,
                "in_features": int(in_features),
                "out_features": int(out_features),
                "group_size": group_size,
                "tokens": int(token_count),
                "status": "oom",
                "baseline_ms": "",
                "fused_ms": "",
                "baseline_over_fused": "",
                "baseline_peak_delta_mb": "",
                "fused_peak_delta_mb": "",
                "max_abs": "",
                "rmse": "",
                "relative_rmse": "",
                "cosine": "",
            })
            del x
            gc.collect()
            torch.cuda.empty_cache()
            break
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            print(
                f"[OOM] {name} | M={token_count}: {exc}. "
                "Skipping this and larger contexts for this matrix."
            )
            rows.append({
                "tensor": name,
                "in_features": int(in_features),
                "out_features": int(out_features),
                "group_size": group_size,
                "tokens": int(token_count),
                "status": "oom",
                "baseline_ms": "",
                "fused_ms": "",
                "baseline_over_fused": "",
                "baseline_peak_delta_mb": "",
                "fused_peak_delta_mb": "",
                "max_abs": "",
                "rmse": "",
                "relative_rmse": "",
                "cosine": "",
            })
            del x
            gc.collect()
            torch.cuda.empty_cache()
            break

    del layer, packed
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def build_profile(
    rows, expected_by_shape, device, margin: float, runtime_validated_max_tokens: int
):
    grouped = defaultdict(list)
    for row in rows:
        if row["status"] != "ok":
            continue
        key = (
            int(row["in_features"]),
            int(row["out_features"]),
            int(row["group_size"]),
            int(row["tokens"]),
        )
        grouped[key].append(row)

    shape_samples = defaultdict(list)
    for (in_features, out_features, group_size, tokens), values in grouped.items():
        expected = expected_by_shape[(in_features, out_features, group_size)]
        if len(values) != expected:
            # Do not train the runtime policy on a partial collection of layers.
            continue
        baseline_ms = sum(float(item["baseline_ms"]) for item in values)
        fused_ms = sum(float(item["fused_ms"]) for item in values)
        if baseline_ms < fused_ms * (1.0 - margin):
            winner = "baseline"
        else:
            winner = "fused"
        shape_samples[(in_features, out_features, group_size)].append({
            "tokens": tokens,
            "baseline_ms": baseline_ms,
            "fused_ms": fused_ms,
            "winner": winner,
            "matrix_count": len(values),
            "baseline_peak_delta_mb": max(
                float(item["baseline_peak_delta_mb"]) for item in values
            ),
            "fused_peak_delta_mb": max(
                float(item["fused_peak_delta_mb"]) for item in values
            ),
        })

    entries = []
    for (in_features, out_features, group_size), samples in sorted(shape_samples.items()):
        samples.sort(key=lambda item: item["tokens"])
        entries.append({
            "in_features": in_features,
            "out_features": out_features,
            "group_size": group_size,
            "samples": samples,
        })

    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "device_name": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "dtype": "float16",
        "baseline_margin": margin,
        "runtime_validated_max_tokens": runtime_validated_max_tokens,
        "memory_reserve_mb": 256.0,
        "baseline_peak_safety_factor": 1.25,
        "selection_policy": (
            "linear interpolation between measured M points; choose baseline "
            "only when its aggregate time is faster by at least baseline_margin; "
            "use fused outside the calibrated M range or above the "
            "full-model-validated runtime M cap"
        ),
        "entries": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate per-shape RFS2 INT4 prefill dispatch: dequantize+F.linear "
            "versus fused Vec8 INT4, on real archive matrices."
        )
    )
    parser.add_argument("archive", nargs="?", default=str(DEFAULT_ARCHIVE))
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[128, 256, 512, 1024, 2048, 4096, 8192],
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--baseline-margin", type=float, default=0.03)
    parser.add_argument(
        "--runtime-validated-max-tokens",
        type=int,
        default=1024,
        help=(
            "Upper M limit for runtime GEMM decisions. Keep at 1024 until "
            "larger contexts have passed full-model A/B validation."
        ),
    )
    parser.add_argument("--csv-out", default="")
    parser.add_argument("--profile-out", default="")
    args = parser.parse_args()

    token_counts = sorted(set(args.tokens))
    if not token_counts or any(value < 2 for value in token_counts):
        raise ValueError("All --tokens values must be >= 2.")
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("--warmup must be >=0 and --repeats must be >=1.")
    if not 0.0 <= args.baseline_margin < 0.5:
        raise ValueError("--baseline-margin must be in [0, 0.5).")
    if (
        args.runtime_validated_max_tokens < 16
        or args.runtime_validated_max_tokens > max(token_counts)
    ):
        raise ValueError(
            "--runtime-validated-max-tokens must be >=16 and no larger "
            "than the largest calibrated --tokens value."
        )

    archive = Path(args.archive).resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (7, 5):
        raise RuntimeError("This calibration currently targets GTX 1650 / SM75.")

    extension = _load_cached_extension()
    if extension is None or not callable(getattr(extension, "linear", None)):
        raise RuntimeError(
            "Cached fused extension unavailable. Rebuild it before calibration."
        )

    print("=" * 100)
    print("HEL — ADAPTIVE INT4 DISPATCH CALIBRATION")
    print("=" * 100)
    print("GPU:", torch.cuda.get_device_name(device))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("M values:", token_counts)
    print("Warmup/repeats:", args.warmup, "/", args.repeats)
    print("Reference: actual RFS2 dequantization + PyTorch F.linear")
    print("Candidate: integrated fused Vec8 INT4 operator")
    print("Baseline wins only with >= {:.1f}% margin.".format(args.baseline_margin * 100))
    print("Runtime GEMM decision cap:", args.runtime_validated_max_tokens, "tokens")

    loader = RFS2Int4LayerLoader(archive)
    rows = []
    try:
        entries = projection_entries(loader)
        if not entries:
            raise RuntimeError("No real 2-D INT4 projection matrices found.")
        if not args.limit and len(entries) != 98:
            raise RuntimeError(
                f"Expected all 98 quantized matrices, found {len(entries)}."
            )
        if args.limit:
            entries = entries[:args.limit]
            print("Diagnostic limit:", len(entries))
        else:
            print("Real INT4 matrices:", len(entries))

        expected_by_shape = defaultdict(int)
        for _name, entry in entries:
            out_features, in_features = map(int, entry["original_shape"])
            group_size = int(entry.get("group_size", GROUP_SIZE_EXPECTED))
            expected_by_shape[(in_features, out_features, group_size)] += 1

        for index, (name, _entry) in enumerate(entries, start=1):
            print(f"\n[{index}/{len(entries)}] {name}")
            rows.extend(
                benchmark_one(
                    loader,
                    extension,
                    name,
                    device,
                    token_counts,
                    args.warmup,
                    args.repeats,
                )
            )
    finally:
        loader.close()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = (
        Path(args.csv_out).resolve()
        if args.csv_out
        else REPORT_DIR / f"hel_int4_dispatch_calibration_{stamp}.csv"
    )
    profile_path = (
        Path(args.profile_out).resolve()
        if args.profile_out
        else REPORT_DIR / "hel_int4_dispatch_profile_sm75.json"
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "tensor", "in_features", "out_features", "group_size", "tokens", "status",
        "baseline_ms", "fused_ms", "baseline_over_fused",
        "baseline_peak_delta_mb", "fused_peak_delta_mb",
        "max_abs", "rmse", "relative_rmse", "cosine",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    profile = build_profile(
        rows,
        expected_by_shape,
        device,
        args.baseline_margin,
        args.runtime_validated_max_tokens,
    )
    if args.limit:
        print("\nDiagnostic subset only: dispatch profile will NOT be written.")
    elif not profile["entries"]:
        print("\nNo complete calibration buckets: dispatch profile will NOT be written.")
    else:
        profile_path.write_text(
            json.dumps(profile, indent=2),
            encoding="utf-8",
        )
        print("\nDispatch profile:", profile_path)

    print("\n" + "=" * 100)
    print("AGGREGATE DISPATCH RECOMMENDATIONS")
    print("=" * 100)
    for entry in profile["entries"]:
        print(
            f"K={entry['in_features']:5d} N={entry['out_features']:5d} "
            f"group={entry['group_size']:3d}"
        )
        for sample in entry["samples"]:
            ratio = sample["baseline_ms"] / max(sample["fused_ms"], 1e-9)
            print(
                f"  M={sample['tokens']:5d} | {sample['winner']:8s} | "
                f"baseline/fused={ratio:6.3f} | "
                f"aggregate matrices={sample['matrix_count']}"
            )
    print("\nCSV:", csv_path)
    print("Profile buckets:", sum(len(e["samples"]) for e in profile["entries"]))
    print("Only fully measured shape/context buckets are eligible for auto dispatch.")
    print("The runtime uses fused outside the calibrated M range.")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
