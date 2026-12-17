from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime
from statistics import median
from pathlib import Path

os.environ["RFS2_USE_FUSED_INT4"] = "1"

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "RFS2_Prototype"
for path in (ROOT, VENDOR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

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


def timed_ms(fn, warmup: int, repeats: int, device: torch.device) -> float:
    for _ in range(warmup):
        result = fn()
        del result
    torch.cuda.synchronize(device)

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
        del result

    return median(samples)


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


def validate_and_benchmark_one(
    loader,
    name: str,
    entry: dict,
    device: torch.device,
    token_counts: tuple[int, ...],
    warmup: int,
    repeats: int,
):
    packed = loader.load_tensor(name)
    layer = RFS2Int4Linear(packed).to(device=device)
    out_features, in_features = packed.shape

    if int(packed.group_size) != GROUP_SIZE_EXPECTED:
        raise RuntimeError(
            f"{name}: expected group_size={GROUP_SIZE_EXPECTED}, "
            f"got {packed.group_size}"
        )

    rows = []
    torch.manual_seed(20261217)

    for token_count in token_counts:
        x = torch.randn(
            token_count,
            in_features,
            device=device,
            dtype=torch.float16,
        )

        def baseline():
            weight = _dequantize_packed(
                layer.qweight,
                layer.scales,
                (out_features, in_features),
                layer.group_size,
                output_dtype=x.dtype,
                output_device=device,
            )
            output = F.linear(x, weight, bias=None)
            del weight
            return output

        def fused():
            return layer(x)

        with torch.inference_mode():
            reference = baseline()
            actual = fused()
            torch.cuda.synchronize(device)

            diff = actual.float() - reference.float()
            max_abs = float(diff.abs().max().item())
            rmse = float(torch.sqrt(torch.mean(diff.square())).item())
            ref_rms = float(torch.sqrt(torch.mean(reference.float().square())).item())
            relative_rmse = rmse / max(ref_rms, 1e-8)
            cosine = float(
                F.cosine_similarity(
                    actual.float().reshape(1, -1),
                    reference.float().reshape(1, -1),
                    dim=1,
                ).item()
            )

            if not torch.isfinite(actual).all():
                raise RuntimeError(f"{name}, tokens={token_count}: NaN/Inf output")
            if cosine < 0.999 or relative_rmse > 0.02:
                raise RuntimeError(
                    f"{name}, tokens={token_count}: parity failed: "
                    f"cosine={cosine:.8f}, relative_rmse={relative_rmse:.6g}"
                )

            base_ms = timed_ms(baseline, warmup, repeats, device)
            fused_ms = timed_ms(fused, warmup, repeats, device)

        ratio = base_ms / max(fused_ms, 1e-9)
        rows.append({
            "tensor": name,
            "layer": name.split(".")[2],
            "projection": name.split(".")[-2],
            "tokens": token_count,
            "in_features": in_features,
            "out_features": out_features,
            "baseline_ms": base_ms,
            "fused_ms": fused_ms,
            "speedup": ratio,
            "max_abs": max_abs,
            "rmse": rmse,
            "relative_rmse": relative_rmse,
            "cosine": cosine,
        })

        print(
            f"[PASS] {name} | tokens={token_count:2d} | "
            f"baseline={base_ms:8.3f} ms | fused={fused_ms:7.3f} ms | "
            f"{ratio:5.2f}x | cosine={cosine:.8f}"
        )

        del x, reference, actual, diff
        torch.cuda.synchronize(device)

    del layer, packed
    torch.cuda.empty_cache()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark all real RFS2 INT4 projections, fused vs reference."
    )
    parser.add_argument("archive", nargs="?", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional projection limit for a shorter diagnostic run.",
    )
    args = parser.parse_args()

    archive = Path(args.archive).resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    if torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError("This build targets GTX 1650 / SM75 only.")
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("--warmup must be >=0 and --repeats must be >=1")

    device = torch.device("cuda:0")
    print("=" * 92)
    print("HEL — ALL REAL RFS2 INT4 PROJECTION BENCHMARK")
    print("=" * 92)
    print("Archive:", archive)
    print("GPU:", torch.cuda.get_device_name(device))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Mode: integrated fused operator vs original dequantize + F.linear")
    print("Token shapes: decode=1, prefill=15")
    print("Warmup/repeats:", args.warmup, "/", args.repeats)

    if _load_cached_extension() is None:
        raise RuntimeError(
            "Cached fused CUDA extension not found. Build the standalone "
            "operator first with test_hel_int4_cuda.py."
        )

    loader = RFS2Int4LayerLoader(archive)
    all_rows = []

    try:
        entries = projection_entries(loader)
        print("Quantized 2-D matrices in model.layers:", len(entries))
        if not entries:
            raise RuntimeError("No quantized model projection matrices found.")
        if args.limit:
            entries = entries[:args.limit]
            print("Diagnostic limit applied:", len(entries))

        for index, (name, entry) in enumerate(entries, start=1):
            print(f"\n[{index}/{len(entries)}] {name}")
            all_rows.extend(
                validate_and_benchmark_one(
                    loader,
                    name,
                    entry,
                    device,
                    token_counts=(1, 15),
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
            )
    finally:
        loader.close()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = REPORT_DIR / f"hel_int4_all_projection_benchmark_{stamp}.csv"

    fieldnames = list(all_rows[0].keys())
    with report.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 92)
    print("AGGREGATE PROJECTION-ONLY RESULTS")
    print("=" * 92)

    for token_count in (1, 15):
        selected = [row for row in all_rows if row["tokens"] == token_count]
        baseline_sum = sum(row["baseline_ms"] for row in selected)
        fused_sum = sum(row["fused_ms"] for row in selected)
        ratio = baseline_sum / max(fused_sum, 1e-9)
        print(
            f"tokens={token_count:2d}: {len(selected)} matrices | "
            f"baseline sum={baseline_sum:.3f} ms | "
            f"fused sum={fused_sum:.3f} ms | aggregate ratio={ratio:.2f}x"
        )

    mean_cosine = sum(row["cosine"] for row in all_rows) / len(all_rows)
    worst_rel = max(row["relative_rmse"] for row in all_rows)
    print(f"Cases passed: {len(all_rows)}")
    print(f"Mean cosine: {mean_cosine:.9f}")
    print(f"Worst relative RMSE: {worst_rel:.8g}")
    print("CSV report:", report)
    print("=" * 92)
    print("ALL REAL-WEIGHT PROJECTION CHECKS PASSED")
    print("Aggregate numbers are projection-only, not whole-model tok/s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
