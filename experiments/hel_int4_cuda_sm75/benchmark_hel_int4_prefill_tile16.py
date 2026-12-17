from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

os.environ["RFS2_USE_FUSED_INT4"] = "0"

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "RFS2_Prototype"
for path in (ROOT, VENDOR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch
import torch.nn.functional as F

from core.mistral.int4_runtime import RFS2Int4LayerLoader, RFS2Int4Linear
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


def compare_outputs(candidate: torch.Tensor, reference: torch.Tensor, name: str, tokens: int, variant: str):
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
        raise RuntimeError(f"{name}, tokens={tokens}, {variant}: NaN/Inf output")
    if cosine < 0.999 or relative_rmse > 0.02:
        raise RuntimeError(
            f"{name}, tokens={tokens}, {variant}: parity failed: "
            f"cosine={cosine:.8f}, relative_rmse={relative_rmse:.6g}"
        )
    return max_abs, rmse, relative_rmse, cosine


def benchmark_one(
    loader,
    extension,
    name: str,
    device: torch.device,
    token_counts: tuple[int, ...],
    warmup: int,
    repeats: int,
):
    packed = loader.load_tensor(name)
    layer = RFS2Int4Linear(packed).to(device=device)
    out_features, in_features = packed.shape
    group_size = int(packed.group_size)

    if group_size != GROUP_SIZE_EXPECTED:
        raise RuntimeError(
            f"{name}: expected group_size={GROUP_SIZE_EXPECTED}, got {group_size}"
        )
    if in_features % 2048 != 0:
        raise RuntimeError(f"{name}: in_features={in_features} is not divisible by 2048")

    rows = []
    for token_count in token_counts:
        torch.manual_seed(20261217 + token_count)
        x = torch.randn(
            token_count,
            in_features,
            device=device,
            dtype=torch.float16,
        ).contiguous()

        def legacy():
            return extension.linear_prefill_legacy(
                x, layer.qweight, layer.scales,
                out_features, in_features, group_size,
            )

        def tile4():
            return extension.linear_prefill_vec8(
                x, layer.qweight, layer.scales,
                out_features, in_features, group_size, 4,
            )

        def tile8():
            return extension.linear_prefill_vec8(
                x, layer.qweight, layer.scales,
                out_features, in_features, group_size, 8,
            )

        def tile16():
            return extension.linear_prefill_vec8(
                x, layer.qweight, layer.scales,
                out_features, in_features, group_size, 16,
            )

        with torch.inference_mode():
            reference = legacy()
            actual4 = tile4()
            actual8 = tile8()
            actual16 = tile16()
            torch.cuda.synchronize(device)

            m4 = compare_outputs(actual4, reference, name, token_count, "vec8_tile4")
            m8 = compare_outputs(actual8, reference, name, token_count, "vec8_tile8")
            m16 = compare_outputs(actual16, reference, name, token_count, "vec8_tile16")

            legacy_ms = timed_ms(legacy, warmup, repeats, device)
            tile4_ms = timed_ms(tile4, warmup, repeats, device)
            tile8_ms = timed_ms(tile8, warmup, repeats, device)
            tile16_ms = timed_ms(tile16, warmup, repeats, device)

        row = {
            "tensor": name,
            "layer": name.split(".")[2],
            "projection": name.split(".")[-2],
            "tokens": token_count,
            "in_features": in_features,
            "out_features": out_features,
            "legacy_ms": legacy_ms,
            "vec8_tile4_ms": tile4_ms,
            "vec8_tile4_speedup": legacy_ms / max(tile4_ms, 1e-9),
            "vec8_tile4_max_abs": m4[0],
            "vec8_tile4_relative_rmse": m4[2],
            "vec8_tile4_cosine": m4[3],
            "vec8_tile8_ms": tile8_ms,
            "vec8_tile8_speedup": legacy_ms / max(tile8_ms, 1e-9),
            "vec8_tile8_max_abs": m8[0],
            "vec8_tile8_relative_rmse": m8[2],
            "vec8_tile8_cosine": m8[3],
            "vec8_tile16_ms": tile16_ms,
            "vec8_tile16_speedup": legacy_ms / max(tile16_ms, 1e-9),
            "vec8_tile16_max_abs": m16[0],
            "vec8_tile16_relative_rmse": m16[2],
            "vec8_tile16_cosine": m16[3],
        }
        rows.append(row)

        print(
            f"[PASS] {name} | tokens={token_count:2d} | "
            f"legacy={legacy_ms:8.3f} ms | "
            f"vec8/tile4={tile4_ms:7.3f} ms ({row['vec8_tile4_speedup']:5.2f}x) | "
            f"vec8/tile8={tile8_ms:7.3f} ms ({row['vec8_tile8_speedup']:5.2f}x) | "
            f"vec8/tile16={tile16_ms:7.3f} ms ({row['vec8_tile16_speedup']:5.2f}x) | "
            f"cos4={m4[3]:.8f} cos8={m8[3]:.8f} cos16={m16[3]:.8f}"
        )

        del x, reference, actual4, actual8, actual16
        torch.cuda.synchronize(device)

    del layer, packed
    torch.cuda.empty_cache()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="A/B benchmark: legacy INT4 prefill vs vectorized vec8 tile4/tile8/tile16."
    )
    parser.add_argument("archive", nargs="?", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional projection limit for a short diagnostic run.",
    )
    args = parser.parse_args()

    if any(value <= 1 for value in args.tokens):
        raise ValueError("All --tokens values must be greater than one.")
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("--warmup must be >=0 and --repeats must be >=1")

    archive = Path(args.archive).resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    if torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError("This experiment targets GTX 1650 / SM75 only.")

    device = torch.device("cuda:0")
    extension = _load_cached_extension()
    if extension is None:
        raise RuntimeError(
            "Cached CUDA extension not found. Run test_hel_int4_cuda.py first "
            "to compile the updated C++/CUDA sources."
        )
    for symbol in ("linear_prefill_legacy", "linear_prefill_vec8"):
        if not hasattr(extension, symbol):
            raise RuntimeError(
                f"Cached extension is stale: missing {symbol}. "
                "Rebuild by running test_hel_int4_cuda.py."
            )

    print("=" * 104)
    print("HEL — REAL-WEIGHT PREFILL A/B: LEGACY vs VEC8 TILE4/TILE8/TILE16")
    print("=" * 104)
    print("Archive:", archive)
    print("GPU:", torch.cuda.get_device_name(device))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Token counts:", args.tokens)
    print("Warmup/repeats:", args.warmup, "/", args.repeats)
    print("All variants use the same packed RFS2 weights and FP16 inputs.")
    print("The normal runtime dispatch is not changed by this benchmark.")

    loader = RFS2Int4LayerLoader(archive)
    all_rows = []
    try:
        entries = projection_entries(loader)
        print("Quantized 2-D matrices in model.layers:", len(entries))
        if not entries:
            raise RuntimeError("No quantized model projection matrices found.")
        if not args.limit and len(entries) != 98:
            raise RuntimeError(
                f"Expected all 98 real quantized projection matrices, found {len(entries)}."
            )
        if args.limit:
            entries = entries[:args.limit]
            print("Diagnostic limit applied:", len(entries))

        for index, (name, _entry) in enumerate(entries, start=1):
            print(f"\n[{index}/{len(entries)}] {name}")
            all_rows.extend(
                benchmark_one(
                    loader, extension, name, device,
                    tuple(args.tokens), args.warmup, args.repeats,
                )
            )
    finally:
        loader.close()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = REPORT_DIR / f"hel_int4_prefill_tile16_ab_{stamp}.csv"
    fieldnames = list(all_rows[0].keys())
    with report.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 104)
    print("AGGREGATE PREFILL RESULTS — SUM OF PER-MATRIX CUDA EVENT TIMES")
    print("=" * 104)
    for token_count in args.tokens:
        selected = [row for row in all_rows if row["tokens"] == token_count]
        legacy_sum = sum(row["legacy_ms"] for row in selected)
        tile4_sum = sum(row["vec8_tile4_ms"] for row in selected)
        tile8_sum = sum(row["vec8_tile8_ms"] for row in selected)
        tile16_sum = sum(row["vec8_tile16_ms"] for row in selected)
        print(
            f"tokens={token_count:3d}: {len(selected)} matrices | "
            f"legacy={legacy_sum:.3f} ms | "
            f"vec8/tile4={tile4_sum:.3f} ms ({legacy_sum / max(tile4_sum, 1e-9):.3f}x) | "
            f"vec8/tile8={tile8_sum:.3f} ms ({legacy_sum / max(tile8_sum, 1e-9):.3f}x) | "
            f"vec8/tile16={tile16_sum:.3f} ms ({legacy_sum / max(tile16_sum, 1e-9):.3f}x) | "
            f"Tile16 vs Tile8={tile8_sum / max(tile16_sum, 1e-9):.3f}x"
        )

    print("Cases passed:", len(all_rows))
    print("CSV report:", report)
    print("=" * 104)
    print("ALL REAL-WEIGHT PREFILL PARITY CHECKS PASSED")
    print("This is projection-only A/B data, not whole-model speedup.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
