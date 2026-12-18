from __future__ import annotations

import argparse
import csv
import gc
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from core.mistral.int4_runtime import RFS2Int4LayerLoader, RFS2Int4Linear, _dequantize_packed
from core.mistral.hel_int4_cuda_backend import _load_cached_extension


DEFAULT_ARCHIVE = ROOT / "models" / "rfs2" / "ministral-3b-int4.rfs2"
REPORT_DIR = ROOT / "reports"

# One representative of each distinct KxN shape in Ministral's 98 INT4 matrices.
PROJECTION_SUFFIXES = (
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
)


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
        gc.collect()
    return statistics.median(samples)


def check_small_parity(layer, extension, name, k, n, group_size, device, tokens):
    x = torch.randn(1, tokens, k, device=device, dtype=torch.float16)
    with torch.inference_mode():
        weight = _dequantize_packed(
            layer.qweight, layer.scales, (n, k), group_size,
            output_dtype=x.dtype, output_device=device,
        )
        reference = F.linear(x, weight, bias=None)
        candidate = extension.linear(
            x.reshape(-1, k).contiguous(),
            layer.qweight, layer.scales, n, k, group_size,
        ).reshape(1, tokens, n)
        diff = candidate.float() - reference.float()
        max_abs = float(diff.abs().max().item())
        rmse = float(torch.sqrt(torch.mean(diff.square())).item())
        ref_rms = float(torch.sqrt(torch.mean(reference.float().square())).item())
        relative_rmse = rmse / max(ref_rms, 1e-8)
        cosine = float(F.cosine_similarity(
            candidate.float().reshape(1, -1),
            reference.float().reshape(1, -1),
            dim=1,
        ).item())
        if not torch.isfinite(candidate).all() or cosine < 0.999 or relative_rmse > 0.02:
            raise RuntimeError(
                f"{name}: parity failed at check M={tokens}: "
                f"cosine={cosine:.8f}, relative_rmse={relative_rmse:.6g}"
            )
    del x, weight, reference, candidate, diff
    gc.collect()
    torch.cuda.empty_cache()
    return max_abs, rmse, relative_rmse, cosine


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fast large-M screening of four representative real Ministral INT4 "
            "projection shapes. This is a projection-only scan and never writes "
            "or modifies the runtime dispatch profile."
        )
    )
    parser.add_argument("archive", nargs="?", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--layers", type=int, nargs="+", default=[0],
                        help="Representative model layers (default: 0).")
    parser.add_argument("--tokens", type=int, nargs="+",
                        default=[16384, 32768, 65536])
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--parity-tokens", type=int, default=128)
    parser.add_argument("--reserve-mb", type=float, default=512.0,
                        help="Keep at least this much free VRAM after estimated allocations.")
    parser.add_argument("--csv-out", default="")
    args = parser.parse_args()

    token_counts = sorted(set(args.tokens))
    if not token_counts or any(m < 2 for m in token_counts):
        raise ValueError("All --tokens values must be >= 2.")
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("--warmup must be >=0 and --repeats must be >=1.")
    if args.parity_tokens < 2 or args.reserve_mb < 0:
        raise ValueError("Invalid parity token count or VRAM reserve.")
    if any(layer < 0 or layer >= 14 for layer in args.layers):
        raise ValueError("Layer indices must be in [0, 13].")

    archive = Path(args.archive).resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (7, 5):
        raise RuntimeError("This scan targets GTX 1650 / SM75.")

    extension = _load_cached_extension()
    if extension is None or not callable(getattr(extension, "linear", None)):
        raise RuntimeError("Cached fused INT4 extension is unavailable.")

    expected_names = [
        f"model.layers.{layer}.{suffix}"
        for layer in args.layers
        for suffix in PROJECTION_SUFFIXES
    ]

    print("=" * 100)
    print("HEL — QUICK LARGE-M INT4 SCREENING")
    print("=" * 100)
    print("GPU:", torch.cuda.get_device_name(device))
    print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
    print("Representative projections:", len(expected_names))
    print("M values:", token_counts)
    print("Warmup/repeats:", args.warmup, "/", args.repeats)
    print("Parity check:", args.parity_tokens, "tokens per matrix")
    print("VRAM reserve:", f"{args.reserve_mb:.0f} MB")
    print("No dispatcher profile will be created or changed.")

    loader = RFS2Int4LayerLoader(archive)
    rows = []
    try:
        available = {name for name, _entry in loader.entries.items()}
        missing = [name for name in expected_names if name not in available]
        if missing:
            raise RuntimeError("Missing representative archive entries: " + ", ".join(missing))

        for index, name in enumerate(expected_names, start=1):
            print(f"\n[{index}/{len(expected_names)}] {name}")
            packed = loader.load_tensor(name)
            layer = RFS2Int4Linear(packed).to(device=device)
            n, k = map(int, packed.shape)
            group_size = int(packed.group_size)
            if group_size != 128:
                raise RuntimeError(f"{name}: expected group_size=128, got {group_size}")

            parity = check_small_parity(
                layer, extension, name, k, n, group_size, device,
                min(args.parity_tokens, 256),
            )
            print(
                f"[PARITY PASS] M={min(args.parity_tokens, 256)} "
                f"cos={parity[3]:.8f} relRMSE={parity[2]:.6g}"
            )

            def baseline(x):
                weight = _dequantize_packed(
                    layer.qweight, layer.scales, (n, k), group_size,
                    output_dtype=x.dtype, output_device=device,
                )
                result = F.linear(x, weight, bias=None)
                del weight
                return result

            def fused(x):
                flat = x.reshape(-1, k).contiguous()
                return extension.linear(
                    flat, layer.qweight, layer.scales, n, k, group_size,
                ).reshape(*x.shape[:-1], n)

            stopped_after_oom = False
            for m in token_counts:
                free_before, total_bytes = torch.cuda.mem_get_info(device)
                free_before_mb = free_before / (1024 ** 2)
                # Approximate FP16 input + output + dequantized baseline weight.
                estimated_mb = (2.0 * m * (k + n) + 2.0 * k * n) / (1024 ** 2)
                if free_before_mb < estimated_mb + args.reserve_mb:
                    print(
                        f"[SKIP MEMORY] M={m}: free={free_before_mb:.0f} MB, "
                        f"estimated={estimated_mb:.0f} MB + reserve={args.reserve_mb:.0f} MB"
                    )
                    rows.append({
                        "tensor": name, "in_features": k, "out_features": n,
                        "group_size": group_size, "tokens": m, "status": "skipped_memory",
                        "baseline_ms": "", "fused_ms": "", "baseline_over_fused": "",
                        "free_vram_before_mb": free_before_mb,
                        "estimated_working_set_mb": estimated_mb,
                        "peak_allocated_mb": "", "parity_check_tokens": args.parity_tokens,
                        "parity_cosine": parity[3], "parity_relative_rmse": parity[2],
                    })
                    stopped_after_oom = True
                    break

                x = None
                try:
                    x = torch.randn(1, m, k, device=device, dtype=torch.float16)
                    torch.cuda.reset_peak_memory_stats(device)
                    with torch.inference_mode():
                        # Keep the two outputs out of memory at the same time.
                        # Each timed call returns and releases its output before the next starts.
                        if m % 2:
                            base_ms = timed_ms(lambda: baseline(x), args.warmup, args.repeats)
                            fused_ms = timed_ms(lambda: fused(x), args.warmup, args.repeats)
                        else:
                            fused_ms = timed_ms(lambda: fused(x), args.warmup, args.repeats)
                            base_ms = timed_ms(lambda: baseline(x), args.warmup, args.repeats)
                    sync_cuda()
                    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    ratio = base_ms / max(fused_ms, 1e-9)
                    row = {
                        "tensor": name, "in_features": k, "out_features": n,
                        "group_size": group_size, "tokens": m, "status": "ok",
                        "baseline_ms": base_ms, "fused_ms": fused_ms,
                        "baseline_over_fused": ratio,
                        "free_vram_before_mb": free_before_mb,
                        "estimated_working_set_mb": estimated_mb,
                        "peak_allocated_mb": peak_mb,
                        "parity_check_tokens": args.parity_tokens,
                        "parity_cosine": parity[3],
                        "parity_relative_rmse": parity[2],
                    }
                    rows.append(row)
                    print(
                        f"[PASS] M={m:6d} | baseline={base_ms:10.3f} ms | "
                        f"fused={fused_ms:10.3f} ms | ratio={ratio:6.3f}x | "
                        f"freeVRAM={free_before_mb:.0f} MB | peak={peak_mb:.0f} MB"
                    )
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                    if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                        raise
                    print(f"[OOM] M={m}: {exc}")
                    rows.append({
                        "tensor": name, "in_features": k, "out_features": n,
                        "group_size": group_size, "tokens": m, "status": "oom",
                        "baseline_ms": "", "fused_ms": "", "baseline_over_fused": "",
                        "free_vram_before_mb": free_before_mb,
                        "estimated_working_set_mb": estimated_mb,
                        "peak_allocated_mb": "", "parity_check_tokens": args.parity_tokens,
                        "parity_cosine": parity[3], "parity_relative_rmse": parity[2],
                    })
                    stopped_after_oom = True
                finally:
                    del x
                    gc.collect()
                    torch.cuda.empty_cache()
                if stopped_after_oom:
                    break

            del layer, packed
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        loader.close()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = Path(args.csv_out).resolve() if args.csv_out else (
        REPORT_DIR / f"hel_int4_large_m_quick_scan_{stamp}.csv"
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "tensor", "in_features", "out_features", "group_size", "tokens", "status",
        "baseline_ms", "fused_ms", "baseline_over_fused",
        "free_vram_before_mb", "estimated_working_set_mb", "peak_allocated_mb",
        "parity_check_tokens", "parity_cosine", "parity_relative_rmse",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 100)
    print("QUICK LARGE-M SCREENING COMPLETE")
    print("CSV:", csv_path)
    print("Rows:", len(rows), "| successful:", sum(r["status"] == "ok" for r in rows))
    print("This projection-only screen does not authorize larger runtime dispatch limits.")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
