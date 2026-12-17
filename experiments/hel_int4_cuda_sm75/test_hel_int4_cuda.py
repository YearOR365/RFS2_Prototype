from __future__ import annotations

import os
import shutil
import statistics
import sys
from pathlib import Path

# Set CUDA 13.5 before importing torch: cpp_extension reads CUDA_HOME at import.
CUDA_ROOT = os.environ.get(
    "CUDA_HOME",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5",
)
os.environ["CUDA_HOME"] = CUDA_ROOT
os.environ["CUDA_PATH"] = CUDA_ROOT
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
os.environ.setdefault("MAX_JOBS", "2")

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import CUDA_HOME, load

GROUP_SIZE = 128
ROOT = Path(__file__).resolve().parent
CPP_SOURCE = ROOT / "hel_int4_ext.cpp"
CUDA_SOURCE = ROOT / "hel_int4_kernel.cu"


def check_environment() -> None:
    print("=" * 76)
    print("HEL — RFS2 GROUPWISE INT4 CUDA OPERATOR")
    print("=" * 76)
    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("PyTorch CUDA:", torch.version.cuda)
    print("CUDA_HOME:", CUDA_HOME)
    print("nvcc:", shutil.which("nvcc"))
    print("cl:", shutil.which("cl"))
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable.")
    if CUDA_HOME is None:
        raise RuntimeError("PyTorch did not detect CUDA_HOME.")

    nvcc_path = Path(CUDA_HOME) / "bin" / "nvcc.exe"
    if not nvcc_path.is_file():
        raise FileNotFoundError(f"CUDA compiler not found: {nvcc_path}")
    if shutil.which("cl") is None:
        raise RuntimeError(
            "cl.exe is not visible. Launch this script from Visual Studio 2022 "
            "Developer Command Prompt or x64 Native Tools Command Prompt."
        )

    capability = torch.cuda.get_device_capability(0)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Compute capability:", capability)
    print("Target architecture:", os.environ["TORCH_CUDA_ARCH_LIST"])
    print("MAX_JOBS:", os.environ["MAX_JOBS"])
    if capability != (7, 5):
        print("WARNING: this experiment was configured specifically for SM 7.5.")

    if torch.version.cuda != "13.2":
        print("NOTE: this script was prepared for the reported PyTorch cu132 build.")
    if not CPP_SOURCE.is_file() or not CUDA_SOURCE.is_file():
        raise FileNotFoundError("CUDA extension source files are missing.")


def build_extension():
    print("\n[BUILD] Compiling the RFS2 INT4 CUDA operator...")
    return load(
        name="hel_rfs2_groupwise_int4_sm75",
        sources=[str(CPP_SOURCE), str(CUDA_SOURCE)],
        extra_cflags=["/O2"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-Xcompiler=/Zc:preprocessor"],
        with_cuda=True,
        verbose=True,
    )


def make_reference_weight(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    out_features: int,
    in_features: int,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    # Mirrors core/mistral/int4_runtime.py::_dequantize_packed:
    # low nibble first, high nibble second, signed two's-complement values,
    # flat groups, FP32 multiply by one scale per group, then dtype cast.
    packed = qweight.to(torch.int16)
    low = torch.bitwise_and(packed, 0x0F)
    high = torch.bitwise_and(torch.bitwise_right_shift(packed, 4), 0x0F)

    signed = torch.empty(
        qweight.numel() * 2, dtype=torch.int16, device=qweight.device
    )
    signed[0::2] = low
    signed[1::2] = high
    signed = torch.where(signed >= 8, signed - 16, signed).to(torch.float32)

    group_count = scales.numel()
    restored = (
        signed.reshape(group_count, group_size)
        * scales.reshape(group_count, 1)
    ).reshape(-1)

    numel = out_features * in_features
    return restored[:numel].reshape(out_features, in_features).to(dtype)


def pack_random_rfs2_matrix(
    out_features: int,
    in_features: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    # RFS2 quantizer emits values in [-7, 7], packed low nibble first.
    numel = out_features * in_features
    if numel % GROUP_SIZE != 0 or numel % 2 != 0:
        raise ValueError("Test dimensions must be divisible by group size and 2.")

    q = torch.randint(
        -7, 8, (numel,), device=device, dtype=torch.int16
    )
    unsigned = torch.bitwise_and(q, 0x0F).to(torch.uint8)
    qweight = torch.bitwise_or(
        unsigned[0::2],
        torch.bitwise_left_shift(unsigned[1::2], 4),
    ).contiguous()

    group_count = numel // GROUP_SIZE
    scales = (
        torch.rand(group_count, device=device, dtype=torch.float32) * 0.035
        + 0.005
    ).contiguous()
    return qweight, scales


def median_ms(fn, repeats: int = 5) -> float:
    for _ in range(2):
        result = fn()
        del result
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
        del result
    return statistics.median(samples)


def run_case(
    extension,
    name: str,
    out_features: int,
    in_features: int,
    tokens: int,
) -> None:
    device = "cuda"
    qweight, scales = pack_random_rfs2_matrix(
        out_features, in_features, device
    )
    x = torch.randn(
        tokens, in_features, device=device, dtype=torch.float16
    )

    reference_weight = make_reference_weight(
        qweight, scales, out_features, in_features, GROUP_SIZE, x.dtype
    )
    reference = F.linear(x, reference_weight)
    actual = extension.linear(
        x, qweight, scales, out_features, in_features, GROUP_SIZE
    )
    torch.cuda.synchronize()

    difference = (actual.float() - reference.float()).abs()
    max_abs = float(difference.max().item())
    mean_abs = float(difference.mean().item())
    rmse = float(torch.sqrt(torch.mean(difference.square())).item())
    cosine = float(F.cosine_similarity(
        actual.float().reshape(1, -1),
        reference.float().reshape(1, -1),
        dim=1,
    ).item())

    def baseline():
        weight = make_reference_weight(
            qweight, scales, out_features, in_features,
            GROUP_SIZE, x.dtype
        )
        return F.linear(x, weight)

    def fused():
        return extension.linear(
            x, qweight, scales, out_features, in_features, GROUP_SIZE
        )

    baseline_time = median_ms(baseline)
    fused_time = median_ms(fused)

    print(f"\n[{name}] tokens={tokens}, K={in_features}, N={out_features}")
    print(
        f"  parity: max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}, "
        f"rmse={rmse:.6g}, cosine={cosine:.8f}"
    )
    print(f"  baseline unpack + F.linear: {baseline_time:.3f} ms")
    print(f"  fused packed INT4 kernel:   {fused_time:.3f} ms")
    if fused_time > 0:
        print(f"  measured ratio:             {baseline_time / fused_time:.2f}x")

    if not torch.isfinite(actual).all():
        raise RuntimeError(f"{name}: fused output contains NaN or Inf.")
    if max_abs > 0.12 and rmse > 0.025:
        raise RuntimeError(
            f"{name}: parity tolerance failed: max_abs={max_abs:.6g}, "
            f"rmse={rmse:.6g}"
        )

    del qweight, scales, x, reference_weight, reference, actual, difference
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def main() -> None:
    check_environment()
    extension = build_extension()

    # Real Ministral projection matrix dimensions; each case is released
    # before the next one to keep GTX 1650 VRAM use controlled.
    cases = [
        ("q_proj_decode", 4096, 4096, 1),
        ("gate_proj_decode", 14336, 4096, 1),
        ("down_proj_decode", 4096, 14336, 1),
        ("q_proj_prefill", 4096, 4096, 11),
    ]
    for case in cases:
        run_case(extension, *case)

    print("\n" + "=" * 76)
    print("BUILD + NUMERICAL PARITY TESTS PASSED")
    print("This is a standalone prototype; runtime integration is intentionally off.")
    print("=" * 76)


if __name__ == "__main__":
    main()
