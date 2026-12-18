from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

os.environ["RFS2_USE_FUSED_INT4"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.mistral.int4_runtime import (  # noqa: E402
    RFS2Int4LayerLoader,
    RFS2Int4Linear,
    _dequantize_packed,
)
from core.mistral.hel_int4_cuda_backend import _load_cached_extension  # noqa: E402


def choose_entries(loader):
    wanted = ("q_proj", "gate_proj", "down_proj")
    selected = {}

    for semantic in wanted:
        for name, entry in loader.entries.items():
            if (
                semantic in name
                and entry.get("kind") == "groupwise_symmetric_int4"
                and len(entry.get("original_shape", [])) == 2
            ):
                selected[semantic] = name
                break

    return selected


def compare_one(loader, name: str, semantic: str, device: torch.device):
    packed = loader.load_tensor(name)
    layer = RFS2Int4Linear(packed).to(device=device)
    module = layer  # RFS2Int4Linear owns qweight/scales directly.

    out_features, in_features = packed.shape
    torch.manual_seed(20261217)
    x = torch.randn(
        1, in_features, device=device, dtype=torch.float16
    )

    reference_weight = _dequantize_packed(
        module.qweight,
        module.scales,
        (out_features, in_features),
        module.group_size,
        output_dtype=x.dtype,
        output_device=device,
    )
    reference = F.linear(x, reference_weight, bias=None)
    actual = layer(x)

    torch.cuda.synchronize(device)
    diff = actual.float() - reference.float()
    max_abs = float(diff.abs().max().item())
    rmse = float(torch.sqrt(torch.mean(diff.square())).item())
    denom = float(torch.sqrt(torch.mean(reference.float().square())).item())
    relative_rmse = rmse / max(denom, 1e-8)
    cosine = float(
        F.cosine_similarity(
            actual.float().reshape(1, -1),
            reference.float().reshape(1, -1),
            dim=1,
        ).item()
    )

    if not torch.isfinite(actual).all():
        raise RuntimeError(f"{semantic}: output contains NaN or Inf")
    if cosine < 0.999 or relative_rmse > 0.02:
        raise RuntimeError(
            f"{semantic}: parity outside guardrail "
            f"(cosine={cosine:.8f}, relative_rmse={relative_rmse:.6g})"
        )

    # The custom autograd Function still provides the existing input-gradient
    # backward path; only its forward call is replaced by the fused operator.
    x_grad = x.detach().clone().requires_grad_(True)
    grad_output = layer(x_grad)
    grad_output.float().sum().backward()
    if x_grad.grad is None or not torch.isfinite(x_grad.grad).all():
        raise RuntimeError(f"{semantic}: backward/input gradient failed")

    print(f"[PASS] {semantic}: {name}")
    print(
        f"       max_abs={max_abs:.6g}, rmse={rmse:.6g}, "
        f"relative_rmse={relative_rmse:.6g}, cosine={cosine:.8f}"
    )
    print("[PASS] input backward gradient")

    del layer, module, packed, x, x_grad, reference_weight, reference, actual
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate HEL fused INT4 runtime integration with real RFS2 weights."
    )
    parser.add_argument(
        "archive",
        nargs="?",
        default=str(ROOT / "models" / "rfs2" / "ministral-3b-int4.rfs2"),
        help="Path to the local RFS2 INT4 model archive.",
    )
    args = parser.parse_args()
    archive = Path(args.archive).resolve()

    print("=" * 72)
    print("HEL — REAL RFS2 INT4 RUNTIME VALIDATION")
    print("=" * 72)
    print("Archive:", archive)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)

    if not archive.is_file():
        raise FileNotFoundError(archive)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    if torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError("This extension is compiled specifically for SM75.")

    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(device))

    if _load_cached_extension() is None:
        raise RuntimeError(
            "The compiled fused INT4 extension was not loaded. "
            "Run the standalone CUDA build test first."
        )

    loader = RFS2Int4LayerLoader(archive)
    try:
        selected = choose_entries(loader)
        if len(selected) != 3:
            raise RuntimeError(
                "Could not locate q_proj, gate_proj and down_proj INT4 entries. "
                f"Found: {selected}"
            )

        for semantic in ("q_proj", "gate_proj", "down_proj"):
            compare_one(loader, selected[semantic], semantic, device)

    finally:
        loader.close()

    print()
    print("=" * 72)
    print("REAL-WEIGHT FORWARD PARITY + BACKWARD CHECKS PASSED")
    print("The model-wide tokens/second benchmark is a separate next step.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
