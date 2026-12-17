from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path


MARKER = "# HEL_FUSED_INT4_RUNTIME_INTEGRATION"
ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "core" / "mistral" / "int4_runtime.py"
BACKEND_SOURCE = Path(__file__).with_name("hel_int4_cuda_backend.py")
BACKEND_TARGET = ROOT / "core" / "mistral" / "hel_int4_cuda_backend.py"

IMPORT_ANCHOR = "import torch.nn.functional as F\n"

FORWARD_ANCHOR = """        weight = _dequantize_packed(
            qweight=qweight,
            scales=scales,
            shape=ctx.shape,
            group_size=ctx.group_size,
            output_dtype=inputs.dtype,
            output_device=inputs.device,
        )
        result = F.linear(inputs, weight, bias=None)
        del weight
        return result
"""

FUSED_CALL = """        # HEL_FUSED_INT4_RUNTIME_INTEGRATION
        # Use the cached SM75 kernel when supported; None preserves the old path.
        fused_result = try_fused_int4_linear(
            inputs=inputs,
            qweight=qweight,
            scales=scales,
            shape=ctx.shape,
            group_size=ctx.group_size,
        )
        if fused_result is not None:
            return fused_result

"""


def main() -> int:
    print("=" * 72)
    print("HEL — RFS2 FUSED INT4 RUNTIME INTEGRATION")
    print("=" * 72)

    if not RUNTIME.is_file():
        print(f"ERROR: runtime file not found: {RUNTIME}")
        return 1
    if not BACKEND_SOURCE.is_file():
        print(f"ERROR: backend source not found: {BACKEND_SOURCE}")
        return 1

    source = RUNTIME.read_text(encoding="utf-8")
    if MARKER in source:
        print("Runtime integration is already installed.")
        print(f"Backend expected at: {BACKEND_TARGET}")
        if not BACKEND_TARGET.is_file():
            print("ERROR: backend module is missing; restore it from this folder.")
            return 1
        return 0

    if IMPORT_ANCHOR not in source:
        print("ERROR: expected torch imports were not found; no files changed.")
        return 1
    if source.count(FORWARD_ANCHOR) != 1:
        print(
            "ERROR: expected exactly one forward dequantize/F.linear block; "
            "no files changed."
        )
        return 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = ROOT / "backups" / f"before_hel_fused_int4_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)

    shutil.copy2(RUNTIME, backup_dir / "int4_runtime.py")
    if BACKEND_TARGET.exists():
        shutil.copy2(BACKEND_TARGET, backup_dir / "hel_int4_cuda_backend.py")

    backend_text = BACKEND_SOURCE.read_text(encoding="utf-8")
    BACKEND_TARGET.write_text(backend_text, encoding="utf-8")

    source = source.replace(
        IMPORT_ANCHOR,
        IMPORT_ANCHOR
        + "\nfrom core.mistral.hel_int4_cuda_backend import try_fused_int4_linear\n",
        1,
    )
    source = source.replace(
        FORWARD_ANCHOR,
        FUSED_CALL + FORWARD_ANCHOR,
        1,
    )
    RUNTIME.write_text(source, encoding="utf-8")

    print("[PASS] Created runtime backup:")
    print(f"       {backup_dir}")
    print("[PASS] Installed CUDA backend:")
    print(f"       {BACKEND_TARGET}")
    print("[PASS] Patched RFS2Int4Linear forward.")
    print("[INFO] Backward remains on the original dequantized implementation.")
    print("[INFO] Unsupported cases automatically use the original fallback.")
    print()
    print("Next: run verify_hel_int4_runtime_integration.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
