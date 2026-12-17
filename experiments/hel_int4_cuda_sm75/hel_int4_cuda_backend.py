from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from pathlib import Path
from typing import Optional

import torch


_EXTENSION_NAME = "hel_rfs2_groupwise_int4_sm75"
_EXTENSION = None
_LOAD_ATTEMPTED = False
_WARNING_SENT = False


def _warn_once(message: str) -> None:
    global _WARNING_SENT
    if not _WARNING_SENT:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        _WARNING_SENT = True


def _load_cached_extension():
    """Load the already-built PyTorch extension without invoking a compiler."""
    global _EXTENSION, _LOAD_ATTEMPTED

    if _EXTENSION is not None:
        return _EXTENSION
    if _LOAD_ATTEMPTED:
        return None

    _LOAD_ATTEMPTED = True

    try:
        from torch.utils.cpp_extension import _get_build_directory

        build_dir = Path(_get_build_directory(_EXTENSION_NAME, verbose=False))
        candidates = [
            build_dir / f"{_EXTENSION_NAME}.pyd",
            build_dir / f"{_EXTENSION_NAME}.so",
        ]
        if build_dir.is_dir():
            candidates.extend(sorted(build_dir.glob(f"{_EXTENSION_NAME}*.pyd")))
            candidates.extend(sorted(build_dir.glob(f"{_EXTENSION_NAME}*.so")))

        library_path = next((p for p in candidates if p.is_file()), None)
        if library_path is None:
            _warn_once(
                "[RFS2 INT4 CUDA] Prebuilt extension was not found in the "
                "PyTorch extension cache; using the reference dequantize + "
                "F.linear path."
            )
            return None

        # Use the same import mechanism as torch.utils.cpp_extension.load(),
        # but do not call load(): that could try to invoke MSVC at chat startup.
        existing = sys.modules.get(_EXTENSION_NAME)
        if existing is not None:
            _EXTENSION = existing
            return _EXTENSION

        spec = importlib.util.spec_from_file_location(
            _EXTENSION_NAME, str(library_path)
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot create extension import spec: {library_path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[_EXTENSION_NAME] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(_EXTENSION_NAME, None)
            raise

        if not callable(getattr(module, "linear", None)):
            sys.modules.pop(_EXTENSION_NAME, None)
            raise ImportError("The cached extension does not expose linear().")

        _EXTENSION = module
        print(f"[RFS2 INT4 CUDA] Loaded fused INT4 operator: {library_path}")
        return _EXTENSION

    except Exception as exc:
        _warn_once(
            "[RFS2 INT4 CUDA] Could not load the cached extension "
            f"({type(exc).__name__}: {exc}); using reference dequantization."
        )
        return None


def try_fused_int4_linear(
    inputs: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    shape: tuple[int, ...],
    group_size: int,
) -> Optional[torch.Tensor]:
    """Return fused CUDA output, or None to request the existing safe fallback.

    The prototype binary is compiled specifically for SM75. The custom
    autograd Function still owns backward; this helper only replaces its
    forward calculation. Training gradients therefore continue to use the
    existing dequantized-weight backward implementation.
    """
    disabled = os.environ.get("RFS2_USE_FUSED_INT4", "1").strip().lower()
    if disabled in {"0", "false", "off", "no", "disable", "disabled"}:
        return None

    if not inputs.is_cuda:
        return None
    if inputs.dtype not in (torch.float16, torch.float32):
        return None
    if inputs.ndim < 1 or len(shape) != 2:
        return None
    if int(group_size) <= 0 or int(group_size) % 2:
        return None
    if inputs.shape[-1] != int(shape[1]):
        return None
    if qweight.device != inputs.device or scales.device != inputs.device:
        return None

    try:
        if torch.cuda.get_device_capability(inputs.device) != (7, 5):
            return None

        extension = _load_cached_extension()
        if extension is None:
            return None

        out_features, in_features = int(shape[0]), int(shape[1])
        flattened = inputs.reshape(-1, in_features).contiguous()
        output = extension.linear(
            flattened,
            qweight,
            scales,
            out_features,
            in_features,
            int(group_size),
        )
        return output.reshape(*inputs.shape[:-1], out_features)

    except Exception as exc:
        _warn_once(
            "[RFS2 INT4 CUDA] Fused operator invocation failed "
            f"({type(exc).__name__}: {exc}); using reference dequantization."
        )
        return None
