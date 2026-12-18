from __future__ import annotations

import importlib.util
import json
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

_PROFILE = None
_PROFILE_LOAD_ATTEMPTED = False
_DISPATCH_LOGGED: set[tuple] = set()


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

        # Import the already-built module. Do not call load(): that could
        # invoke MSVC/NVCC during normal chat startup.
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


def _load_dispatch_profile(device: torch.device):
    """Load a device/build-specific offline calibration profile once."""
    global _PROFILE, _PROFILE_LOAD_ATTEMPTED

    if _PROFILE_LOAD_ATTEMPTED:
        return _PROFILE
    _PROFILE_LOAD_ATTEMPTED = True

    configured = os.environ.get("RFS2_INT4_DISPATCH_PROFILE", "").strip()
    if configured:
        profile_path = Path(configured).expanduser()
    else:
        project_root = Path(__file__).resolve().parents[2]
        profile_path = (
            project_root / "reports" / "hel_int4_dispatch_profile_sm75.json"
        )

    try:
        if not profile_path.is_file():
            raise FileNotFoundError(profile_path)
        payload = json.loads(profile_path.read_text(encoding="utf-8"))

        expected = {
            "schema_version": 1,
            "device_name": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "dtype": "float16",
        }
        for key, expected_value in expected.items():
            if payload.get(key) != expected_value:
                raise ValueError(
                    f"profile {key} mismatch: found {payload.get(key)!r}, "
                    f"expected {expected_value!r}"
                )

        entries = {}
        for entry in payload.get("entries", []):
            key = (
                int(entry["in_features"]),
                int(entry["out_features"]),
                int(entry["group_size"]),
            )
            samples = sorted(
                entry["samples"],
                key=lambda item: int(item["tokens"]),
            )
            clean_samples = []
            previous_tokens = 0
            for sample in samples:
                tokens = int(sample["tokens"])
                baseline_ms = float(sample["baseline_ms"])
                fused_ms = float(sample["fused_ms"])
                if (
                    tokens <= previous_tokens
                    or baseline_ms <= 0
                    or fused_ms <= 0
                ):
                    raise ValueError(f"invalid calibration sample for shape {key}")
                previous_tokens = tokens
                baseline_peak_mb = float(sample.get("baseline_peak_delta_mb", 0.0))
                if baseline_peak_mb <= 0:
                    raise ValueError(
                        f"missing baseline peak-memory calibration for shape {key}"
                    )
                clean_samples.append({
                    "tokens": tokens,
                    "baseline_ms": baseline_ms,
                    "fused_ms": fused_ms,
                    "baseline_peak_delta_mb": baseline_peak_mb,
                })
            if clean_samples:
                entries[key] = clean_samples

        if not entries:
            raise ValueError("profile contains no usable calibrated shapes")
        max_runtime_tokens = int(payload.get("runtime_validated_max_tokens", 0))
        if max_runtime_tokens < 16:
            raise ValueError(
                "profile has no safe full-model-validated runtime token limit"
            )

        _PROFILE = {
            "path": str(profile_path),
            "margin": float(payload.get("baseline_margin", 0.03)),
            "max_runtime_tokens": int(payload.get("runtime_validated_max_tokens", 0)),
            "memory_reserve_mb": float(payload.get("memory_reserve_mb", 256.0)),
            "baseline_peak_safety_factor": float(
                payload.get("baseline_peak_safety_factor", 1.25)
            ),
            "entries": entries,
        }
        print(
            "[RFS2 INT4 CUDA] Adaptive dispatch profile loaded: "
            f"{profile_path} ({len(entries)} matrix shapes)"
        )
        return _PROFILE

    except Exception as exc:
        _warn_once(
            "[RFS2 INT4 CUDA] Adaptive profile unavailable or incompatible "
            f"({type(exc).__name__}: {exc}); retaining the current fused path."
        )
        return None


def _interpolate_profile(samples: list[dict], tokens: int):
    """Return interpolated baseline/fused milliseconds inside measured range."""
    if not samples:
        return None
    if tokens < samples[0]["tokens"] or tokens > samples[-1]["tokens"]:
        return None

    for sample in samples:
        if tokens == sample["tokens"]:
            return (
                sample["baseline_ms"],
                sample["fused_ms"],
                sample["baseline_peak_delta_mb"],
            )

    for left, right in zip(samples, samples[1:]):
        if left["tokens"] < tokens < right["tokens"]:
            ratio = (tokens - left["tokens"]) / (
                right["tokens"] - left["tokens"]
            )
            baseline_ms = (
                left["baseline_ms"]
                + ratio * (right["baseline_ms"] - left["baseline_ms"])
            )
            fused_ms = (
                left["fused_ms"]
                + ratio * (right["fused_ms"] - left["fused_ms"])
            )
            peak_mb = max(
                left["baseline_peak_delta_mb"],
                right["baseline_peak_delta_mb"],
            )
            return baseline_ms, fused_ms, peak_mb
    return None


def _select_prefill_algorithm(
    inputs: torch.Tensor,
    shape: tuple[int, ...],
    group_size: int,
) -> str:
    """Choose fused or reference GEMM. Unknown sizes conservatively use fused."""
    mode = os.environ.get("RFS2_INT4_DISPATCH", "fused").strip().lower()

    if mode in {"baseline", "dequant", "gemm", "reference"}:
        return "baseline"
    if mode not in {"auto", "adaptive"}:
        return "fused"

    # Calibration is FP16-only. Decode remains on the separately validated
    # fused Vec8 kernel, and unsupported dtypes keep the pre-existing behavior.
    if inputs.dtype != torch.float16 or inputs.ndim < 1 or len(shape) != 2:
        return "fused"
    if int(group_size) != 128 or inputs.shape[-1] != int(shape[1]):
        return "fused"

    tokens = int(inputs.numel() // inputs.shape[-1])
    if tokens <= 1:
        return "fused"

    profile = _load_dispatch_profile(inputs.device)
    if profile is None:
        return "fused"
    if tokens > profile["max_runtime_tokens"]:
        # Projection-only calibration may extend farther than full-model
        # validation. Keep larger M values on the tested fused path.
        return "fused"

    key = (int(shape[1]), int(shape[0]), int(group_size))
    samples = profile["entries"].get(key)
    if not samples:
        return "fused"

    interpolated = _interpolate_profile(samples, tokens)
    if interpolated is None:
        # Do not extrapolate beyond measured data. This is particularly
        # important for long contexts such as 16K/128K.
        return "fused"

    baseline_ms, fused_ms, baseline_peak_mb = interpolated
    margin = profile["margin"]
    algorithm = (
        "baseline"
        if baseline_ms < fused_ms * (1.0 - margin)
        else "fused"
    )

    # The full-model runtime already occupies GPU memory. A baseline choice is
    # accepted only if there is room for the measured temporary allocations,
    # a safety multiplier and a fixed reserve. Otherwise use fused INT4.
    memory_guard = "ok"
    if algorithm == "baseline":
        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info(inputs.device)
            required_mb = (
                baseline_peak_mb * profile["baseline_peak_safety_factor"]
                + profile["memory_reserve_mb"]
            )
            if free_bytes < required_mb * (1024 ** 2):
                algorithm = "fused"
                memory_guard = (
                    f"fused: VRAM guard free={free_bytes / (1024 ** 2):.0f}MB "
                    f"required={required_mb:.0f}MB"
                )
        except Exception:
            algorithm = "fused"
            memory_guard = "fused: VRAM availability check failed"

    if os.environ.get("RFS2_INT4_DISPATCH_LOG", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }:
        log_key = (tokens, key, algorithm)
        if log_key not in _DISPATCH_LOGGED:
            _DISPATCH_LOGGED.add(log_key)
            print(
                f"[RFS2 INT4 CUDA] auto M={tokens} K={key[0]} N={key[1]} "
                f"-> {algorithm} "
                f"(baseline={baseline_ms:.3f}ms, fused={fused_ms:.3f}ms; "
                f"baseline_scratch={baseline_peak_mb:.0f}MB; {memory_guard})"
            )
    return algorithm


def try_fused_int4_linear(
    inputs: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    shape: tuple[int, ...],
    group_size: int,
) -> Optional[torch.Tensor]:
    """Return fused output, or None to invoke the original dequantize+F.linear.

    RFS2_INT4_DISPATCH=fused preserves the original behavior.
    RFS2_INT4_DISPATCH=baseline explicitly selects reference GEMM.
    RFS2_INT4_DISPATCH=auto uses a device/build-specific offline profile.
    The default RFS2_USE_FUSED_INT4=0 still disables this path entirely.
    """
    disabled = os.environ.get("RFS2_USE_FUSED_INT4", "0").strip().lower()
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

        algorithm = _select_prefill_algorithm(inputs, shape, group_size)
        if algorithm == "baseline":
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
