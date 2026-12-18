"""W15.9: persistent-reader full Pythia-1.4B CPU forward and KV-cache generation.

One FP16 model instance is populated in-place from RFS2 Family, then overwritten
in-place from the source Safetensors checkpoint for parity. No second model copy
is created. The conservative RAM preflight runs before allocating the model.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

from .family import iter_family_tensor_chunks_from_reader
from .reader import RFS2Reader
from .w15_5_gpt_neox_layer import _load_pythia_config


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _available_memory_bytes() -> int:
    """Best-effort available physical RAM without a mandatory psutil dependency."""
    try:
        import psutil  # type: ignore
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return int(status.ullAvailPhys)
    if hasattr(os, "sysconf"):
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    raise RuntimeError("Cannot determine available physical RAM on this platform")


def _estimate_fp16_tensor_bytes(safetensors_path: Path) -> tuple[int, int, int]:
    """Conservatively estimate one FP16 model copy from Safetensors shapes only."""
    from safetensors import safe_open

    total_elements = 0
    tensor_count = 0
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as sf:
        for name in sf.keys():
            shape = sf.get_slice(name).get_shape()
            numel = math.prod(int(x) for x in shape) if shape else 1
            total_elements += numel
            tensor_count += 1
    return total_elements * 2, total_elements, tensor_count


def _required_memory_bytes(model_bytes: int, *, headroom_ratio: float, reserve_bytes: int) -> int:
    if model_bytes < 0 or headroom_ratio < 0 or reserve_bytes < 0:
        raise ValueError("Memory estimates and reserves must be non-negative")
    return int(model_bytes * (1.0 + headroom_ratio)) + int(reserve_bytes)


def _cpu_fp16_kernel_preflight(torch: Any) -> dict[str, Any]:
    """Exercise core CPU FP16 ops before allocating the full model."""
    import torch.nn.functional as F

    dtype = torch.float16
    x = torch.linspace(-1.0, 1.0, 64, dtype=dtype, device="cpu").reshape(2, 4, 8)
    layer_norm = F.layer_norm(x, (8,))
    weight = torch.linspace(-0.5, 0.5, 8 * 12, dtype=dtype, device="cpu").reshape(12, 8)
    bias = torch.zeros(12, dtype=dtype, device="cpu")
    projected = F.linear(layer_norm, weight, bias)
    q = projected.reshape(2, 4, 3, 4).transpose(1, 2)
    scores = torch.matmul(q, q.transpose(-1, -2)) / (4.0 ** 0.5)
    causal = torch.triu(torch.ones((4, 4), dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal, torch.finfo(dtype).min)
    probabilities = torch.softmax(scores, dim=-1)
    activated = F.gelu(projected)
    outputs = [layer_norm, projected, scores, probabilities, activated]
    if not all(bool(torch.isfinite(value).all().item()) for value in outputs):
        raise RuntimeError("CPU FP16 kernel preflight produced non-finite values")
    return {
        "ok": True,
        "device": "CPU",
        "dtype": "FP16",
        "operations": ["layer_norm", "linear", "matmul", "causal_masked_fill", "softmax", "gelu"],
        "finite_outputs": True,
    }


def _memory_preflight(source_path: Path, *, reserve_bytes: int) -> dict[str, int | bool | float]:
    estimated_fp16_bytes, total_elements, tensor_count = _estimate_fp16_tensor_bytes(source_path)
    available = _available_memory_bytes()
    # One FP16 model + 25% transient headroom + an OS/runtime reserve.
    required = _required_memory_bytes(estimated_fp16_bytes, headroom_ratio=0.25, reserve_bytes=reserve_bytes)
    return {
        "estimated_fp16_model_bytes_including_source_buffers": estimated_fp16_bytes,
        "estimated_elements_including_source_buffers": total_elements,
        "source_tensor_count": tensor_count,
        "transient_headroom_ratio": 0.25,
        "available_physical_ram_bytes": available,
        "required_available_ram_bytes": required,
        "reserve_bytes": int(reserve_bytes),
        "estimated_remaining_after_model_and_reserve_bytes": available - estimated_fp16_bytes - int(reserve_bytes),
        "passed": available >= required,
    }


def _family_manifest_descriptors(archive_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    with RFS2Reader(archive_path) as reader:
        model_meta = reader.manifest.get("model", {})
        if model_meta.get("family_format") != "RFS2-FAMILY-XOR":
            raise ValueError("Input archive is not an RFS2 Family XOR archive")
        base_version = model_meta.get("base_version")
        target_version = model_meta.get("target_version")
        if not isinstance(base_version, str) or not isinstance(target_version, str):
            raise ValueError("Family archive has invalid version labels")
        pairs = model_meta.get("tensor_pairs")
        if not isinstance(pairs, list):
            raise ValueError("Family archive has no tensor_pairs index")
        descriptors: dict[str, dict[str, Any]] = {}
        for pair in pairs:
            name = pair.get("logical_name")
            if not isinstance(name, str) or name in descriptors:
                raise ValueError(f"Invalid or duplicate family tensor name: {name!r}")
            descriptors[name] = {
                "dtype": pair["dtype"],
                "shape": list(pair["shape"]),
                "nbytes": int(pair["nbytes"]),
            }
        return descriptors, {"base_version": base_version, "target_version": target_version}


def _torch_dtype_map(torch: Any) -> dict[str, Any]:
    return {
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
        "U8": torch.uint8,
        "I8": torch.int8,
        "BOOL": torch.bool,
    }


def _is_known_structural_buffer(name: str) -> bool:
    # These are architecture-generated attention/RoPE buffers, not learned weights.
    return bool(re.fullmatch(
        r"gpt_neox\.layers\.\d+\.attention\.(?:bias|masked_bias|rotary_emb\.inv_freq)", name
    ))


def _validate_source_schema(source_path: Path, parameter_names: set[str]) -> dict[str, Any]:
    from safetensors import safe_open

    with safe_open(str(source_path), framework="pt", device="cpu") as sf:
        source_names = set(sf.keys())
    missing = sorted(parameter_names - source_names)
    extra = sorted(source_names - parameter_names)
    unknown_extra = [name for name in extra if not _is_known_structural_buffer(name)]
    if missing:
        raise KeyError("Safetensors is missing model parameters: " + ", ".join(missing[:20]))
    if unknown_extra:
        raise KeyError("Unrecognized non-parameter Safetensors tensors: " + ", ".join(unknown_extra[:20]))
    return {
        "source_tensor_count": len(source_names),
        "model_parameter_tensor_count": len(parameter_names),
        "structural_buffer_count": len(extra),
        "structural_buffer_names": extra,
    }


def _copy_raw_parameter_into_model(
    torch: Any,
    parameter: Any,
    raw: bytearray,
    descriptor: dict[str, Any],
    name: str,
) -> None:
    dtype_name = str(descriptor["dtype"]).upper()
    dtype_map = _torch_dtype_map(torch)
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported parameter dtype {dtype_name} for {name}")
    if list(parameter.shape) != list(descriptor["shape"]):
        raise ValueError(
            f"Shape mismatch for {name}: model={list(parameter.shape)}, archive={descriptor['shape']}"
        )
    expected_bytes = int(parameter.numel()) * torch.empty((), dtype=dtype_map[dtype_name]).element_size()
    if len(raw) != expected_bytes or len(raw) != int(descriptor["nbytes"]):
        raise ValueError(f"Byte-size mismatch for {name}: got {len(raw)}, expected {expected_bytes}")
    source_tensor = torch.frombuffer(raw, dtype=dtype_map[dtype_name]).reshape(parameter.shape)
    with torch.no_grad():
        parameter.copy_(source_tensor.to(device="cpu", dtype=parameter.dtype))
    del source_tensor


def _load_model_from_family(
    torch: Any,
    model: Any,
    archive_path: Path,
    version: str,
    descriptors: dict[str, dict[str, Any]],
    *,
    progress_every: int = 24,
) -> dict[str, Any]:
    """Load one checkpoint version while reusing one parsed archive reader.

    The prior loader opened RFS2Reader once per parameter tensor (292 times),
    re-reading and reparsing the complete family manifest and chunk index on
    every open. This version keeps one reader open for the entire model load.
    Each tensor is still streamed, XOR-reconstructed (for target), and fully
    SHA-256 verified before copying into the model.
    """
    parameters = dict(model.named_parameters())
    missing = sorted(set(parameters) - set(descriptors))
    if missing:
        raise KeyError("Family archive is missing model parameters: " + ", ".join(missing[:20]))
    loaded = 0
    payload_bytes = 0
    start = time.perf_counter()
    with RFS2Reader(archive_path) as reader:
        for name, parameter in parameters.items():
            descriptor = descriptors[name]
            raw = bytearray()
            for block in iter_family_tensor_chunks_from_reader(reader, name, version):
                raw.extend(block)
            _copy_raw_parameter_into_model(torch, parameter, raw, descriptor, name)
            payload_bytes += len(raw)
            loaded += 1
            del raw
            if progress_every and loaded % progress_every == 0:
                print(f"    loaded {loaded}/{len(parameters)} parameter tensors", flush=True)
    return {
        "loaded_parameter_tensors": loaded,
        "parameter_tensor_count": len(parameters),
        "source_payload_bytes": payload_bytes,
        "load_seconds": time.perf_counter() - start,
        "family_tensor_sha256_verified": True,
        "archive_reader_open_count_for_version": 1,
        "family_metadata_parse_count_for_version": 1,
        "reader_reused_across_parameter_tensors": True,
    }


def _load_model_from_safetensors(torch: Any, model: Any, source_path: Path) -> dict[str, Any]:
    from safetensors import safe_open

    parameters = dict(model.named_parameters())
    loaded = 0
    payload_bytes = 0
    start = time.perf_counter()
    with safe_open(str(source_path), framework="pt", device="cpu") as sf:
        for name, parameter in parameters.items():
            source = sf.get_tensor(name)
            if tuple(source.shape) != tuple(parameter.shape):
                raise ValueError(
                    f"Source/model shape mismatch for {name}: {tuple(source.shape)} != {tuple(parameter.shape)}"
                )
            payload_bytes += source.numel() * source.element_size()
            with torch.no_grad():
                parameter.copy_(source.to(device="cpu", dtype=parameter.dtype))
            loaded += 1
            del source
            if loaded % 24 == 0:
                print(f"    loaded {loaded}/{len(parameters)} source parameter tensors", flush=True)
    return {
        "loaded_parameter_tensors": loaded,
        "parameter_tensor_count": len(parameters),
        "source_payload_bytes": payload_bytes,
        "load_seconds": time.perf_counter() - start,
    }


def _compare_tensors(torch: Any, actual: Any, expected: Any, *, atol: float, rtol: float) -> dict[str, Any]:
    if tuple(actual.shape) != tuple(expected.shape):
        raise ValueError(f"Tensor shape mismatch: {tuple(actual.shape)} vs {tuple(expected.shape)}")
    diff = (actual - expected).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    ref_rms = float(torch.sqrt(torch.mean(expected * expected)).item()) if expected.numel() else 0.0
    diff_rms = float(torch.sqrt(torch.mean(diff * diff)).item()) if diff.numel() else 0.0
    return {
        "shape": list(actual.shape),
        "max_absolute_error": max_abs,
        "mean_absolute_error": mean_abs,
        "relative_rms_error": diff_rms / max(ref_rms, 1e-12),
        "allclose": bool(torch.allclose(actual, expected, atol=atol, rtol=rtol)),
        "atol": atol,
        "rtol": rtol,
    }


def _extract_model_outputs(model: Any, input_ids: Any, *, max_new_tokens: int):
    """Run prefill then greedy decode using the returned KV cache explicitly."""
    import torch

    with torch.inference_mode():
        prefill_start = time.perf_counter()
        output = model(input_ids=input_ids, use_cache=True, return_dict=True)
        prefill_seconds = time.perf_counter() - prefill_start
        if not hasattr(output, "logits") or output.logits is None:
            raise RuntimeError("GPTNeoXForCausalLM did not return logits")
        past = getattr(output, "past_key_values", None)
        if past is None:
            raise RuntimeError("Model did not return past_key_values; KV-cache path is unavailable")
        prefill_logits = output.logits.detach().to(device="cpu", dtype=torch.float32).clone()
        current_logits = output.logits[:, -1, :]
        generated: list[int] = []
        decode_logits: list[Any] = []
        decode_start = time.perf_counter()
        for index in range(max_new_tokens):
            next_token = torch.argmax(current_logits, dim=-1, keepdim=True)
            generated.append(int(next_token[0, 0].item()))
            if index + 1 < max_new_tokens:
                decode_out = model(
                    input_ids=next_token,
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )
                past = getattr(decode_out, "past_key_values", None)
                if past is None:
                    raise RuntimeError("Model stopped returning past_key_values during decode")
                current_logits = decode_out.logits[:, -1, :]
                decode_logits.append(current_logits.detach().to(device="cpu", dtype=torch.float32).clone())
        decode_seconds = time.perf_counter() - decode_start
        cache_type = type(output.past_key_values).__name__
        cache_layers = len(output.past_key_values) if isinstance(output.past_key_values, (tuple, list)) else None
    if decode_logits:
        decode_logits_tensor = torch.stack([x.squeeze(0) for x in decode_logits], dim=0)
    else:
        decode_logits_tensor = torch.empty((0, prefill_logits.shape[-1]), dtype=torch.float32)
    return {
        "prefill_logits": prefill_logits,
        "decode_logits": decode_logits_tensor,
        "generated_token_ids": generated,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "kv_cache_type": cache_type,
        "kv_cache_layers": cache_layers,
    }


def _construct_model_with_default_dtype(torch: Any, factory: Any, dtype: Any):
    """Construct modules directly in dtype, avoiding a temporary FP32 model copy."""
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = factory()
    finally:
        torch.set_default_dtype(previous_dtype)
    unexpected = sorted({str(parameter.dtype) for parameter in model.parameters()} - {str(dtype)})
    if unexpected:
        raise RuntimeError(f"Model parameters were not constructed in {dtype}: {unexpected}")
    return model


def _build_hf_model(torch: Any, cfg_data: dict[str, Any], *, threads: int):
    from transformers.models.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
    from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXForCausalLM
    from .w15_6_transformers_parity import _build_hf_config

    config_data = dict(cfg_data)
    # Pythia stores input embeddings and output head as distinct tensors.
    config_data["tie_word_embeddings"] = False
    config = _build_hf_config(GPTNeoXConfig, config_data)
    config.use_cache = True
    if hasattr(config, "torch_dtype"):
        config.torch_dtype = torch.float16
    model = _construct_model_with_default_dtype(
        torch, lambda: GPTNeoXForCausalLM(config), torch.float16
    )
    model.to(device="cpu")
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    if hasattr(model.config, "tie_word_embeddings"):
        model.config.tie_word_embeddings = False
    if model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr():
        raise RuntimeError("Input and output embeddings are tied; Pythia checkpoints require distinct tensors")
    return model


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers

    family = Path(args.family).resolve()
    sources = {"step142000": Path(args.base_source).resolve(), "step143000": Path(args.target_source).resolve()}
    report_path = Path(args.report).resolve()
    for path in [family, *sources.values()]:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
    if report_path.exists() and not args.force_report:
        raise FileExistsError(f"Report exists; refusing to overwrite: {report_path}")

    cfg_data = _load_pythia_config(args.config)
    expected_layers = int(cfg_data.get("num_hidden_layers", 24))
    if expected_layers != 24:
        raise ValueError(f"This W15.8 runner expects the 24-layer Pythia-1.4B config; got {expected_layers}")
    torch.set_num_threads(max(1, min(int(args.threads), 8)))
    cpu_fp16_preflight = _cpu_fp16_kernel_preflight(torch)
    print("CPU FP16 kernel preflight:", json.dumps(cpu_fp16_preflight), flush=True)

    memory_preflight = _memory_preflight(sources["step142000"], reserve_bytes=int(args.os_reserve_mib * 1024 * 1024))
    print("RAM preflight:", json.dumps(memory_preflight, ensure_ascii=False), flush=True)
    if not memory_preflight["passed"]:
        raise MemoryError(
            "Insufficient available RAM for the bounded full-model CPU run. "
            f"Available={memory_preflight['available_physical_ram_bytes']} bytes; "
            f"required={memory_preflight['required_available_ram_bytes']} bytes. "
            "No model was allocated and no files were modified."
        )

    descriptors, family_versions = _family_manifest_descriptors(family)
    if family_versions != {"base_version": "step142000", "target_version": "step143000"}:
        raise ValueError(f"Unexpected family versions: {family_versions}")

    # Build once, populate in-place from both versions and their direct source references.
    torch.manual_seed(int(args.seed))
    print("Allocating one FP16 GPT-NeoX model instance after RAM preflight...", flush=True)
    model = _build_hf_model(torch, cfg_data, threads=int(args.threads))
    parameter_names = set(dict(model.named_parameters()))
    schema_reports = {
        version: _validate_source_schema(path, parameter_names)
        for version, path in sources.items()
    }
    missing_family = sorted(parameter_names - set(descriptors))
    if missing_family:
        raise KeyError("Family archive is missing model parameters: " + ", ".join(missing_family[:20]))
    unknown_family_extra = sorted(
        name for name in (set(descriptors) - parameter_names) if not _is_known_structural_buffer(name)
    )
    if unknown_family_extra:
        raise KeyError("Unrecognized non-parameter family tensors: " + ", ".join(unknown_family_extra[:20]))

    vocab_size = int(cfg_data["vocab_size"])
    prompt_ids_list = [int(x) for x in args.prompt_ids.split(",") if x.strip()]
    if not prompt_ids_list:
        raise ValueError("prompt_ids must contain at least one token ID")
    if any(token_id < 0 or token_id >= vocab_size for token_id in prompt_ids_list):
        raise ValueError(f"Prompt token IDs must be in [0, {vocab_size - 1}]")
    input_ids = torch.tensor([prompt_ids_list], dtype=torch.long, device="cpu")

    report: dict[str, Any] = {
        "ok": False,
        "stage": "W15.9_PERSISTENT_READER_FULL_PYTHIA_1_4B_CPU_RFS2_RUNTIME",
        "scope": "Full 24-layer GPT-NeoX forward plus greedy autoregressive decoding with KV cache; one FP16 model instance at a time",
        "device": "CPU",
        "compute_dtype": "FP16",
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "attention_backend": "eager",
        "family_archive": str(family),
        "source_checkpoints": {k: str(v) for k, v in sources.items()},
        "config": {k: cfg_data.get(k) for k in (
            "model_type", "hidden_size", "intermediate_size", "num_attention_heads",
            "num_hidden_layers", "layer_norm_eps", "rotary_emb_base", "rotary_pct",
            "hidden_act", "use_parallel_residual", "vocab_size", "max_position_embeddings",
        )},
        "cpu_fp16_kernel_preflight": cpu_fp16_preflight,
        "memory_preflight": memory_preflight,
        "source_schema": schema_reports,
        "prompt_token_ids": prompt_ids_list,
        "max_new_tokens": int(args.max_new_tokens),
        "versions": [],
        "previous_w15_8_family_load_seconds": {
            "step142000": 22.628930099999707,
            "step143000": 43.137627500000235,
            "note": "Historical measurements supplied by the user; diagnostic baseline only, not a standardized benchmark."
        },
        "limitations": [
            "token IDs are deterministic test input; tokenizer decoding is not included",
            "CPU inference only; no GPU/VRAM claim",
            "one FP16 model copy is resident; both checkpoint versions are not loaded simultaneously",
            "full 24-layer model weights are materialized in CPU FP16 RAM during execution; this is not a claim of lower live model RAM than a standard FP16 model",
            "timings are local diagnostic measurements, not a standardized benchmark",
            "family loader reuses one RFS2Reader per checkpoint version; one metadata parse per version",
        ],
    }

    report["resident_model_parameter_count"] = sum(int(parameter.numel()) for parameter in model.parameters())
    report["resident_model_parameter_bytes_fp16"] = sum(
        int(parameter.numel()) * int(parameter.element_size()) for parameter in model.parameters()
    )
    report["resident_model_parameter_mib_fp16"] = report["resident_model_parameter_bytes_fp16"] / (1024 * 1024)
    _atomic_json(report_path, report)
    start_all = time.perf_counter()
    for version, source_path in sources.items():
        print(f"\n[{version}] Loading parameters from RFS2 Family...", flush=True)
        rfs_load = _load_model_from_family(torch, model, family, version, descriptors)
        previous_load = float(report["previous_w15_8_family_load_seconds"][version])
        current_load = float(rfs_load["load_seconds"])
        rfs_load["w15_8_previous_load_seconds"] = previous_load
        rfs_load["speedup_vs_w15_8_previous_run"] = previous_load / max(current_load, 1e-12)
        print(
            f"[{version}] Family load: {current_load:.3f}s; "
            f"previous W15.8: {previous_load:.3f}s; "
            f"ratio: {rfs_load['speedup_vs_w15_8_previous_run']:.2f}x",
            flush=True,
        )
        print(f"[{version}] Running full-model prefill and KV-cache generation from RFS2...", flush=True)
        rfs_result = _extract_model_outputs(model, input_ids, max_new_tokens=int(args.max_new_tokens))

        print(f"[{version}] Replacing same model parameters from source Safetensors reference...", flush=True)
        source_load = _load_model_from_safetensors(torch, model, source_path)
        print(f"[{version}] Running independent source-model reference...", flush=True)
        ref_result = _extract_model_outputs(model, input_ids, max_new_tokens=int(args.max_new_tokens))

        prefill_cmp = _compare_tensors(
            torch, rfs_result["prefill_logits"], ref_result["prefill_logits"],
            atol=float(args.atol), rtol=float(args.rtol),
        )
        decode_cmp = _compare_tensors(
            torch, rfs_result["decode_logits"], ref_result["decode_logits"],
            atol=float(args.atol), rtol=float(args.rtol),
        )
        tokens_match = rfs_result["generated_token_ids"] == ref_result["generated_token_ids"]
        passed = prefill_cmp["allclose"] and decode_cmp["allclose"] and tokens_match
        item = {
            "version": version,
            "family_load": rfs_load,
            "source_reference_load": source_load,
            "rfs2_prefill_seconds": rfs_result["prefill_seconds"],
            "source_prefill_seconds": ref_result["prefill_seconds"],
            "rfs2_decode_seconds": rfs_result["decode_seconds"],
            "source_decode_seconds": ref_result["decode_seconds"],
            "prefill_logits_comparison": prefill_cmp,
            "kv_decode_logits_comparison": decode_cmp,
            "rfs2_generated_token_ids": rfs_result["generated_token_ids"],
            "source_generated_token_ids": ref_result["generated_token_ids"],
            "generated_tokens_match": tokens_match,
            "kv_cache_type": rfs_result["kv_cache_type"],
            "kv_cache_layers": rfs_result["kv_cache_layers"],
            "passed": passed,
        }
        report["versions"].append(item)
        report["versions_passed"] = sum(1 for entry in report["versions"] if entry["passed"])
        _atomic_json(report_path, report)
        del rfs_result, ref_result
        gc.collect()
        if not passed:
            break
        print(
            f"[{version}] {'PASS' if passed else 'FAIL'}; "
            f"prefill max_abs={prefill_cmp['max_absolute_error']:.3e}; "
            f"decode max_abs={decode_cmp['max_absolute_error']:.3e}; "
            f"tokens_match={tokens_match}",
            flush=True,
        )

    report["elapsed_seconds"] = time.perf_counter() - start_all
    report["versions_passed"] = sum(1 for item in report["versions"] if item["passed"])
    report["ok"] = report["versions_passed"] == 2 and len(report["versions"]) == 2
    del model
    gc.collect()
    _atomic_json(report_path, report)
    print("Report:", report_path, flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="W15.9 persistent-reader FP16 full Pythia-1.4B CPU runtime and KV-cache validation")
    parser.add_argument("--family", required=True)
    parser.add_argument("--base-source", required=True)
    parser.add_argument("--target-source", required=True)
    parser.add_argument("--config")
    parser.add_argument("--report", required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--prompt-ids", default="1,42,314,2718")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--os-reserve-mib", type=int, default=768)
    parser.add_argument("--force-report", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run(args)
    except Exception as exc:
        print(f"W15.8 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    print(json.dumps({
        "ok": report["ok"],
        "stage": report["stage"],
        "versions_passed": report["versions_passed"],
        "elapsed_seconds": report["elapsed_seconds"],
        "report": str(Path(args.report).resolve()),
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
