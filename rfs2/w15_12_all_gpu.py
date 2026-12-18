"""W15.12: keep all 24 GPT-NeoX transformer blocks resident on CUDA.

The input embedding and LM head remain on CPU; all 24 transformer layers and
final layer norm are resident on GPU. One FP16 model instance is used. The base
version is loaded from RFS2 Family and verified; the target version is reached
by a transactional XOR-delta update against the already resident, verified base.

This is intentionally a bounded experiment: RAM and VRAM preflights run before
large allocations, and the script refuses to allocate if the configured reserve
cannot be maintained. It compares a full 24-layer GPU prefill + greedy KV-cache
decode using one shared Transformers DynamicCache, comparing RFS2-sourced and
Safetensors-sourced weights in the same mixed CPU/CUDA model instance.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .reader import RFS2Reader
from .w15_9_persistent_reader import (
    _available_memory_bytes,
    _memory_preflight,
    _family_manifest_descriptors,
    _validate_source_schema,
    _load_model_from_family,
    _build_hf_model,
    _compare_tensors,
    _torch_dtype_map,
)
from .w15_5_gpt_neox_layer import _load_pythia_config


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _unique_tensors(module: Any) -> list[Any]:
    """Return unique parameters and buffers by storage pointer."""
    found: list[Any] = []
    seen: set[tuple[str, int, int]] = set()
    for tensor in list(module.parameters(recurse=True)) + list(module.buffers(recurse=True)):
        try:
            ptr = int(tensor.data_ptr())
        except Exception:
            ptr = id(tensor)
        key = (str(tensor.device), ptr, int(tensor.numel()))
        if key not in seen:
            seen.add(key)
            found.append(tensor)
    return found


def _module_storage_report(module: Any) -> dict[str, int]:
    params = list(module.parameters(recurse=True))
    buffers = list(module.buffers(recurse=True))
    unique = _unique_tensors(module)
    return {
        "parameter_bytes": sum(int(x.numel()) * int(x.element_size()) for x in params),
        "buffer_bytes": sum(int(x.numel()) * int(x.element_size()) for x in buffers),
        "unique_parameter_buffer_bytes": sum(int(x.numel()) * int(x.element_size()) for x in unique),
        "parameter_tensor_count": len(params),
        "buffer_tensor_count": len(buffers),
    }


def _required_vram_bytes(
    resident_module_bytes: int,
    workspace_bytes: int,
    reserve_bytes: int,
) -> int:
    if min(resident_module_bytes, workspace_bytes, reserve_bytes) < 0:
        raise ValueError("VRAM sizes must be non-negative")
    return int(resident_module_bytes) + int(workspace_bytes) + int(reserve_bytes)


def _vram_preflight(
    torch: Any,
    model: Any,
    *,
    workspace_mib: int,
    reserve_mib: int,
) -> dict[str, Any]:
    if workspace_mib < 0 or reserve_mib < 0:
        raise ValueError("Workspace and reserve must be non-negative")
    device = torch.device("cuda:0")
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    layer_report = _module_storage_report(model.gpt_neox.layers)
    norm_report = _module_storage_report(model.gpt_neox.final_layer_norm)
    rotary_report = _module_storage_report(model.gpt_neox.rotary_emb)
    resident_bytes = (
        int(layer_report["unique_parameter_buffer_bytes"])
        + int(norm_report["unique_parameter_buffer_bytes"])
        + int(rotary_report["unique_parameter_buffer_bytes"])
    )
    workspace_bytes = int(workspace_mib) * 1024 * 1024
    reserve_bytes = int(reserve_mib) * 1024 * 1024
    required_bytes = _required_vram_bytes(resident_bytes, workspace_bytes, reserve_bytes)
    return {
        "device_name": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "total_vram_bytes": int(total_bytes),
        "free_vram_bytes_before_allocation": int(free_bytes),
        "transformer_layers": len(model.gpt_neox.layers),
        "layer_stack_storage": layer_report,
        "final_layer_norm_storage": norm_report,
        "root_rotary_embedding_storage": rotary_report,
        "estimated_resident_gpu_bytes": resident_bytes,
        "activation_workspace_allowance_bytes": workspace_bytes,
        "reserve_bytes": reserve_bytes,
        "required_free_vram_bytes": required_bytes,
        "estimated_margin_bytes": int(free_bytes) - required_bytes,
        "passed": int(free_bytes) >= required_bytes,
        "embedding_device_before_allocation": str(model.gpt_neox.embed_in.weight.device),
        "lm_head_device_before_allocation": str(model.embed_out.weight.device),
    }


def _move_transformer_stack(model: Any, device: Any, *, progress: bool = True) -> float:
    """Move all 24 blocks plus final norm; embeddings/head are intentionally CPU."""
    import torch

    started = time.perf_counter()
    layers = model.gpt_neox.layers
    if len(layers) != 24:
        raise ValueError(f"Expected 24 GPT-NeoX layers, got {len(layers)}")
    for index, layer in enumerate(layers):
        layer.to(device=device, dtype=torch.float16)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if progress and ((index + 1) % 4 == 0 or index + 1 == len(layers)):
            print(f"    transformer layers on {device}: {index + 1}/24", flush=True)
    model.gpt_neox.final_layer_norm.to(device=device, dtype=torch.float16)
    # Root RoPE module is used by GPTNeoXModel.forward; preserve its FP32 inv_freq.
    model.gpt_neox.rotary_emb.to(device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - started


def _make_mask_for_layer(
    torch: Any,
    layer: Any,
    batch: int,
    query_length: int,
    past_length: int,
    device: Any,
):
    attention = getattr(layer, "attention", None)
    if attention is not None and hasattr(attention, "bias"):
        return None
    key_length = past_length + query_length
    q_positions = torch.arange(past_length, key_length, device=device).unsqueeze(1)
    k_positions = torch.arange(key_length, device=device).unsqueeze(0)
    allowed = k_positions <= q_positions
    mask = torch.zeros((batch, 1, query_length, key_length), dtype=torch.float32, device=device)
    return mask.masked_fill(~allowed[None, None, :, :], torch.finfo(mask.dtype).min)


def _get_or_create_shared_kv_cache(
    past_key_values: Any | None,
    past_length: int,
    dynamic_cache_cls: Any,
) -> Any:
    """Create/reuse one Transformers Cache shared by all GPT-NeoX layers.

    GPT-NeoX 4.46.3 passes the same DynamicCache instance to every layer. Each
    attention block updates its own slot using layer_idx. A list of per-layer
    ``None`` values is NOT a valid cache: it silently disables KV reuse.
    """
    if int(past_length) < 0:
        raise ValueError("past_length must be non-negative")
    cache = dynamic_cache_cls() if past_key_values is None else past_key_values
    if not isinstance(cache, dynamic_cache_cls):
        raise TypeError(
            "W15.12 requires one shared Transformers DynamicCache object; "
            f"got {type(cache).__name__}"
        )
    if not callable(getattr(cache, "update", None)) or not callable(getattr(cache, "get_seq_length", None)):
        raise TypeError("DynamicCache must expose update() and get_seq_length()")
    actual_length = int(cache.get_seq_length())
    if actual_length != int(past_length):
        raise ValueError(
            f"KV cache sequence length mismatch: cache={actual_length}, expected={past_length}"
        )
    return cache


def _kv_cache_population_report(torch: Any, cache: Any, *, layer_count: int, expected_seq_len: int) -> dict[str, Any]:
    """Verify every layer populated the shared cache with the expected length."""
    keys = getattr(cache, "key_cache", None)
    values = getattr(cache, "value_cache", None)
    if not isinstance(keys, (list, tuple)) or not isinstance(values, (list, tuple)):
        raise RuntimeError("Transformers DynamicCache does not expose per-layer key/value cache lists")
    if len(keys) < layer_count or len(values) < layer_count:
        raise RuntimeError(
            f"KV cache has only {min(len(keys), len(values))}/{layer_count} layer slots"
        )
    layer_lengths: list[int] = []
    for index in range(layer_count):
        key, value = keys[index], values[index]
        if not torch.is_tensor(key) or not torch.is_tensor(value):
            raise RuntimeError(f"KV cache layer {index} was not populated")
        if key.numel() == 0 or value.numel() == 0:
            raise RuntimeError(f"KV cache layer {index} is empty")
        if key.device.type != "cuda" or value.device.type != "cuda":
            raise RuntimeError(f"KV cache layer {index} is not resident on CUDA")
        if key.shape[-2] != expected_seq_len or value.shape[-2] != expected_seq_len:
            raise RuntimeError(
                f"KV cache layer {index} length mismatch: key={key.shape[-2]}, "
                f"value={value.shape[-2]}, expected={expected_seq_len}"
            )
        layer_lengths.append(int(key.shape[-2]))
    return {
        "cache_type": type(cache).__name__,
        "populated_layers": len(layer_lengths),
        "expected_layers": int(layer_count),
        "all_layers_populated": len(layer_lengths) == int(layer_count),
        "layer_sequence_lengths": layer_lengths,
        "sequence_length": int(expected_seq_len),
        "cache_device": "cuda:0",
    }


def _run_gpu_block_stack_step(
    torch: Any,
    model: Any,
    input_ids_cpu: Any,
    *,
    past_key_values: Any | None,
    past_length: int,
) -> tuple[Any, Any, dict[str, Any]]:
    """Use the official GPTNeoXModel.forward with a shared DynamicCache.

    Input embeddings are produced on CPU, moved to CUDA, and then passed into
    the Hugging Face GPTNeoXModel. This keeps the embedding table on CPU while
    using the upstream 24-layer control flow, causal mask, RoPE and cache logic.
    """
    import inspect
    from transformers.cache_utils import DynamicCache

    device = torch.device("cuda:0")
    if input_ids_cpu.device.type != "cpu":
        input_ids_cpu = input_ids_cpu.to("cpu")
    if model.gpt_neox.embed_in.weight.device.type != "cpu":
        raise RuntimeError("W15.12 expects input embeddings to remain on CPU")
    if model.embed_out.weight.device.type != "cpu":
        raise RuntimeError("W15.12 expects LM head to remain on CPU")
    if any(next(layer.parameters()).device.type != "cuda" for layer in model.gpt_neox.layers):
        raise RuntimeError("All 24 transformer layers must be resident on CUDA before execution")
    if model.gpt_neox.final_layer_norm.weight.device.type != "cuda":
        raise RuntimeError("Final LayerNorm must be resident on CUDA")
    rotary_buffers = list(model.gpt_neox.rotary_emb.buffers())
    if any(buffer.device.type != "cuda" for buffer in rotary_buffers):
        raise RuntimeError("Root RoPE buffers must be resident on CUDA")

    batch, seq_len = input_ids_cpu.shape
    cache = _get_or_create_shared_kv_cache(past_key_values, past_length, DynamicCache)
    with torch.inference_mode():
        embedded_cpu = model.gpt_neox.embed_in(input_ids_cpu)
        hidden_cuda = embedded_cpu.to(device=device, dtype=torch.float16, non_blocking=False)
        model_forward_signature = str(inspect.signature(model.gpt_neox.forward))
        outputs = model.gpt_neox(
            inputs_embeds=hidden_cuda,
            past_key_values=cache,
            use_cache=True,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        if outputs.past_key_values is not cache:
            raise RuntimeError("GPTNeoXModel.forward did not return the same shared DynamicCache")
        hidden = outputs.last_hidden_state
        cache_report = _kv_cache_population_report(
            torch, cache, layer_count=len(model.gpt_neox.layers),
            expected_seq_len=past_length + seq_len,
        )
        hidden_cpu = hidden.to(device="cpu", dtype=torch.float16, non_blocking=False)
        logits = model.embed_out(hidden_cpu)
        return logits, cache, {
            "layer_count": len(model.gpt_neox.layers),
            "kv_cache_layers": cache_report["populated_layers"],
            "kv_cache_type": type(cache).__name__,
            "kv_cache_verified": cache_report["all_layers_populated"],
            "kv_cache_report": cache_report,
            "forward_signature": model_forward_signature,
            "embedding_device": "cpu",
            "transformer_layers_device": "cuda:0",
            "final_layer_norm_device": "cuda:0",
            "root_rotary_embedding_device": "cuda:0",
            "lm_head_device": "cpu",
            "past_length": past_length,
            "input_length": seq_len,
        }

def _gpu_prefill_and_greedy_decode(
    torch: Any,
    model: Any,
    input_ids: Any,
    *,
    max_new_tokens: int,
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    with torch.inference_mode():
        torch.cuda.synchronize(device)
        prefill_start = time.perf_counter()
        prefill_logits, past, api = _run_gpu_block_stack_step(
            torch, model, input_ids, past_key_values=None, past_length=0,
        )
        torch.cuda.synchronize(device)
        prefill_seconds = time.perf_counter() - prefill_start
        prefill_logits_cpu = prefill_logits.detach().to(device="cpu", dtype=torch.float32).clone()
        current_logits = prefill_logits[:, -1, :]
        generated: list[int] = []
        decode_logits: list[Any] = []
        decode_start = time.perf_counter()
        past_length = int(input_ids.shape[1])
        for index in range(max_new_tokens):
            next_token = torch.argmax(current_logits, dim=-1, keepdim=True).to(device="cpu")
            generated.append(int(next_token[0, 0].item()))
            if index + 1 < max_new_tokens:
                decode_out, past, decode_api = _run_gpu_block_stack_step(
                    torch, model, next_token, past_key_values=past, past_length=past_length,
                )
                api = decode_api
                current_logits = decode_out[:, -1, :]
                decode_logits.append(current_logits.detach().to(device="cpu", dtype=torch.float32).clone())
                past_length += 1
        torch.cuda.synchronize(device)
        decode_seconds = time.perf_counter() - decode_start
    if decode_logits:
        decode_logits_tensor = torch.stack(decode_logits, dim=0)
    else:
        decode_logits_tensor = torch.empty((0, prefill_logits_cpu.shape[-1]), dtype=torch.float32)
    return {
        "prefill_logits": prefill_logits_cpu,
        "decode_logits": decode_logits_tensor,
        "generated_token_ids": generated,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "kv_cache_type": api["kv_cache_type"],
        "kv_cache_layers": api["kv_cache_layers"],
        "kv_cache_verified": api["kv_cache_verified"],
        "kv_cache_report": api["kv_cache_report"],
        "device_layout": {
            "all_transformer_layers": "cuda:0",
            "final_layer_norm": "cuda:0",
            "root_rotary_embedding": "cuda:0",
            "input_embeddings": "cpu",
            "lm_head": "cpu",
        },
    }


def _load_safetensors_into_mixed_model(
    torch: Any, model: Any, source_path: Path, *, progress_every: int = 48
) -> dict[str, Any]:
    """Load a direct Safetensors reference into the same mixed CPU/CUDA model."""
    from safetensors import safe_open

    parameters = dict(model.named_parameters())
    loaded = 0
    payload_bytes = 0
    cuda_payload_bytes = 0
    started = time.perf_counter()
    with safe_open(str(source_path), framework="pt", device="cpu") as sf:
        source_names = set(sf.keys())
        missing = sorted(set(parameters) - source_names)
        if missing:
            raise KeyError("Source checkpoint is missing parameters: " + ", ".join(missing[:20]))
        for name, parameter in parameters.items():
            source = sf.get_tensor(name)
            if tuple(source.shape) != tuple(parameter.shape):
                raise ValueError(f"Source/model shape mismatch for {name}")
            if source.dtype != torch.float16:
                raise ValueError(f"Expected FP16 source tensor for {name}; got {source.dtype}")
            raw_bytes = int(source.numel()) * int(source.element_size())
            payload_bytes += raw_bytes
            if parameter.device.type == "cuda":
                cuda_payload_bytes += raw_bytes
            with torch.no_grad():
                parameter.copy_(source.to(device=parameter.device, dtype=parameter.dtype, non_blocking=False))
            loaded += 1
            del source
            if progress_every and loaded % progress_every == 0:
                print(f"    source-loaded {loaded}/{len(parameters)} tensors", flush=True)
    return {
        "loaded_parameter_tensors": loaded,
        "parameter_tensor_count": len(parameters),
        "source_payload_bytes": payload_bytes,
        "bytes_copied_to_cuda_parameters": cuda_payload_bytes,
        "model_instance_count": 1,
        "load_seconds": time.perf_counter() - started,
        "parameter_devices": sorted({str(parameter.device) for parameter in parameters.values()}),
    }


def _transition_to_target_on_mixed_device(
    torch: Any,
    model: Any,
    archive_path: Path,
    descriptors: dict[str, dict[str, Any]],
    *,
    expected_base_version: str = "step142000",
    target_version: str = "step143000",
    progress_every: int = 48,
) -> dict[str, Any]:
    """Apply XOR deltas to a verified resident base, supporting CPU and CUDA params.

    The current base tensor is copied to a bounded CPU staging buffer only for
    the individual tensor. No base archive chunks are read during this transition.
    A tensor is mutated only after base, delta and reconstructed-target hashes pass.
    """
    import torch as torch_module

    started = time.perf_counter()
    params = dict(model.named_parameters())
    dtype_map = _torch_dtype_map(torch)
    loaded = 0
    delta_bytes_read = 0
    delta_chunks_read = 0
    max_temp = 0
    with RFS2Reader(archive_path) as reader:
        meta = reader.manifest.get("model", {})
        if meta.get("family_format") != "RFS2-FAMILY-XOR":
            raise ValueError("Input is not an RFS2 Family XOR archive")
        if meta.get("delta_encoding") != "bytewise_xor":
            raise ValueError("Unsupported family delta encoding")
        if meta.get("base_version") != expected_base_version or meta.get("target_version") != target_version:
            raise ValueError("Family version labels do not match requested transition")
        pairs = meta.get("tensor_pairs")
        if not isinstance(pairs, list):
            raise ValueError("Family archive is missing tensor_pairs")
        pair_map = {item.get("logical_name"): item for item in pairs}
        if len(pair_map) != len(pairs):
            raise ValueError("Family archive has duplicate logical tensor names")
        missing = sorted(set(params) - set(pair_map))
        if missing:
            raise KeyError("Family archive is missing parameters: " + ", ".join(missing[:20]))

        for name, parameter in params.items():
            pair = pair_map[name]
            descriptor = descriptors[name]
            dtype_name = str(pair.get("dtype", "")).upper()
            if dtype_name not in dtype_map:
                raise ValueError(f"Unsupported family dtype {dtype_name} for {name}")
            if dtype_name != "F16":
                raise ValueError(f"W15.12 expects F16 model parameters; {name} has {dtype_name}")
            if list(parameter.shape) != list(pair.get("shape", [])):
                raise ValueError(f"Shape mismatch for {name}")
            expected_nbytes = int(parameter.numel()) * torch.empty((), dtype=dtype_map[dtype_name]).element_size()
            if expected_nbytes != int(pair.get("nbytes", -1)) or expected_nbytes != int(descriptor["nbytes"]):
                raise ValueError(f"Byte-size mismatch for {name}")
            if not parameter.is_contiguous():
                raise ValueError(f"Non-contiguous resident parameter: {name}")

            # CPU parameters can be viewed without a copy; CUDA parameters need
            # one bounded per-tensor staging copy to CPU for bytewise XOR/hash.
            if parameter.device.type == "cpu":
                base_cpu = parameter.detach().contiguous()
            else:
                base_cpu = parameter.detach().to(device="cpu", copy=True).contiguous()
            base_u8 = base_cpu.view(torch_module.uint8).numpy().reshape(-1)
            base_digest = hashlib.sha256(memoryview(base_u8)).hexdigest()
            if base_digest != pair.get("base_sha256"):
                raise ValueError(f"Resident base SHA-256 mismatch for {name}; refusing XOR transition")

            target_raw = bytearray(memoryview(base_u8))
            target_view = np.frombuffer(target_raw, dtype=np.uint8)
            delta_digest = hashlib.sha256()
            target_digest = hashlib.sha256()
            offset = 0
            delta_name = pair.get("delta_tensor")
            if not isinstance(delta_name, str) or delta_name not in reader.tensors:
                raise ValueError(f"Missing delta tensor for {name}")
            for block in reader.iter_tensor_chunks(delta_name):
                next_offset = offset + len(block)
                if next_offset > expected_nbytes:
                    raise ValueError(f"Delta exceeds tensor size for {name}")
                delta_digest.update(block)
                delta_array = np.frombuffer(block, dtype=np.uint8)
                np.bitwise_xor(base_u8[offset:next_offset], delta_array, out=target_view[offset:next_offset])
                target_digest.update(memoryview(target_view[offset:next_offset]))
                offset = next_offset
                delta_bytes_read += len(block)
                delta_chunks_read += 1
            if offset != expected_nbytes:
                raise ValueError(f"Incomplete delta for {name}: {offset} != {expected_nbytes}")
            if delta_digest.hexdigest() != pair.get("delta_sha256"):
                raise ValueError(f"Delta SHA-256 mismatch for {name}")
            if target_digest.hexdigest() != pair.get("target_sha256"):
                raise ValueError(f"Target SHA-256 mismatch after XOR for {name}")

            reconstructed = torch.frombuffer(target_raw, dtype=dtype_map[dtype_name]).reshape(parameter.shape)
            with torch.no_grad():
                parameter.copy_(reconstructed.to(device=parameter.device, dtype=parameter.dtype, non_blocking=False))
            loaded += 1
            staging_bytes = expected_nbytes * (2 if parameter.device.type == "cuda" else 1)
            max_temp = max(max_temp, staging_bytes)
            del reconstructed, target_raw, target_view, base_u8, base_cpu
            if progress_every and loaded % progress_every == 0:
                print(f"    delta transitioned {loaded}/{len(params)} tensors", flush=True)

    return {
        "loaded_parameter_tensors": loaded,
        "parameter_tensor_count": len(params),
        "delta_bytes_read": delta_bytes_read,
        "delta_chunks_read": delta_chunks_read,
        "base_archive_chunks_read": 0,
        "base_reused_from_resident_model": True,
        "resident_base_sha256_verified_per_tensor": True,
        "target_sha256_verified_per_tensor": True,
        "transactional_per_tensor_copy": True,
        "max_temporary_staging_bytes_for_one_parameter": max_temp,
        "archive_reader_open_count": 1,
        "metadata_parse_count": 1,
        "parameter_devices": sorted({str(p.device) for p in params.values()}),
        "load_seconds": time.perf_counter() - started,
    }


def _compare_outputs(torch: Any, actual: dict[str, Any], expected: dict[str, Any], *, atol: float, rtol: float):
    prefill = _compare_tensors(
        torch, actual["prefill_logits"], expected["prefill_logits"], atol=atol, rtol=rtol
    )
    decode = _compare_tensors(
        torch, actual["decode_logits"], expected["decode_logits"], atol=atol, rtol=rtol
    )
    tokens_match = actual["generated_token_ids"] == expected["generated_token_ids"]
    return {
        "prefill_logits": prefill,
        "kv_decode_logits": decode,
        "generated_token_ids_match": tokens_match,
        "rfs2_generated_token_ids": actual["generated_token_ids"],
        "source_generated_token_ids": expected["generated_token_ids"],
        "all_passed": bool(prefill["allclose"] and decode["allclose"] and tokens_match),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers

    family = Path(args.family).resolve()
    sources = {
        "step142000": Path(args.base_source).resolve(),
        "step143000": Path(args.target_source).resolve(),
    }
    report_path = Path(args.report).resolve()
    for path in [family, *sources.values()]:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
    if report_path.exists() and not args.force_report:
        raise FileExistsError(f"Report exists; refusing to overwrite: {report_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no GPU allocations were attempted")

    cfg_data = _load_pythia_config(args.config)
    if int(cfg_data.get("num_hidden_layers", 24)) != 24:
        raise ValueError("W15.12 is specifically designed for the 24-layer Pythia-1.4B model")
    torch.set_num_threads(max(1, min(int(args.threads), 8)))

    ram_preflight = _memory_preflight(
        sources["step142000"], reserve_bytes=int(args.ram_reserve_mib) * 1024 * 1024
    )
    print("RAM preflight:", json.dumps(ram_preflight, ensure_ascii=False), flush=True)
    if not ram_preflight["passed"]:
        raise MemoryError("Insufficient system RAM; no model was allocated")

    descriptors, family_versions = _family_manifest_descriptors(family)
    if family_versions != {"base_version": "step142000", "target_version": "step143000"}:
        raise ValueError(f"Unexpected family versions: {family_versions}")

    torch.manual_seed(int(args.seed))
    model = _build_hf_model(torch, cfg_data, threads=int(args.threads))
    model.eval()
    params = dict(model.named_parameters())
    schema_reports = {
        version: _validate_source_schema(path, set(params))
        for version, path in sources.items()
    }
    missing_family = sorted(set(params) - set(descriptors))
    if missing_family:
        raise KeyError("Family archive is missing model parameters: " + ", ".join(missing_family[:20]))

    gpu_preflight = _vram_preflight(
        torch, model,
        workspace_mib=int(args.workspace_mib),
        reserve_mib=int(args.gpu_reserve_mib),
    )
    print("GPU preflight:", json.dumps(gpu_preflight, ensure_ascii=False), flush=True)

    report: dict[str, Any] = {
        "ok": False,
        "stage": "W15.12_ALL_24_GPT_NEOX_LAYERS_RESIDENT_CUDA",
        "scope": "All 24 GPT-NeoX transformer layers, final layer norm and root RoPE module are resident on CUDA; input embedding and LM head remain CPU; full prefill and greedy KV-cache decode; one FP16 model instance",
        "device": "CUDA",
        "compute_dtype": "FP16",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "attention_backend": "eager",
        "family_archive": str(family),
        "source_checkpoints": {k: str(v) for k, v in sources.items()},
        "config": {k: cfg_data.get(k) for k in (
            "model_type", "hidden_size", "intermediate_size", "num_attention_heads",
            "num_hidden_layers", "layer_norm_eps", "rotary_emb_base", "rotary_pct",
            "hidden_act", "use_parallel_residual", "vocab_size", "max_position_embeddings",
        )},
        "ram_preflight": ram_preflight,
        "gpu_preflight": gpu_preflight,
        "source_schema": schema_reports,
        "prompt_token_ids": [int(x) for x in args.prompt_ids.split(",") if x.strip()],
        "max_new_tokens": int(args.max_new_tokens),
        "versions": [],
        "limitations": [
            "all 24 transformer blocks and final layer norm are on CUDA; input embeddings and LM head remain on CPU",
            "one FP16 model version is resident at a time",
            "this does not place the complete model, including embeddings and LM head, on GPU",
            "CPU Safetensors is the independent weight-source reference path executed through the same CUDA model instance",
            "KV cache uses one Transformers DynamicCache shared across all 24 GPT-NeoX layers and is checked per layer",
            "timings are local diagnostic measurements, not a standardized benchmark",
        ],
    }
    _atomic_json(report_path, report)
    if not gpu_preflight["passed"]:
        report["failure_reason"] = "Insufficient free VRAM; no CUDA layer was allocated."
        _atomic_json(report_path, report)
        raise MemoryError(
            "Insufficient free VRAM for all 24 transformer layers with configured workspace/reserve; "
            "no CUDA layers were allocated"
        )

    prompt_ids = [int(x.strip()) for x in args.prompt_ids.split(",") if x.strip()]
    vocab_size = int(cfg_data["vocab_size"])
    if not prompt_ids or any(x < 0 or x >= vocab_size for x in prompt_ids):
        raise ValueError("prompt_token_ids must be non-empty and within model vocabulary")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cpu")

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    all_started = time.perf_counter()
    try:
        # Load the RFS2 base into one CPU model instance, then keep the entire
        # transformer stack resident on CUDA for both version comparisons.
        print("[step142000] Loading verified RFS2 base parameters...", flush=True)
        family_base_load = _load_model_from_family(
            torch, model, family, "step142000", descriptors, progress_every=int(args.progress_every)
        )

        print("[GPU] Moving all 24 transformer layers to CUDA...", flush=True)
        gpu_transfer_base_seconds = _move_transformer_stack(model, device, progress=True)
        torch.cuda.reset_peak_memory_stats(device)
        print("[step142000] Running all 24 RFS2 layers on CUDA...", flush=True)
        base_rfs_gpu = _gpu_prefill_and_greedy_decode(
            torch, model, input_ids, max_new_tokens=int(args.max_new_tokens),
        )
        torch.cuda.synchronize(device)
        print("[step142000] Loading independent Safetensors weights into the same CUDA model...", flush=True)
        source_base_load = _load_safetensors_into_mixed_model(
            torch, model, sources["step142000"], progress_every=int(args.progress_every)
        )
        torch.cuda.synchronize(device)
        base_source_gpu = _gpu_prefill_and_greedy_decode(
            torch, model, input_ids, max_new_tokens=int(args.max_new_tokens),
        )
        base_comparison = _compare_outputs(
            torch, base_rfs_gpu, base_source_gpu, atol=float(args.atol), rtol=float(args.rtol)
        )
        base_peak_allocated = int(torch.cuda.max_memory_allocated(device))
        base_peak_reserved = int(torch.cuda.max_memory_reserved(device))
        base_item = {
            "version": "step142000",
            "family_load": family_base_load,
            "source_reference_load": source_base_load,
            "gpu_layer_transfer_seconds": gpu_transfer_base_seconds,
            "rfs2_gpu_prefill_seconds": base_rfs_gpu["prefill_seconds"],
            "source_gpu_prefill_seconds": base_source_gpu["prefill_seconds"],
            "rfs2_gpu_decode_seconds": base_rfs_gpu["decode_seconds"],
            "source_gpu_decode_seconds": base_source_gpu["decode_seconds"],
            "comparison": base_comparison,
            "gpu_device_layout": base_rfs_gpu["device_layout"],
            "kv_cache_layers": base_rfs_gpu["kv_cache_layers"],
            "kv_cache_type": base_rfs_gpu["kv_cache_type"],
            "kv_cache_verified": base_rfs_gpu["kv_cache_verified"],
            "kv_cache_report": base_rfs_gpu["kv_cache_report"],
            "cuda_peak_allocated_bytes": base_peak_allocated,
            "cuda_peak_reserved_bytes": base_peak_reserved,
            "passed": base_comparison["all_passed"],
        }
        report["versions"].append(base_item)
        _atomic_json(report_path, report)
        del base_rfs_gpu, base_source_gpu
        gc.collect()
        torch.cuda.empty_cache()
        if not base_item["passed"]:
            raise AssertionError("Full 24-layer CUDA RFS2 output did not match direct Safetensors weights")

        # The source-loaded base remains on CUDA and is bitwise identical to
        # the family base. Apply only XOR delta chunks; do not reread base chunks.
        print("[step143000] Applying XOR deltas to the already resident 24-layer CUDA base...", flush=True)
        delta_transition = _transition_to_target_on_mixed_device(
            torch, model, family, descriptors, progress_every=int(args.progress_every)
        )
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        print("[step143000] Running all 24 target layers on CUDA...", flush=True)
        target_rfs_gpu = _gpu_prefill_and_greedy_decode(
            torch, model, input_ids, max_new_tokens=int(args.max_new_tokens),
        )
        torch.cuda.synchronize(device)
        print("[step143000] Loading independent target Safetensors weights into the same CUDA model...", flush=True)
        source_target_load = _load_safetensors_into_mixed_model(
            torch, model, sources["step143000"], progress_every=int(args.progress_every)
        )
        torch.cuda.synchronize(device)
        target_source_gpu = _gpu_prefill_and_greedy_decode(
            torch, model, input_ids, max_new_tokens=int(args.max_new_tokens),
        )
        target_comparison = _compare_outputs(
            torch, target_rfs_gpu, target_source_gpu, atol=float(args.atol), rtol=float(args.rtol)
        )
        target_peak_allocated = int(torch.cuda.max_memory_allocated(device))
        target_peak_reserved = int(torch.cuda.max_memory_reserved(device))
        target_item = {
            "version": "step143000",
            "delta_transition": delta_transition,
            "source_reference_load": source_target_load,
            "rfs2_gpu_prefill_seconds": target_rfs_gpu["prefill_seconds"],
            "source_gpu_prefill_seconds": target_source_gpu["prefill_seconds"],
            "rfs2_gpu_decode_seconds": target_rfs_gpu["decode_seconds"],
            "source_gpu_decode_seconds": target_source_gpu["decode_seconds"],
            "comparison": target_comparison,
            "gpu_device_layout": target_rfs_gpu["device_layout"],
            "kv_cache_layers": target_rfs_gpu["kv_cache_layers"],
            "kv_cache_type": target_rfs_gpu["kv_cache_type"],
            "kv_cache_verified": target_rfs_gpu["kv_cache_verified"],
            "kv_cache_report": target_rfs_gpu["kv_cache_report"],
            "cuda_peak_allocated_bytes": target_peak_allocated,
            "cuda_peak_reserved_bytes": target_peak_reserved,
            "passed": target_comparison["all_passed"],
        }
        report["versions"].append(target_item)
        del target_rfs_gpu, target_source_gpu
        gc.collect()

        report["all_24_layers_loaded_to_cuda"] = True
        report["gpu_resident_layer_count"] = 24
        report["gpu_resident_final_layer_norm"] = True
        report["gpu_resident_root_rotary_embedding"] = True
        report["input_embedding_device"] = "cpu"
        report["lm_head_device"] = "cpu"
        report["max_cuda_peak_allocated_bytes"] = max(base_peak_allocated, target_peak_allocated)
        report["max_cuda_peak_reserved_bytes"] = max(base_peak_reserved, target_peak_reserved)
        report["versions_passed"] = sum(1 for item in report["versions"] if item["passed"])
        report["elapsed_seconds"] = time.perf_counter() - all_started
        report["ok"] = report["versions_passed"] == 2 and len(report["versions"]) == 2
        _atomic_json(report_path, report)
        return report
    finally:
        # Ensure no layers remain resident on GPU after the test, even on failure.
        try:
            for layer in model.gpt_neox.layers:
                if any(parameter.device.type == "cuda" for parameter in layer.parameters()):
                    layer.to(device="cpu")
            if any(parameter.device.type == "cuda" for parameter in model.gpt_neox.final_layer_norm.parameters()):
                model.gpt_neox.final_layer_norm.to(device="cpu")
            if any(buffer.device.type == "cuda" for buffer in model.gpt_neox.rotary_emb.buffers()):
                model.gpt_neox.rotary_emb.to(device="cpu")
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()
        if report_path.exists():
            report["elapsed_seconds"] = time.perf_counter() - all_started
            _atomic_json(report_path, report)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="W15.12: load all 24 Pythia transformer layers to CUDA and compare full generation")
    parser.add_argument("--family", required=True)
    parser.add_argument("--base-source", required=True)
    parser.add_argument("--target-source", required=True)
    parser.add_argument("--config")
    parser.add_argument("--report", required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--prompt-ids", default="1,42,314,2718")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--ram-reserve-mib", type=int, default=768)
    parser.add_argument("--workspace-mib", type=int, default=128)
    parser.add_argument("--gpu-reserve-mib", type=int, default=384)
    parser.add_argument("--progress-every", type=int, default=48)
    parser.add_argument("--force-report", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run(args)
    except Exception as exc:
        print(f"W15.12 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    print(json.dumps({
        "ok": report.get("ok", False),
        "stage": report.get("stage", "W15.12_ALL_24_GPT_NEOX_LAYERS_RESIDENT_CUDA"),
        "versions_passed": report.get("versions_passed", 0),
        "gpu_resident_layer_count": report.get("gpu_resident_layer_count", 0),
        "gpu_resident_root_rotary_embedding": report.get("gpu_resident_root_rotary_embedding", False),
        "max_cuda_peak_allocated_bytes": report.get("max_cuda_peak_allocated_bytes"),
        "max_cuda_peak_reserved_bytes": report.get("max_cuda_peak_reserved_bytes"),
        "report": str(Path(args.report).resolve()),
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if report.get("ok", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
