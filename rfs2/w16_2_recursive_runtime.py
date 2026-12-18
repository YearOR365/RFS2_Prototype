"""W16.2: integrate the W16.1 Recursive Family Graph with the verified W15.12 GPT-NeoX runtime.

This runner deliberately reuses the already validated W15.12 execution path. The
new work is the weight source and version transition: both are read from one
persistent RFS Recursive Family reader, keeping its graph resolver and bounded
leaf cache alive across the base -> target switch.

Scope is intentionally identical to W15.12: one FP16 Pythia-1.4B instance;
24 transformer blocks, final LayerNorm and root RoPE on CUDA; input embedding
and LM head on CPU; full prefill and greedy KV-cache decode. It does NOT claim
that the whole model including embeddings/head resides on GPU.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from .recursive_family import RFSRecursiveFamilyReader
from .w15_12_all_gpu import (
    _atomic_json,
    _build_hf_model,
    _compare_outputs,
    _gpu_prefill_and_greedy_decode,
    _load_safetensors_into_mixed_model,
    _move_transformer_stack,
    _vram_preflight,
)
from .w15_5_gpt_neox_layer import _load_pythia_config
from .w15_9_persistent_reader import (
    _memory_preflight,
    _torch_dtype_map,
    _validate_source_schema,
)


def _stats_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {key: int(after.get(key, 0) - before.get(key, 0)) for key in after}


def _load_model_from_recursive_graph(
    torch: Any,
    model: Any,
    reader: RFSRecursiveFamilyReader,
    version: str,
    *,
    progress_every: int = 24,
) -> dict[str, Any]:
    """Load named parameters one tensor at a time through the recursive graph.

    read_tensor() verifies each complete logical tensor SHA-256. The persistent
    reader is supplied by the caller so leaf-cache contents survive version
    changes. The model may be mixed CPU/CUDA, matching W15.12.
    """
    params = dict(model.named_parameters())
    archive_tensors = reader.tensors
    missing = sorted(set(params) - set(archive_tensors))
    if missing:
        raise KeyError("Recursive Family graph is missing model parameters: " + ", ".join(missing[:20]))

    dtype_map = _torch_dtype_map(torch)
    loaded = 0
    payload_bytes = 0
    started = time.perf_counter()
    stats_before = dict(reader.stats)

    for name, parameter in params.items():
        descriptor = reader.get_tensor_descriptor(name)
        dtype_name = str(descriptor["dtype"]).upper()
        if dtype_name not in dtype_map:
            raise ValueError(f"Unsupported graph dtype {dtype_name} for parameter {name}")
        if list(parameter.shape) != list(descriptor["shape"]):
            raise ValueError(
                f"Graph/model shape mismatch for {name}: model={list(parameter.shape)}, "
                f"graph={descriptor['shape']}"
            )
        expected_dtype = dtype_map[dtype_name]
        if parameter.dtype != expected_dtype:
            raise ValueError(
                f"Graph/model dtype mismatch for {name}: model={parameter.dtype}, graph={dtype_name}"
            )

        array = reader.read_tensor(version, name)
        if not isinstance(array, np.ndarray):
            raise TypeError(f"Recursive graph returned a non-NumPy tensor for {name}")
        if list(array.shape) != list(parameter.shape):
            raise ValueError(f"Decoded graph shape mismatch for {name}")
        # read_tensor returns an owned, contiguous NumPy array and verifies its
        # SHA-256 before this copy. Parameters on CUDA receive a bounded per-
        # tensor CPU staging allocation; no checkpoint-wide staging is used.
        source = torch.from_numpy(np.ascontiguousarray(array))
        with torch.no_grad():
            parameter.copy_(source.to(device=parameter.device, dtype=parameter.dtype, non_blocking=False))
        payload_bytes += int(array.nbytes)
        loaded += 1
        del source, array
        if progress_every and (loaded % progress_every == 0 or loaded == len(params)):
            print(
                f"    graph-loaded {loaded}/{len(params)} parameter tensors "
                f"for {version}", flush=True
            )

    stats_after = dict(reader.stats)
    return {
        "version": version,
        "loaded_parameter_tensors": loaded,
        "parameter_tensor_count": len(params),
        "source_payload_bytes": payload_bytes,
        "load_seconds": time.perf_counter() - started,
        "logical_tensor_sha256_verified": True,
        "graph_reader_stats_delta": _stats_delta(stats_before, stats_after),
        "parameter_devices": sorted({str(parameter.device) for parameter in params.values()}),
    }


def _safetensors_schema(path: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Read only Safetensors metadata; do not materialize checkpoint tensors."""
    result: dict[str, tuple[str, tuple[int, ...]]] = {}
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        for name in sf.keys():
            tensor_slice = sf.get_slice(name)
            result[name] = (
                str(tensor_slice.get_dtype()).upper(),
                tuple(int(dim) for dim in tensor_slice.get_shape()),
            )
    return result


def _validate_graph_schema(
    reader: RFSRecursiveFamilyReader,
    model: Any,
    expected_versions: tuple[str, str],
    source_schemas: dict[str, dict[str, tuple[str, tuple[int, ...]]]],
) -> dict[str, Any]:
    actual_versions = set(reader.versions)
    if actual_versions != set(expected_versions):
        raise ValueError(
            f"Unexpected Recursive Family versions: {sorted(actual_versions)}; "
            f"expected {sorted(expected_versions)}"
        )
    params = dict(model.named_parameters())
    source_names = set(source_schemas[expected_versions[0]])
    if set(source_schemas[expected_versions[1]]) != source_names:
        raise ValueError("The two source checkpoints have different tensor-name schemas")
    archive_names = set(reader.tensors)
    if archive_names != source_names:
        raise ValueError(
            "Graph/source tensor-name schema mismatch: "
            f"missing_in_graph={sorted(source_names - archive_names)[:10]}, "
            f"extra_in_graph={sorted(archive_names - source_names)[:10]}"
        )
    for name in sorted(source_names):
        descriptor = reader.get_tensor_descriptor(name)
        graph_schema = (str(descriptor["dtype"]).upper(), tuple(int(x) for x in descriptor["shape"]))
        if graph_schema != source_schemas[expected_versions[0]][name]:
            raise ValueError(f"Base source/graph dtype or shape mismatch for {name}")
        if graph_schema != source_schemas[expected_versions[1]][name]:
            raise ValueError(f"Target source/graph dtype or shape mismatch for {name}")

    dtype_map = {"F16": "torch.float16"}
    checked = 0
    for name, parameter in params.items():
        descriptor = reader.get_tensor_descriptor(name)
        dtype = str(descriptor["dtype"]).upper()
        if dtype not in dtype_map or dtype_map[dtype] != str(parameter.dtype):
            raise ValueError(
                f"Graph parameter dtype mismatch for {name}: graph={dtype}, model={parameter.dtype}"
            )
        if list(parameter.shape) != list(descriptor["shape"]):
            raise ValueError(f"Graph parameter shape mismatch for {name}")
        checked += 1
    archive_parameter_names = set(params)
    archive_structural_names = sorted(archive_names - archive_parameter_names)
    return {
        "graph_version_labels": sorted(actual_versions),
        "graph_tensor_count": len(reader.tensors),
        "model_parameter_tensor_count": checked,
        "non_parameter_tensor_count": len(archive_structural_names),
        "non_parameter_tensor_names": archive_structural_names,
        "all_source_tensor_names_dtypes_shapes_match": True,
        "parameter_schema_matches": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers

    graph_path = Path(args.graph).resolve()
    sources = {
        "step142000": Path(args.base_source).resolve(),
        "step143000": Path(args.target_source).resolve(),
    }
    report_path = Path(args.report).resolve()
    for path in [graph_path, *sources.values()]:
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")
    if report_path.exists() and not args.force_report:
        raise FileExistsError(f"Report exists; refusing to overwrite: {report_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no model or CUDA layers were allocated")

    cfg_data = _load_pythia_config(args.config)
    if int(cfg_data.get("num_hidden_layers", 24)) != 24:
        raise ValueError("W16.2 is designed for the 24-layer Pythia-1.4B model")
    torch.set_num_threads(max(1, min(int(args.threads), 8)))

    cache_bytes = int(args.cache_mib) * 1024 * 1024
    if cache_bytes < 0:
        raise ValueError("--cache-mib must be non-negative")
    ram_preflight = _memory_preflight(
        sources["step142000"], reserve_bytes=int(args.ram_reserve_mib) * 1024 * 1024
    )
    ram_preflight["recursive_graph_leaf_cache_bytes"] = cache_bytes
    ram_preflight["required_available_ram_bytes"] = int(ram_preflight["required_available_ram_bytes"]) + cache_bytes
    ram_preflight["passed"] = int(ram_preflight["available_physical_ram_bytes"]) >= int(
        ram_preflight["required_available_ram_bytes"]
    )
    print("RAM preflight (includes graph leaf cache):", json.dumps(ram_preflight, ensure_ascii=False), flush=True)
    if not ram_preflight["passed"]:
        raise MemoryError("Insufficient system RAM for the FP16 model and configured graph cache; no model was allocated")

    torch.manual_seed(int(args.seed))
    model = _build_hf_model(torch, cfg_data, threads=int(args.threads))
    model.eval()
    params = dict(model.named_parameters())
    source_schema = {
        version: _validate_source_schema(path, set(params))
        for version, path in sources.items()
    }
    source_tensor_schemas = {
        version: _safetensors_schema(path) for version, path in sources.items()
    }

    reader = RFSRecursiveFamilyReader(graph_path, verify_footer=True, cache_bytes=cache_bytes)
    try:
        graph_schema = _validate_graph_schema(
            reader, model, ("step142000", "step143000"), source_tensor_schemas
        )
        graph_vram_preflight = _vram_preflight(
            torch, model,
            workspace_mib=int(args.workspace_mib),
            reserve_mib=int(args.gpu_reserve_mib),
        )
        print("GPU preflight:", json.dumps(graph_vram_preflight, ensure_ascii=False), flush=True)
        report: dict[str, Any] = {
            "ok": False,
            "stage": "W16.2_RECURSIVE_FAMILY_GRAPH_RUNTIME_INTEGRATION",
            "graph_archive": str(graph_path),
            "graph_file_bytes": graph_path.stat().st_size,
            "graph_footer_sha256_verified_on_open": bool(reader._footer_verified),
            "source_checkpoints": {key: str(value) for key, value in sources.items()},
            "source_schema": source_schema,
            "graph_schema": graph_schema,
            "ram_preflight": ram_preflight,
            "gpu_preflight": graph_vram_preflight,
            "graph_cache_limit_bytes": cache_bytes,
            "compute_dtype": "FP16",
            "device": "CUDA",
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "attention_backend": "eager",
            "prompt_token_ids": [int(x) for x in args.prompt_ids.split(",") if x.strip()],
            "max_new_tokens": int(args.max_new_tokens),
            "versions": [],
            "limitations": [
                "This reuses the verified W15.12 mixed CPU/CUDA execution path; it is not a new inference algorithm.",
                "All 24 transformer layers, final LayerNorm and root RoPE are on CUDA; input embedding and LM head remain on CPU.",
                "One FP16 model instance is resident at a time.",
                "A version switch copies each target parameter into the existing model; it does not allocate a second model instance.",
                "During parameter loading, one complete tensor is materialized at a time; per-GEMM tile streaming is measured separately by W16.1 stream_linear and is not claimed for this full-model path.",
                "Timings are local diagnostic measurements, not standardized benchmarks.",
            ],
        }
        _atomic_json(report_path, report)
        if not graph_vram_preflight["passed"]:
            report["failure_reason"] = "Insufficient free VRAM; no CUDA layer was allocated."
            _atomic_json(report_path, report)
            raise MemoryError("Insufficient free VRAM for all 24 transformer layers with configured workspace/reserve")

        prompt_ids = [int(x.strip()) for x in args.prompt_ids.split(",") if x.strip()]
        vocab_size = int(cfg_data["vocab_size"])
        if not prompt_ids or any(token < 0 or token >= vocab_size for token in prompt_ids):
            raise ValueError("prompt_token_ids must be non-empty and within model vocabulary")
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cpu")
        device = torch.device("cuda:0")
        torch.cuda.reset_peak_memory_stats(device)
        all_started = time.perf_counter()

        try:
            # Base model: graph -> one FP16 model -> same W15.12 GPU execution.
            print("[step142000] Loading base parameters from Recursive Family Graph...", flush=True)
            base_graph_load = _load_model_from_recursive_graph(
                torch, model, reader, "step142000", progress_every=int(args.progress_every)
            )
            print("[GPU] Moving 24 transformer layers to CUDA...", flush=True)
            gpu_transfer_seconds = _move_transformer_stack(model, device, progress=True)
            torch.cuda.reset_peak_memory_stats(device)
            print("[step142000] Running graph-backed model (full prefill + KV decode)...", flush=True)
            base_graph_output = _gpu_prefill_and_greedy_decode(
                torch, model, input_ids, max_new_tokens=int(args.max_new_tokens)
            )
            torch.cuda.synchronize(device)
            print("[step142000] Loading independent Safetensors reference...", flush=True)
            base_reference_load = _load_safetensors_into_mixed_model(
                torch, model, sources["step142000"], progress_every=int(args.progress_every)
            )
            torch.cuda.synchronize(device)
            base_reference_output = _gpu_prefill_and_greedy_decode(
                torch, model, input_ids, max_new_tokens=int(args.max_new_tokens)
            )
            base_comparison = _compare_outputs(
                torch, base_graph_output, base_reference_output,
                atol=float(args.atol), rtol=float(args.rtol)
            )
            base_peak_allocated = int(torch.cuda.max_memory_allocated(device))
            base_peak_reserved = int(torch.cuda.max_memory_reserved(device))
            base_item = {
                "version": "step142000",
                "graph_load": base_graph_load,
                "source_reference_load": base_reference_load,
                "gpu_layer_transfer_seconds": gpu_transfer_seconds,
                "graph_prefill_seconds": base_graph_output["prefill_seconds"],
                "source_prefill_seconds": base_reference_output["prefill_seconds"],
                "graph_decode_seconds": base_graph_output["decode_seconds"],
                "source_decode_seconds": base_reference_output["decode_seconds"],
                "comparison": base_comparison,
                "kv_cache_type": base_graph_output["kv_cache_type"],
                "kv_cache_layers": base_graph_output["kv_cache_layers"],
                "kv_cache_verified": base_graph_output["kv_cache_verified"],
                "kv_cache_report": base_graph_output["kv_cache_report"],
                "cuda_peak_allocated_bytes": base_peak_allocated,
                "cuda_peak_reserved_bytes": base_peak_reserved,
                "passed": base_comparison["all_passed"],
            }
            report["versions"].append(base_item)
            _atomic_json(report_path, report)
            del base_graph_output, base_reference_output
            gc.collect()
            torch.cuda.empty_cache()
            if not base_item["passed"]:
                raise AssertionError("W16.1 graph-backed base output differs from direct Safetensors reference")

            # The model still contains step142000. Load the target version from
            # the same reader: its cache remains populated with base leaves.
            print("[step143000] Switching the existing model to target version through the same graph reader...", flush=True)
            target_graph_load = _load_model_from_recursive_graph(
                torch, model, reader, "step143000", progress_every=int(args.progress_every)
            )
            torch.cuda.synchronize(device)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            print("[step143000] Running target graph version (full prefill + KV decode)...", flush=True)
            target_graph_output = _gpu_prefill_and_greedy_decode(
                torch, model, input_ids, max_new_tokens=int(args.max_new_tokens)
            )
            torch.cuda.synchronize(device)
            print("[step143000] Loading independent Safetensors target reference...", flush=True)
            target_reference_load = _load_safetensors_into_mixed_model(
                torch, model, sources["step143000"], progress_every=int(args.progress_every)
            )
            torch.cuda.synchronize(device)
            target_reference_output = _gpu_prefill_and_greedy_decode(
                torch, model, input_ids, max_new_tokens=int(args.max_new_tokens)
            )
            target_comparison = _compare_outputs(
                torch, target_graph_output, target_reference_output,
                atol=float(args.atol), rtol=float(args.rtol)
            )
            target_peak_allocated = int(torch.cuda.max_memory_allocated(device))
            target_peak_reserved = int(torch.cuda.max_memory_reserved(device))
            target_item = {
                "version": "step143000",
                "graph_version_switch": target_graph_load,
                "source_reference_load": target_reference_load,
                "graph_prefill_seconds": target_graph_output["prefill_seconds"],
                "source_prefill_seconds": target_reference_output["prefill_seconds"],
                "graph_decode_seconds": target_graph_output["decode_seconds"],
                "source_decode_seconds": target_reference_output["decode_seconds"],
                "comparison": target_comparison,
                "kv_cache_type": target_graph_output["kv_cache_type"],
                "kv_cache_layers": target_graph_output["kv_cache_layers"],
                "kv_cache_verified": target_graph_output["kv_cache_verified"],
                "kv_cache_report": target_graph_output["kv_cache_report"],
                "cuda_peak_allocated_bytes": target_peak_allocated,
                "cuda_peak_reserved_bytes": target_peak_reserved,
                "passed": target_comparison["all_passed"],
            }
            report["versions"].append(target_item)
            stats = dict(reader.stats)
            report["graph_reader_final_stats"] = stats
            base_stats = base_graph_load["graph_reader_stats_delta"]
            target_stats = target_graph_load["graph_reader_stats_delta"]
            target_cache_hits = int(target_stats.get("leaf_cache_hits", 0))
            target_decodes = int(target_stats.get("leaf_decode_count", 0))
            report["version_switch_metrics"] = {
                "one_model_instance_reused": True,
                "reader_instance_reused": True,
                "manifest_parse_count": 1,
                "footer_verification_count": 1,
                "target_load_seconds": target_graph_load["load_seconds"],
                "target_parameter_bytes_copied": target_graph_load["source_payload_bytes"],
                "target_leaf_cache_hits": target_cache_hits,
                "target_leaf_decodes": target_decodes,
                "target_cache_hit_ratio": target_cache_hits / max(1, target_cache_hits + target_decodes),
                "base_graph_load_leaf_decodes": int(base_stats.get("leaf_decode_count", 0)),
                "base_graph_load_leaf_cache_hits": int(base_stats.get("leaf_cache_hits", 0)),
                "reader_cache_limit_bytes": cache_bytes,
                "interpretation": "Cache hits count leaf reuse during target loading. A low hit ratio is still valid; it indicates this cache size/order did not retain many base leaves needed by the target pass.",
            }
            del target_graph_output, target_reference_output
            gc.collect()

            report["all_24_transformer_layers_on_cuda"] = True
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
    finally:
        reader.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="W16.2: run both Pythia versions directly from one RFS Recursive Family Graph"
    )
    parser.add_argument("--graph", required=True, help="W16.1 .rfsrf Recursive Family Graph")
    parser.add_argument("--base-source", required=True, help="Independent step142000 Safetensors reference")
    parser.add_argument("--target-source", required=True, help="Independent step143000 Safetensors reference")
    parser.add_argument("--config")
    parser.add_argument("--report", required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--prompt-ids", default="1,42,314,2718")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--ram-reserve-mib", type=int, default=768)
    parser.add_argument("--workspace-mib", type=int, default=128)
    parser.add_argument("--gpu-reserve-mib", type=int, default=384)
    parser.add_argument("--cache-mib", type=int, default=512)
    parser.add_argument("--progress-every", type=int, default=24)
    parser.add_argument("--force-report", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run(args)
    except Exception as exc:
        print(f"W16.2 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    print(json.dumps({
        "ok": report.get("ok", False),
        "stage": report.get("stage"),
        "versions_passed": report.get("versions_passed", 0),
        "graph_reader_final_stats": report.get("graph_reader_final_stats"),
        "version_switch_metrics": report.get("version_switch_metrics"),
        "report": str(Path(args.report).resolve()),
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if report.get("ok", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
