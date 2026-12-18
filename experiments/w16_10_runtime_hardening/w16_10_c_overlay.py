from __future__ import annotations

"""Opt-in W16.10-C model-construction overlay.

The experiment skips writes performed by known initializer APIs only when the
target storage belongs to a registered nn.Parameter. Non-parameter tensors and
buffers retain their normal initialization path. Runtime source files are not
modified.
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

_INIT_API_NAMES = (
    "uniform_",
    "normal_",
    "constant_",
    "ones_",
    "zeros_",
    "eye_",
    "dirac_",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
    "trunc_normal_",
    "orthogonal_",
    "sparse_",
)

_TENSOR_INIT_METHODS = (
    "normal_",
    "uniform_",
    "zero_",
    "fill_",
    "random_",
    "bernoulli_",
    "exponential_",
    "cauchy_",
    "log_normal_",
    "geometric_",
)


def _storage_ptr(tensor: Any) -> int | None:
    try:
        return int(tensor.untyped_storage().data_ptr())
    except Exception:
        try:
            return int(tensor.data_ptr())
        except Exception:
            return None


def _raw_numpy(tensor: Any, torch_mod: Any):
    if str(tensor.device) != "cpu":
        raise RuntimeError(
            "W16.10-C expected CPU model tensors during construction/Base verification; "
            f"got device={tensor.device}"
        )
    raw_tensor = tensor.detach().contiguous().reshape(-1).view(torch_mod.uint8)
    return raw_tensor.numpy().reshape(-1)


def _compatible_buffer_raw(model_tensor: Any, graph_tensor: Any, torch_mod: Any):
    """Return model bytes represented in graph dtype for narrowly allowed structural buffers."""
    if tuple(model_tensor.shape) != tuple(graph_tensor.shape):
        return None, "shape_mismatch"
    if model_tensor.dtype == graph_tensor.dtype:
        return _raw_numpy(model_tensor, torch_mod), "exact"
    if model_tensor.dtype == torch_mod.bool and graph_tensor.dtype == torch_mod.uint8:
        if not bool(torch_mod.all((graph_tensor == 0) | (graph_tensor == 1)).item()):
            return None, "uint8_mask_contains_non_boolean_values"
        converted = model_tensor.to(dtype=torch_mod.uint8)
        return _raw_numpy(converted, torch_mod), "bool_to_uint8"
    if model_tensor.dtype == torch_mod.float32 and graph_tensor.dtype == torch_mod.float16:
        converted = model_tensor.to(dtype=torch_mod.float16)
        return _raw_numpy(converted, torch_mod), "float32_to_float16"
    return None, "unsupported_dtype_pair"


def _sha256_tensor(tensor: Any, torch_mod: Any) -> tuple[str, int]:
    raw = _raw_numpy(tensor, torch_mod)
    return hashlib.sha256(memoryview(raw).cast("B")).hexdigest(), int(raw.nbytes)


def _schema_records(model: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parameters = []
    for name, tensor in model.named_parameters():
        parameters.append({
            "name": str(name),
            "shape": [int(x) for x in tensor.shape],
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "nbytes": int(tensor.numel()) * int(tensor.element_size()),
        })
    buffers = []
    # Buffer hashes are calculated below with the active torch module.
    for name, tensor in model.named_buffers():
        buffers.append({
            "name": str(name),
            "shape": [int(x) for x in tensor.shape],
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "nbytes": int(tensor.numel()) * int(tensor.element_size()),
        })
    return parameters, buffers


def _snapshot_model(model: Any, torch_mod: Any) -> dict[str, Any]:
    parameters, buffers = _schema_records(model)
    buffer_by_name = {item["name"]: item for item in buffers}
    for name, tensor in model.named_buffers():
        digest, nbytes = _sha256_tensor(tensor, torch_mod)
        record = buffer_by_name[str(name)]
        record["sha256"] = digest
        record["nbytes"] = nbytes
    return {
        "parameters": parameters,
        "buffers": buffers,
        "parameter_count": len(parameters),
        "buffer_count": len(buffers),
        "parameter_bytes": sum(int(x["nbytes"]) for x in parameters),
        "buffer_bytes": sum(int(x["nbytes"]) for x in buffers),
    }


def _profile_builder_initializers(torch_mod: Any, mode: str):
    """Patch init entry points and in-place Tensor methods only for one build."""
    skip_parameters = mode == "skip_parameter_init"
    registered_parameter_storages: set[int] = set()
    unique_parameter_storages: dict[int, int] = {}
    stats: dict[str, Any] = {
        "mode": mode,
        "torch_nn_init_functions": {},
        "tensor_inplace_methods": {},
        "patched_nn_init_functions": [],
        "patched_tensor_methods": [],
    }
    restores: list[tuple[Any, str, Any]] = []

    def is_parameter_storage(tensor: Any) -> bool:
        try:
            if isinstance(tensor, torch_mod.nn.Parameter):
                ptr = _storage_ptr(tensor)
                if ptr is not None:
                    registered_parameter_storages.add(ptr)
                    unique_parameter_storages[ptr] = int(tensor.numel()) * int(tensor.element_size())
                return True
        except Exception:
            pass
        ptr = _storage_ptr(tensor)
        return ptr is not None and ptr in registered_parameter_storages

    def record(bucket: dict[str, Any], name: str, tensor: Any, elapsed: float,
               parameter_storage: bool, skipped: bool) -> None:
        item = bucket.setdefault(name, {
            "calls": 0,
            "wall_seconds": 0.0,
            "parameter_calls": 0,
            "parameter_wall_seconds": 0.0,
            "parameter_bytes_touched": 0,
            "non_parameter_calls": 0,
            "skipped_parameter_calls": 0,
            "skipped_parameter_bytes": 0,
        })
        item["calls"] += 1
        item["wall_seconds"] += float(elapsed)
        if parameter_storage:
            nbytes = int(tensor.numel()) * int(tensor.element_size())
            item["parameter_calls"] += 1
            item["parameter_wall_seconds"] += float(elapsed)
            item["parameter_bytes_touched"] += nbytes
            ptr = _storage_ptr(tensor)
            if ptr is not None:
                unique_parameter_storages[ptr] = nbytes
            if skipped:
                item["skipped_parameter_calls"] += 1
                item["skipped_parameter_bytes"] += nbytes
        else:
            item["non_parameter_calls"] += 1

    def make_init_wrapper(bucket: dict[str, Any], name: str, original: Any):
        def wrapped(tensor: Any, *args: Any, **kwargs: Any):
            parameter_storage = is_parameter_storage(tensor)
            skipped = bool(skip_parameters and parameter_storage)
            started = time.perf_counter()
            try:
                if skipped:
                    return tensor
                return original(tensor, *args, **kwargs)
            finally:
                record(
                    bucket, name, tensor, time.perf_counter() - started,
                    parameter_storage, skipped,
                )
        wrapped.__name__ = getattr(original, "__name__", name)
        wrapped._w16_10_c_wrapped = True
        return wrapped

    def rollback_installed_hooks() -> None:
        for owner, name, original in reversed(restores):
            setattr(owner, name, original)
        restores.clear()

    try:
        module_cls = torch_mod.nn.Module
        original_register_parameter = module_cls.register_parameter

        def register_parameter_wrapped(module: Any, name: str, parameter: Any):
            result = original_register_parameter(module, name, parameter)
            if parameter is not None:
                ptr = _storage_ptr(parameter)
                if ptr is not None:
                    registered_parameter_storages.add(ptr)
                    unique_parameter_storages[ptr] = (
                        int(parameter.numel()) * int(parameter.element_size())
                    )
            return result

        module_cls.register_parameter = register_parameter_wrapped
        restores.append((module_cls, "register_parameter", original_register_parameter))

        init_module = torch_mod.nn.init
        for name in _INIT_API_NAMES:
            original = getattr(init_module, name, None)
            if not callable(original):
                continue
            wrapper = make_init_wrapper(stats["torch_nn_init_functions"], name, original)
            setattr(init_module, name, wrapper)
            restores.append((init_module, name, original))
            stats["patched_nn_init_functions"].append(name)

        tensor_cls = torch_mod.Tensor
        for name in _TENSOR_INIT_METHODS:
            original = getattr(tensor_cls, name, None)
            if not callable(original):
                continue
            wrapper = make_init_wrapper(stats["tensor_inplace_methods"], name, original)
            setattr(tensor_cls, name, wrapper)
            restores.append((tensor_cls, name, original))
            stats["patched_tensor_methods"].append(name)
    except Exception as exc:
        rollback_installed_hooks()
        raise RuntimeError(
            f"Could not install all W16.10-C initializer hooks safely: {type(exc).__name__}: {exc}"
        ) from exc

    def restore() -> dict[str, Any]:
        for owner, name, original in reversed(restores):
            setattr(owner, name, original)
        all_buckets = (
            stats["torch_nn_init_functions"],
            stats["tensor_inplace_methods"],
        )
        stats["aggregate"] = {
            "parameter_initializer_calls": sum(
                int(item["parameter_calls"]) for bucket in all_buckets for item in bucket.values()
            ),
            "parameter_initializer_bytes_touched": sum(
                int(item["parameter_bytes_touched"]) for bucket in all_buckets for item in bucket.values()
            ),
            "skipped_parameter_initializer_calls": sum(
                int(item["skipped_parameter_calls"]) for bucket in all_buckets for item in bucket.values()
            ),
            "skipped_parameter_initializer_bytes": sum(
                int(item["skipped_parameter_bytes"]) for bucket in all_buckets for item in bucket.values()
            ),
            "non_parameter_initializer_calls_preserved": sum(
                int(item["non_parameter_calls"]) for bucket in all_buckets for item in bucket.values()
            ),
            "unique_parameter_storage_count_seen_by_initializers": len(unique_parameter_storages),
            "unique_parameter_storage_bytes_seen_by_initializers": sum(unique_parameter_storages.values()),
        }
        return stats

    return restore


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _install_builder_probe(w165: Any, state: dict[str, Any]) -> None:
    original_builder = w165._build_hf_model
    if getattr(original_builder, "_w16_10_c_wrapped", False):
        return

    def builder_wrapped(torch_mod: Any, cfg_data: dict[str, Any], *, threads: int):
        mode = os.environ.get("RFS_W16_10_C_MODE", "")
        reference_value = os.environ.get("RFS_W16_10_C_BUFFER_REFERENCE")
        if mode not in {"baseline_profile", "skip_parameter_init"}:
            return original_builder(torch_mod, cfg_data, threads=threads)
        if not reference_value:
            raise RuntimeError("W16.10-C requires RFS_W16_10_C_BUFFER_REFERENCE")

        reference_path = Path(reference_value).resolve()
        reference = None
        if mode == "skip_parameter_init":
            if not reference_path.is_file():
                raise FileNotFoundError(f"W16.10-C baseline buffer reference not found: {reference_path}")
            with reference_path.open("r", encoding="utf-8") as handle:
                reference = json.load(handle)

        restore = _profile_builder_initializers(torch_mod, mode)
        started = time.perf_counter()
        try:
            model = original_builder(torch_mod, cfg_data, threads=threads)
        except Exception:
            restore()
            raise
        build_wall = time.perf_counter() - started
        init_profile = restore()
        snapshot = _snapshot_model(model, torch_mod)
        record = {
            "mode": mode,
            "model_build_wall_seconds": build_wall,
            "model_class": f"{model.__class__.__module__}.{model.__class__.__name__}",
            "torch_version": str(torch_mod.__version__),
            "parameter_count": snapshot["parameter_count"],
            "parameter_bytes": snapshot["parameter_bytes"],
            "buffer_count": snapshot["buffer_count"],
            "buffer_bytes": snapshot["buffer_bytes"],
            "initialization_profile": init_profile,
            "reference_manifest": str(reference_path),
        }

        if mode == "baseline_profile":
            manifest = {
                "format": "RFS-W16-10-C-STRUCTURAL-REFERENCE",
                "version": 1,
                "model_class": record["model_class"],
                "torch_version": record["torch_version"],
                "parameter_count": snapshot["parameter_count"],
                "buffer_count": snapshot["buffer_count"],
                "parameter_bytes": snapshot["parameter_bytes"],
                "buffer_bytes": snapshot["buffer_bytes"],
                "parameters": snapshot["parameters"],
                "buffers": snapshot["buffers"],
                "model_build_wall_seconds": build_wall,
                "initialization_profile": init_profile,
            }
            _atomic_json(reference_path, manifest)
            record["buffer_reference_written"] = True
        else:
            assert reference is not None
            compatibility_problems = []
            if reference.get("format") != "RFS-W16-10-C-STRUCTURAL-REFERENCE":
                compatibility_problems.append("baseline reference manifest format is invalid")
            if str(reference.get("torch_version")) != str(torch_mod.__version__):
                compatibility_problems.append("Torch version differs from standard-builder reference")
            if str(reference.get("model_class")) != record["model_class"]:
                compatibility_problems.append("model class differs from standard-builder reference")
            expected_parameters = reference.get("parameters", [])
            expected_buffers = reference.get("buffers", [])
            expected_parameters_by_name = {x["name"]: x for x in expected_parameters}
            expected_buffers_by_name = {x["name"]: x for x in expected_buffers}
            actual_parameters_by_name = {x["name"]: x for x in snapshot["parameters"]}
            actual_buffers_by_name = {x["name"]: x for x in snapshot["buffers"]}
            parameter_problems = list(compatibility_problems)
            buffer_problems = []
            if set(actual_parameters_by_name) != set(expected_parameters_by_name):
                parameter_problems.append("parameter-name set differs from standard builder")
            for name in sorted(set(actual_parameters_by_name) & set(expected_parameters_by_name)):
                actual = actual_parameters_by_name[name]
                expected = expected_parameters_by_name[name]
                for field in ("shape", "dtype", "device", "nbytes"):
                    if actual.get(field) != expected.get(field):
                        parameter_problems.append(f"{name}: parameter {field} differs")
            if set(actual_buffers_by_name) != set(expected_buffers_by_name):
                buffer_problems.append("buffer-name set differs from standard builder")
            for name in sorted(set(actual_buffers_by_name) & set(expected_buffers_by_name)):
                actual = actual_buffers_by_name[name]
                expected = expected_buffers_by_name[name]
                for field in ("shape", "dtype", "device", "nbytes", "sha256"):
                    if actual.get(field) != expected.get(field):
                        buffer_problems.append(f"{name}: buffer {field} differs")
            record["parameter_schema_matches_standard_builder"] = not parameter_problems
            record["buffers_match_standard_builder_exactly"] = not buffer_problems
            record["buffer_reference_count"] = len(expected_buffers)
            record["buffer_reference_bytes"] = sum(int(x.get("nbytes", 0)) for x in expected_buffers)
            record["parameter_schema_problems"] = parameter_problems[:20]
            record["buffer_problems"] = buffer_problems[:20]
            record["baseline_model_build_wall_seconds"] = reference.get("model_build_wall_seconds")
            if parameter_problems or buffer_problems:
                state["w16_10_c"] = record
                raise RuntimeError(
                    "W16.10-C model-construction proof failed: "
                    + "; ".join((parameter_problems + buffer_problems)[:12])
                )

        state["w16_10_c"] = record
        return model

    builder_wrapped._w16_10_c_wrapped = True
    w165._build_hf_model = builder_wrapped


def _install_base_load_verifier(w165: Any, state: dict[str, Any]) -> None:
    original_loader = w165._load_model_from_recursive_graph
    if getattr(original_loader, "_w16_10_c_wrapped", False):
        return

    def loader_wrapped(torch_mod: Any, model: Any, reader: Any, version: str, *args: Any, **kwargs: Any):
        result = original_loader(torch_mod, model, reader, version, *args, **kwargs)
        if str(version) != "step142000":
            return result

        import numpy as np

        started = time.perf_counter()
        problems: list[str] = []
        parameters = dict(model.named_parameters())
        if int(result.get("loaded_parameter_tensors", -1)) != len(parameters):
            problems.append("Base loader's loaded tensor count does not equal model parameter count")
        if result.get("logical_tensor_sha256_verified") is not True:
            problems.append("Base loader did not report logical tensor SHA-256 verification")

        parameter_bytes_checked = 0
        parameter_hashes_verified = 0
        for name, parameter in parameters.items():
            tensor_descriptor = reader.tensors.get(name)
            expected_hash = None
            if isinstance(tensor_descriptor, dict):
                expected_hash = (tensor_descriptor.get("sha256") or {}).get(str(version))
            if not expected_hash:
                problems.append(f"{name}: missing authenticated graph Base SHA-256")
                continue
            actual_hash, nbytes = _sha256_tensor(parameter, torch_mod)
            parameter_bytes_checked += nbytes
            if actual_hash.lower() != str(expected_hash).lower():
                problems.append(f"{name}: post-copy parameter SHA-256 differs from graph Base")
            else:
                parameter_hashes_verified += 1

        model_buffers = dict(model.named_buffers())
        graph_parameter_names = set(parameters)
        graph_buffer_names = set(reader.tensors) - graph_parameter_names

        # Transformers 4.46.3 has one model-level RoPE inv_freq buffer in
        # addition to the 72 per-layer buffers present in this RFS graph.
        # GPTNeoXModel.forward() uses this root buffer to create shared
        # position_embeddings, which are then passed into each layer. It is
        # configuration-derived and must match every archived per-layer copy.
        derived_rope_name = "gpt_neox.rotary_emb.inv_freq"
        derived_rope_buffer = model_buffers.get(derived_rope_name)
        graph_model_buffer_names = set(model_buffers) - {derived_rope_name}
        if graph_model_buffer_names != graph_buffer_names:
            problems.append(
                "model buffers, excluding the one documented root RoPE buffer, "
                "do not exactly match Recursive Family non-parameter tensors"
            )
        if derived_rope_buffer is None:
            problems.append(f"missing expected model-level derived buffer {derived_rope_name}")

        buffer_bytes_checked = 0
        buffer_tensors_verified = 0
        layer_rope_tensors_verified = 0
        root_rope_matches_all_layer_copies = derived_rope_buffer is not None
        buffer_started = time.perf_counter()
        normalized_buffer_conversions: dict[str, int] = {}
        for name in sorted(graph_buffer_names):
            buffer = model_buffers.get(name)
            if buffer is None:
                problems.append(f"{name}: graph structural buffer is absent from model")
                continue
            array = reader.read_tensor(str(version), name)
            source_array = np.array(array, copy=True, order="C", subok=False)
            source_tensor = torch_mod.from_numpy(source_array)
            actual_raw, conversion = _compatible_buffer_raw(buffer, source_tensor, torch_mod)
            if actual_raw is None:
                problems.append(
                    f"{name}: unsupported model shape={tuple(buffer.shape)} dtype={buffer.dtype}; "
                    f"graph shape={tuple(source_tensor.shape)} dtype={source_tensor.dtype}; "
                    f"reason={conversion}"
                )
                del source_tensor, source_array, array
                continue
            normalized_buffer_conversions[conversion] = normalized_buffer_conversions.get(conversion, 0) + 1
            source_raw = _raw_numpy(source_tensor, torch_mod)
            buffer_bytes_checked += int(source_raw.nbytes)
            if not np.array_equal(actual_raw, source_raw):
                problems.append(
                    f"{name}: model buffer values differ from graph Base after {conversion} normalization"
                )
            else:
                buffer_tensors_verified += 1

            if name.endswith(".attention.rotary_emb.inv_freq"):
                layer_rope_tensors_verified += 1
                root_raw, root_conversion = (
                    _compatible_buffer_raw(derived_rope_buffer, source_tensor, torch_mod)
                    if derived_rope_buffer is not None else (None, "missing_root_rope")
                )
                if root_raw is None or not np.array_equal(root_raw, source_raw):
                    root_rope_matches_all_layer_copies = False

            del source_tensor, source_array, array

        if layer_rope_tensors_verified != 24:
            problems.append(
                f"expected 24 archived per-layer RoPE buffers, got {layer_rope_tensors_verified}"
            )
        if not root_rope_matches_all_layer_copies:
            problems.append(
                "derived root RoPE inv_freq does not match every archived per-layer Base copy"
            )

        buffer_verify_wall = time.perf_counter() - buffer_started
        total_wall = time.perf_counter() - started
        verification = {
            "version": str(version),
            "loaded_parameter_tensors_reported": int(result.get("loaded_parameter_tensors", -1)),
            "parameter_count": len(parameters),
            "parameter_hashes_verified_after_copy": parameter_hashes_verified,
            "parameter_bytes_checked_after_copy": parameter_bytes_checked,
            "model_buffer_count": len(model_buffers),
            "graph_non_parameter_tensor_count": len(graph_buffer_names),
            "graph_buffer_tensors_verified": buffer_tensors_verified,
            "graph_buffer_bytes_checked": buffer_bytes_checked,
            "normalized_buffer_dtype_conversions": normalized_buffer_conversions,
            "allowed_dtype_normalizations": ["bool->uint8 (0/1 masks only)", "float32->float16 (cast-exact values)"],
            "derived_model_buffer_names": [derived_rope_name] if derived_rope_buffer is not None else [],
            "derived_root_rope_matches_all_24_graph_layer_copies": (
                root_rope_matches_all_layer_copies and layer_rope_tensors_verified == 24
            ),
            "all_model_buffers_verified": (
                set(model_buffers) == graph_buffer_names | {derived_rope_name}
                and buffer_tensors_verified == len(graph_buffer_names)
                and root_rope_matches_all_layer_copies
                and layer_rope_tensors_verified == 24
            ),
            "buffer_verify_wall_seconds": buffer_verify_wall,
            "total_post_load_verification_wall_seconds": total_wall,
            "problems": problems[:30],
        }
        verification["all_parameters_match_graph_base"] = (
            parameter_hashes_verified == len(parameters)
            and not any("post-copy parameter" in item.lower() or "missing authenticated graph base" in item.lower()
                        for item in problems)
            and int(result.get("loaded_parameter_tensors", -1)) == len(parameters)
            and result.get("logical_tensor_sha256_verified") is True
        )
        state["w16_10_c"]["post_base_verification"] = verification
        if problems:
            diagnostic_value = {
                "format": "RFS-W16-10-C-POST-LOAD-DIAGNOSTIC",
                "version": str(version),
                "model_buffer_count": len(model_buffers),
                "graph_non_parameter_tensor_count": len(graph_buffer_names),
                "verification": verification,
            }
            diagnostic_path = os.environ.get("RFS_W16_10_C_DIAGNOSTIC_PATH")
            if diagnostic_path:
                _atomic_json(Path(diagnostic_path).resolve(), diagnostic_value)
        if problems:
            raise RuntimeError(
                "W16.10-C Base parameter/buffer post-load verification failed: "
                + "; ".join(problems[:12])
            )
        return result

    loader_wrapped._w16_10_c_wrapped = True
    w165._load_model_from_recursive_graph = loader_wrapped


def install(w165: Any, state: dict[str, Any]) -> None:
    mode = os.environ.get("RFS_W16_10_C_MODE", "")
    if mode not in {"baseline_profile", "skip_parameter_init"}:
        return
    _install_builder_probe(w165, state)
    if mode == "skip_parameter_init":
        _install_base_load_verifier(w165, state)
