from __future__ import annotations

"""Opt-in W16.10-B/C profiling overlay. Does not modify RFS2 source files."""

import os
import sys
import time
import threading
from typing import Any

if (os.environ.get("RFS_W16_10_B_TIMING") == "1" or
        os.environ.get("RFS_W16_10_C_MODE") in {"baseline_profile", "skip_parameter_init"}):
    _STATE: dict[str, Any] = {
        "reader_events": [],
        "helper_calls": {},
        "w16_9_helper_calls": {},
        "stage_wall_seconds": {},
        "installed": False,
    }
    _TLS = threading.local()

    def _process_memory_peak() -> dict[str, Any]:
        """Read OS-maintained process high-water memory counters on Windows."""
        if sys.platform != "win32":
            return {"available": False, "reason": "windows_process_counters_unavailable"}
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("Kernel32.dll", use_last_error=True)
            psapi = ctypes.WinDLL("Psapi.dll", use_last_error=True)
            get_current_process = kernel32.GetCurrentProcess
            get_current_process.restype = wintypes.HANDLE
            get_memory_info = psapi.GetProcessMemoryInfo
            get_memory_info.argtypes = (
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
                wintypes.DWORD,
            )
            get_memory_info.restype = wintypes.BOOL

            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(counters)
            if not get_memory_info(
                get_current_process(), ctypes.byref(counters), counters.cb
            ):
                raise ctypes.WinError(ctypes.get_last_error())

            return {
                "available": True,
                "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
                "current_working_set_bytes": int(counters.WorkingSetSize),
                "peak_pagefile_usage_bytes": int(counters.PeakPagefileUsage),
                "current_pagefile_usage_bytes": int(counters.PagefileUsage),
                "private_usage_bytes": int(counters.PrivateUsage),
                "page_fault_count": int(counters.PageFaultCount),
                "measurement": "Windows GetProcessMemoryInfo PROCESS_MEMORY_COUNTERS_EX",
                "scope": "entire child process lifetime including imports/model construction",
            }
        except Exception as exc:
            return {
                "available": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }

    def _accumulate(bucket: dict[str, Any], key: str, seconds: float) -> None:
        item = bucket.setdefault(key, {"calls": 0, "wall_seconds": 0.0, "samples_wall_seconds": [], "reader_event_deltas": []})
        item["calls"] += 1
        item["wall_seconds"] += float(seconds)
        item["samples_wall_seconds"].append(float(seconds))

    def _reader_event(reader: Any | None = None) -> dict[str, Any] | None:
        active = reader if reader is not None else getattr(_TLS, "reader", None)
        return getattr(active, "_w16_10_b_event", None) if active is not None else None

    def _event_add(reader: Any | None, key: str, seconds: float) -> None:
        event = _reader_event(reader)
        if event is not None:
            event[key] = float(event.get(key, 0.0)) + float(seconds)
            event[key + "_calls"] = int(event.get(key + "_calls", 0)) + 1

    def _wrap_helper(owner: Any, name: str, bucket: dict[str, Any]) -> None:
        original = getattr(owner, name)
        if getattr(original, "_w16_10_b_wrapped", False):
            return

        def wrapped(*args: Any, **kwargs: Any):
            started = time.perf_counter()
            reader = args[2] if name == "_load_model_from_recursive_graph" and len(args) > 2 else None
            event = _reader_event(reader)
            before = dict(event) if event is not None else None
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                _accumulate(bucket, name, elapsed)
                if event is not None and before is not None:
                    delta = {}
                    for metric, value in event.items():
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            prior = before.get(metric, 0.0)
                            delta[metric] = float(value) - float(prior) if isinstance(prior, (int, float)) else float(value)
                    bucket[name].setdefault("reader_event_deltas", []).append(delta)

        wrapped._w16_10_b_wrapped = True
        setattr(owner, name, wrapped)

    def _install_reader_probes() -> None:
        from rfs2 import recursive_family as rf

        cls = rf.RFSRecursiveFamilyReader
        original_init = cls.__init__
        if getattr(original_init, "_w16_10_b_wrapped", False):
            return

        original_verify_footer = cls.verify_footer
        original_validate_manifest = cls._validate_manifest
        original_validate_version_graph = cls._validate_version_graph
        original_validate_node_dag = cls._validate_node_dag
        original_decode_leaf = cls._decode_leaf
        original_read_region = cls.read_region
        original_read_tensor = cls.read_tensor
        original_decode_encoded_leaf = rf._decode_encoded_leaf
        original_inflate = rf._inflate
        original_inverse_transform = rf._inverse_transform
        original_sha256 = rf._sha256
        original_crc32 = rf.zlib.crc32

        def init_wrapped(self: Any, *args: Any, **kwargs: Any) -> None:
            path_value = args[0] if args else kwargs.get("path")
            verify_requested = bool(kwargs.get("verify_footer", True))
            event: dict[str, Any] = {
                "reader_index": len(_STATE["reader_events"]) + 1,
                "path": str(path_value) if path_value is not None else None,
                "verify_footer_requested": verify_requested,
                "constructor_wall_seconds": 0.0,
                "footer_sha256_wall_seconds": 0.0,
                "manifest_validation_wall_seconds": 0.0,
                "version_graph_validation_wall_seconds": 0.0,
                "node_dag_validation_wall_seconds": 0.0,
                "leaf_read_decode_wall_seconds": 0.0,
                "encoded_leaf_decode_integrity_wall_seconds": 0.0,
                "inflate_wall_seconds": 0.0,
                "inverse_transform_wall_seconds": 0.0,
                "leaf_sha256_wall_seconds": 0.0,
                "logical_tensor_sha256_wall_seconds": 0.0,
                "leaf_crc32_wall_seconds": 0.0,
                "read_region_inclusive_wall_seconds": 0.0,
                "read_tensor_inclusive_wall_seconds": 0.0,
            }
            self._w16_10_b_event = event
            _STATE["reader_events"].append(event)
            started = time.perf_counter()
            try:
                original_init(self, *args, **kwargs)
            except Exception as exc:
                event["constructor_error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                event["constructor_wall_seconds"] = time.perf_counter() - started
                try:
                    event["file_size_bytes"] = int(self.path.stat().st_size)
                    event["footer_sha256_bytes"] = max(0, int(event["file_size_bytes"]) - int(rf.FOOTER_SIZE)) if verify_requested else 0
                    event["manifest_bytes"] = int(self.data_offset - rf.HEADER.size)
                    event["node_count"] = len(self.nodes)
                    event["tensor_count"] = len(self.tensors)
                    event["footer_verified"] = bool(self._footer_verified)
                except Exception:
                    pass

        def timed_reader_method(name: str, original: Any, key: str):
            def wrapped(self: Any, *args: Any, **kwargs: Any):
                started = time.perf_counter()
                try:
                    return original(self, *args, **kwargs)
                finally:
                    _event_add(self, key, time.perf_counter() - started)
            wrapped._w16_10_b_wrapped = True
            wrapped.__name__ = getattr(original, "__name__", name)
            return wrapped

        cls.verify_footer = timed_reader_method("verify_footer", original_verify_footer, "footer_sha256_wall_seconds")
        cls._validate_manifest = timed_reader_method("_validate_manifest", original_validate_manifest, "manifest_validation_wall_seconds")
        cls._validate_version_graph = timed_reader_method("_validate_version_graph", original_validate_version_graph, "version_graph_validation_wall_seconds")
        cls._validate_node_dag = timed_reader_method("_validate_node_dag", original_validate_node_dag, "node_dag_validation_wall_seconds")

        def decode_leaf_wrapped(self: Any, *args: Any, **kwargs: Any):
            previous_reader = getattr(_TLS, "reader", None)
            _TLS.reader = self
            node_id = args[0] if args else None
            node = args[1] if len(args) > 1 else None
            if node_id is not None and node is not None and node_id not in getattr(self, "_cache", {}):
                event = _reader_event(self)
                if event is not None:
                    event["encoded_leaf_bytes_requested"] = int(event.get("encoded_leaf_bytes_requested", 0)) + int(node.get("stored_size", 0))
                    event["leaf_payload_read_count"] = int(event.get("leaf_payload_read_count", 0)) + 1
            started = time.perf_counter()
            try:
                return original_decode_leaf(self, *args, **kwargs)
            finally:
                _event_add(self, "leaf_read_decode_wall_seconds", time.perf_counter() - started)
                _TLS.reader = previous_reader

        def decode_encoded_wrapped(*args: Any, **kwargs: Any):
            started = time.perf_counter()
            previous_scope = getattr(_TLS, "hash_scope", None)
            _TLS.hash_scope = "leaf"
            try:
                return original_decode_encoded_leaf(*args, **kwargs)
            finally:
                reader = getattr(_TLS, "reader", None)
                _event_add(reader, "encoded_leaf_decode_integrity_wall_seconds", time.perf_counter() - started)
                _TLS.hash_scope = previous_scope

        def inflate_wrapped(*args: Any, **kwargs: Any):
            started = time.perf_counter()
            try:
                return original_inflate(*args, **kwargs)
            finally:
                _event_add(getattr(_TLS, "reader", None), "inflate_wall_seconds", time.perf_counter() - started)

        def inverse_transform_wrapped(*args: Any, **kwargs: Any):
            started = time.perf_counter()
            try:
                return original_inverse_transform(*args, **kwargs)
            finally:
                _event_add(getattr(_TLS, "reader", None), "inverse_transform_wall_seconds", time.perf_counter() - started)

        def sha256_wrapped(*args: Any, **kwargs: Any):
            started = time.perf_counter()
            try:
                return original_sha256(*args, **kwargs)
            finally:
                scope = getattr(_TLS, "hash_scope", None)
                key = "leaf_sha256_wall_seconds" if scope == "leaf" else "logical_tensor_sha256_wall_seconds" if scope == "tensor" else "other_reader_sha256_wall_seconds"
                _event_add(getattr(_TLS, "reader", None), key, time.perf_counter() - started)

        def crc32_wrapped(*args: Any, **kwargs: Any):
            started = time.perf_counter()
            try:
                return original_crc32(*args, **kwargs)
            finally:
                if getattr(_TLS, "hash_scope", None) == "leaf":
                    _event_add(getattr(_TLS, "reader", None), "leaf_crc32_wall_seconds", time.perf_counter() - started)

        def read_region_wrapped(self: Any, *args: Any, **kwargs: Any):
            previous_reader = getattr(_TLS, "reader", None)
            _TLS.reader = self
            started = time.perf_counter()
            try:
                return original_read_region(self, *args, **kwargs)
            finally:
                _event_add(self, "read_region_inclusive_wall_seconds", time.perf_counter() - started)
                _TLS.reader = previous_reader

        def read_tensor_wrapped(self: Any, *args: Any, **kwargs: Any):
            previous_reader = getattr(_TLS, "reader", None)
            previous_scope = getattr(_TLS, "hash_scope", None)
            _TLS.reader = self
            _TLS.hash_scope = "tensor"
            started = time.perf_counter()
            try:
                return original_read_tensor(self, *args, **kwargs)
            finally:
                _event_add(self, "read_tensor_inclusive_wall_seconds", time.perf_counter() - started)
                _TLS.reader = previous_reader
                _TLS.hash_scope = previous_scope

        init_wrapped._w16_10_b_wrapped = True
        cls.__init__ = init_wrapped
        cls._decode_leaf = decode_leaf_wrapped
        cls.read_region = read_region_wrapped
        cls.read_tensor = read_tensor_wrapped
        rf._decode_encoded_leaf = decode_encoded_wrapped
        rf._inflate = inflate_wrapped
        rf._inverse_transform = inverse_transform_wrapped
        rf._sha256 = sha256_wrapped
        rf.zlib.crc32 = crc32_wrapped

    def _install_runtime_probes() -> None:
        # Patch the modules that own the functions, before W16.5 imports them
        # by name. W16.9 executes W16.8 -> W16.7 -> W16.5; W16.5 imports
        # several helpers directly, so wrapping only W16.2 aliases misses them.
        from rfs2 import w15_5_gpt_neox_layer as w155
        from rfs2 import w15_9_persistent_reader as w159
        from rfs2 import w15_12_all_gpu as w1512
        from rfs2 import w16_2_recursive_runtime as w162

        probes = (
            (w155, ("_load_pythia_config",)),
            (w159, ("_memory_preflight", "_validate_source_schema")),
            (w1512, (
                "_build_hf_model",
                "_vram_preflight",
                "_move_transformer_stack",
                "_load_safetensors_into_mixed_model",
            )),
            (w162, (
                "_safetensors_schema",
                "_validate_graph_schema",
                "_load_model_from_recursive_graph",
            )),
        )
        for owner, names in probes:
            for name in names:
                _wrap_helper(owner, name, _STATE["helper_calls"])

    def _install_w16_9_probes() -> None:
        from pathlib import Path
        from rfs2 import (
            w16_5_adaptive_delta_runtime as w165,
            w16_7_gpu_delta_runtime as w167,
            w16_8_gpu_resident_runtime as w168,
            w16_9_gpu_integrity_runtime as w169,
        )

        for name in ("_load_cuda_sha256_backend", "_graph_expected_tensor_hashes", "_build_or_load_sidecar"):
            _wrap_helper(w169, name, _STATE["w16_9_helper_calls"])
        # W16.7 replaces W16.5's imported Safetensors loader with this
        # tracked loader at runtime. Wrap the actual function object so the
        # profile captures both Base and Target reference-load calls.
        _wrap_helper(w167, "_tracked_load_safetensors_into_mixed_model", _STATE["helper_calls"])

        c_mode = os.environ.get("RFS_W16_10_C_MODE", "")
        if c_mode in {"baseline_profile", "skip_parameter_init"}:
            from w16_10_c_overlay import install as install_w16_10_c
            install_w16_10_c(w165, _STATE)

        def wrap_stage_run(owner: Any, stage: str) -> None:
            original = owner.run
            if getattr(original, "_w16_10_b_wrapped", False):
                return

            def timed_run(args: Any) -> dict[str, Any]:
                started = time.perf_counter()
                try:
                    return original(args)
                finally:
                    _STATE["stage_wall_seconds"][f"{stage}_run_wall_seconds"] = time.perf_counter() - started

            timed_run._w16_10_b_wrapped = True
            owner.run = timed_run

        # These are the actual nested execution layers used by W16.9.
        # W16.2.run() is not the entry point in this path; W16.5 imports
        # selected W16.2 helper functions directly.
        wrap_stage_run(w165, "w16_5")
        wrap_stage_run(w167, "w16_7")
        wrap_stage_run(w168, "w16_8")

        original_run = w169.run
        if getattr(original_run, "_w16_10_b_wrapped", False):
            return

        def run_wrapped(args: Any) -> dict[str, Any]:
            started = time.perf_counter()
            report = original_run(args)
            _STATE["stage_wall_seconds"]["w16_9_run_wall_seconds"] = time.perf_counter() - started
            phase = {
                "instrumentation": "W16.10-B-python-overlay-v1",
                "process_memory_peak": _process_memory_peak(),
                "w16_5_run_wall_seconds": _STATE["stage_wall_seconds"].get("w16_5_run_wall_seconds"),
                "w16_7_run_wall_seconds": _STATE["stage_wall_seconds"].get("w16_7_run_wall_seconds"),
                "w16_8_run_wall_seconds": _STATE["stage_wall_seconds"].get("w16_8_run_wall_seconds"),
                "w16_9_run_wall_seconds": _STATE["stage_wall_seconds"].get("w16_9_run_wall_seconds"),
                "stage_wall_seconds": dict(_STATE["stage_wall_seconds"]),
                "helper_calls": _STATE["helper_calls"],
                "w16_9_helper_calls": _STATE["w16_9_helper_calls"],
                "reader_open_events": _STATE["reader_events"],
                "w16_10_c_initialization": _STATE.get("w16_10_c"),
                "overlay_installed": _STATE["installed"],
                "python_executable": sys.executable,
                "timing_semantics": [
                    "W16.5, W16.7, W16.8 and W16.9 stage wall timers are nested; do not add them",
                    "reader constructor includes footer/hash and manifest validation; subphase timers are nested",
                    "leaf read/decode includes encoded leaf decode/integrity; do not add these timers",
                    "read_region and read_tensor are inclusive and nested; do not add them to leaf timings",
                    "helper timings may be nested inside W16.5 and outer stage wall timers",
                    "all durations are wall-clock seconds measured by time.perf_counter",
                ],
            }
            report["w16_10_b_phase_timing"] = phase

            # W16.9 writes its report inside original_run(), before this wrapper
            # can append the profiling block. Rewrite the completed report now
            # so the on-disk JSON matches the returned in-memory report.
            report_path = Path(args.report).resolve()
            w167.w165._write_report(
                report_path, report, verbose=bool(getattr(args, "verbose_report", False))
            )
            return report

        run_wrapped._w16_10_b_wrapped = True
        w169.run = run_wrapped

    try:
        _install_reader_probes()
        _install_runtime_probes()
        _install_w16_9_probes()
        _STATE["installed"] = True
        os.environ["RFS_W16_10_B_OVERLAY_INSTALLED"] = "1"
    except Exception as exc:
        os.environ["RFS_W16_10_B_OVERLAY_ERROR"] = f"{type(exc).__name__}: {exc}"
        print(f"W16.10-B instrumentation overlay FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise