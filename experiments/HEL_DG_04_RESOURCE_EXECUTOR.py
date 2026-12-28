from __future__ import annotations

import ctypes
import json
import math
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import quote

from experiments.HEL_DG_01_MODEL import HELDynamicGraph
from experiments.HEL_DG_02_EXECUTOR import (
    DEFERRED_GROWTH_LIMIT,
    EVENT_TABLE,
    HELDG02WorkerGraph,
    _copy_rows,
    _ensure_event_table,
    _merge_one_worker,
    read_base_domain_snapshot,
)


MiB = 1024 * 1024
GiB = 1024 * MiB
MAX_WORKERS = 64


def terminate_process_pool(
    executor: ProcessPoolExecutor,
    *,
    timeout_seconds: float = 10.0,
) -> None:
    """Stop remaining workers promptly on interruption or worker failure.

    Python 3.11 has no public terminate_workers() API. Capture the executor's
    owned process handles before shutdown and terminate only those children.
    The canonical SQLite graph is owned by the parent and is not touched here.
    """
    processes = list((getattr(executor, "_processes", None) or {}).values())
    for process in processes:
        try:
            if process.is_alive():
                process.terminate()
        except (OSError, ValueError):
            pass
    for process in processes:
        try:
            process.join(timeout=max(0.1, float(timeout_seconds)))
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join(timeout=2.0)
        except (OSError, ValueError):
            pass
    executor.shutdown(wait=True, cancel_futures=True)


@dataclass
class ResourcePlan:
    cpu_logical_allowed: int
    cpu_utilization: float
    cpu_available_equivalents: float
    cpu_budget_equivalents: float
    cpu_rate_percent: float
    workers: int
    requested_workers: str
    ram_total_bytes: int
    ram_available_bytes: int
    ram_budget_bytes: int
    commit_total_bytes: int
    commit_available_bytes: int
    commit_budget_bytes: int
    process_private_commit_bytes: int | None
    job_memory_cap_bytes: int
    ram_estimated_per_worker_bytes: int
    sqlite_worker_cache_mib: int
    sqlite_canonical_cache_mib: int
    gpu_available: bool
    gpu_device_index: int | None
    gpu_name: str
    gpu_total_bytes: int
    gpu_free_bytes: int
    gpu_budget_bytes: int
    gpu_batch_rows: int
    enforcement: str
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["warnings"] = list(self.warnings)
        return payload


def _windows_cpu_count() -> int | None:
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.GetProcessAffinityMask.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        kernel32.GetProcessAffinityMask.restype = ctypes.c_int
        process_mask = ctypes.c_size_t()
        system_mask = ctypes.c_size_t()
        ok = kernel32.GetProcessAffinityMask(
            kernel32.GetCurrentProcess(),
            ctypes.byref(process_mask),
            ctypes.byref(system_mask),
        )
        if ok and process_mask.value:
            return int(process_mask.value.bit_count())
    except Exception:
        return None
    return None


def allowed_cpu_count() -> int:
    if os.name == "nt":
        count = _windows_cpu_count()
        if count:
            return count
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            return max(1, len(affinity(0)))
        except OSError:
            pass
    return max(1, int(os.cpu_count() or 1))


def cpu_job_rate_percent(allowed_logical: int, utilization: float, fraction: float) -> float:
    """Convert allowed-core idle budget to Job Object percent of whole host capacity."""
    system_logical = max(
        int(allowed_logical),
        int(os.cpu_count() or allowed_logical),
        1,
    )
    rate = 100.0 * float(fraction) * (
        max(1, int(allowed_logical)) / system_logical
    ) * (1.0 - min(1.0, max(0.0, float(utilization))))
    return min(75.0, max(0.01, rate))


class _FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


def _filetime_value(value: _FILETIME) -> int:
    return (int(value.dwHighDateTime) << 32) | int(value.dwLowDateTime)


def _windows_cpu_sample(interval_seconds: float) -> float | None:
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetSystemTimes.argtypes = [
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
        ]
        kernel32.GetSystemTimes.restype = ctypes.c_int
        idle_a, kernel_a, user_a = _FILETIME(), _FILETIME(), _FILETIME()
        idle_b, kernel_b, user_b = _FILETIME(), _FILETIME(), _FILETIME()
        if not kernel32.GetSystemTimes(
            ctypes.byref(idle_a), ctypes.byref(kernel_a), ctypes.byref(user_a)
        ):
            return None
        time.sleep(interval_seconds)
        if not kernel32.GetSystemTimes(
            ctypes.byref(idle_b), ctypes.byref(kernel_b), ctypes.byref(user_b)
        ):
            return None
        idle = _filetime_value(idle_b) - _filetime_value(idle_a)
        kernel = _filetime_value(kernel_b) - _filetime_value(kernel_a)
        user = _filetime_value(user_b) - _filetime_value(user_a)
        total = kernel + user
        if total <= 0:
            return None
        busy = max(0, total - idle)
        return min(1.0, max(0.0, busy / total))
    except Exception:
        return None


def _linux_cpu_sample(interval_seconds: float) -> float | None:
    def read() -> tuple[int, int] | None:
        try:
            with open("/proc/stat", "r", encoding="ascii") as stream:
                fields = stream.readline().split()[1:]
            values = [int(value) for value in fields]
            idle = values[3] + (values[4] if len(values) > 4 else 0)
            total = sum(values)
            return total, idle
        except (OSError, ValueError, IndexError):
            return None

    first = read()
    if first is None:
        return None
    time.sleep(interval_seconds)
    second = read()
    if second is None:
        return None
    total_delta = second[0] - first[0]
    idle_delta = second[1] - first[1]
    if total_delta <= 0:
        return None
    return min(1.0, max(0.0, (total_delta - idle_delta) / total_delta))


def cpu_utilization(interval_seconds: float = 0.15) -> float:
    sampled = (
        _windows_cpu_sample(interval_seconds)
        if os.name == "nt"
        else _linux_cpu_sample(interval_seconds)
    )
    # Conservative fallback: assume 15% of the machine is already busy.
    return 0.15 if sampled is None else sampled


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _windows_memory_status() -> _MEMORYSTATUSEX | None:
    if os.name != "nt":
        return None
    status = _MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
    kernel32.GlobalMemoryStatusEx.restype = ctypes.c_int
    return status if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None


def physical_memory() -> tuple[int, int]:
    status = _windows_memory_status()
    if status is not None:
        return int(status.ullTotalPhys), int(status.ullAvailPhys)

    if os.path.exists("/proc/meminfo"):
        values: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="ascii") as stream:
            for line in stream:
                parts = line.split()
                if len(parts) >= 2 and parts[0].rstrip(":") in {
                    "MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached"
                }:
                    values[parts[0].rstrip(":")] = int(parts[1]) * 1024
        total = values.get("MemTotal", 0)
        available = values.get(
            "MemAvailable",
            values.get("MemFree", 0) + values.get("Buffers", 0) + values.get("Cached", 0),
        )
        if total > 0:
            return total, min(total, available)

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total_pages = int(os.sysconf("SC_PHYS_PAGES"))
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        return total_pages * page_size, available_pages * page_size
    except (AttributeError, OSError, ValueError):
        return 8 * GiB, 4 * GiB


def committed_memory() -> tuple[int, int]:
    """Return system commit limit and currently available commit, when measurable."""
    status = _windows_memory_status()
    if status is not None and status.ullTotalPageFile > 0:
        return int(status.ullTotalPageFile), int(status.ullAvailPageFile)

    if os.path.exists("/proc/meminfo"):
        values: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="ascii") as stream:
            for line in stream:
                parts = line.split()
                if len(parts) >= 2 and parts[0].rstrip(":") in {
                    "CommitLimit", "Committed_AS"
                }:
                    values[parts[0].rstrip(":")] = int(parts[1]) * 1024
        limit = values.get("CommitLimit", 0)
        committed = values.get("Committed_AS", 0)
        if limit > 0:
            return limit, max(0, limit - committed)

    total, available = physical_memory()
    return total, available


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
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


def current_process_private_commit() -> int | None:
    """Return current private commit, or None if Windows telemetry is unavailable."""
    if os.name != "nt":
        return 0
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
            ctypes.c_uint32,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        counters = _PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        )
        if ok:
            return int(counters.PrivateUsage)
    except Exception:
        return None
    return None


def gpu_memory() -> tuple[bool, int | None, str, int, int, str | None]:
    try:
        import torch
    except Exception as exc:
        return False, None, "", 0, 0, f"PyTorch unavailable: {type(exc).__name__}"

    try:
        if not torch.cuda.is_available():
            return False, None, "", 0, 0, "CUDA unavailable"
        candidates: list[tuple[int, int, str]] = []
        for index in range(torch.cuda.device_count()):
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            name = str(torch.cuda.get_device_properties(index).name)
            candidates.append((int(free_bytes), int(total_bytes), name))
        if not candidates:
            return False, None, "", 0, 0, "No CUDA devices"
        index = max(range(len(candidates)), key=lambda item: candidates[item][0])
        free_bytes, total_bytes, name = candidates[index]
        return True, index, name, total_bytes, free_bytes, None
    except Exception as exc:
        return False, None, "", 0, 0, f"CUDA telemetry failed: {type(exc).__name__}"


def _set_gpu_allocator_cap(device_index: int, budget_bytes: int, total_bytes: int) -> bool:
    if total_bytes <= 0 or budget_bytes <= 0:
        return False
    fraction = float(budget_bytes) / float(total_bytes)
    # Do not round a very small free-memory budget upward to 1% of total VRAM.
    # Such rounding could exceed the requested 75%-of-free-memory ceiling.
    if not 0.01 <= fraction <= 0.75:
        return False
    try:
        import torch

        torch.cuda.set_per_process_memory_fraction(fraction, device=device_index)
        return True
    except Exception:
        return False


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("ControlFlags", ctypes.c_uint32),
        ("CpuRate", ctypes.c_uint32),
    ]


class WindowsResourceJob:
    """Optional hard CPU/commit cap for the trainer process tree on Windows."""

    def __init__(self) -> None:
        self._handle: int | None = None
        self.memory_limit_bytes = 0
        self.status = "soft_admission_only"

    def apply(self, cpu_rate_percent: float, memory_budget_bytes: int) -> str:
        if os.name != "nt":
            self.status = "soft_admission_only_non_windows"
            return self.status
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            create_job = kernel32.CreateJobObjectW
            create_job.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            create_job.restype = ctypes.c_void_p
            kernel32.SetInformationJobObject.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32
            ]
            kernel32.SetInformationJobObject.restype = ctypes.c_int
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.AssignProcessToJobObject.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p
            ]
            kernel32.AssignProcessToJobObject.restype = ctypes.c_int
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_int
            handle = create_job(None, None)
            if not handle:
                raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")

            cpu_info = _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION()
            cpu_info.ControlFlags = 0x1 | 0x4  # ENABLE | HARD_CAP
            cpu_info.CpuRate = int(max(1, min(10000, round(cpu_rate_percent * 100.0))))
            if not kernel32.SetInformationJobObject(
                handle, 15, ctypes.byref(cpu_info), ctypes.sizeof(cpu_info)
            ):
                raise OSError(ctypes.get_last_error(), "Set CPU job limit failed")

            memory_cap_applied = int(memory_budget_bytes) >= 64 * MiB
            memory_info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            if memory_cap_applied:
                memory_info.BasicLimitInformation.LimitFlags = 0x200  # JOB_MEMORY
                memory_info.JobMemoryLimit = int(memory_budget_bytes)
                if not kernel32.SetInformationJobObject(
                    handle, 9, ctypes.byref(memory_info), ctypes.sizeof(memory_info)
                ):
                    raise OSError(ctypes.get_last_error(), "Set memory job limit failed")

            if not kernel32.AssignProcessToJobObject(handle, kernel32.GetCurrentProcess()):
                raise OSError(
                    ctypes.get_last_error(),
                    "AssignProcessToJobObject failed; host may already use an incompatible job",
                )

            self._handle = int(handle)
            self.memory_limit_bytes = (
                int(memory_info.JobMemoryLimit) if memory_cap_applied else 0
            )
            self.status = (
                "windows_job_cpu_and_memory_hard_caps"
                if memory_cap_applied
                else "windows_job_cpu_hard_cap_memory_not_set_before_worker_admission"
            )
        except Exception as exc:
            self.status = f"soft_admission_only ({type(exc).__name__}: {exc})"
            try:
                if "handle" in locals() and handle:
                    close_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                    close_kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
                    close_kernel32.CloseHandle.restype = ctypes.c_int
                    close_kernel32.CloseHandle(ctypes.c_void_p(handle))
            except Exception:
                pass
        return self.status

    def update_limits(self, cpu_rate_percent: float, memory_budget_bytes: int) -> None:
        """Refresh process-tree CPU and RAM hard caps at each batch boundary."""
        if self._handle is None or os.name != "nt":
            return
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32
        ]
        kernel32.SetInformationJobObject.restype = ctypes.c_int
        failures: list[str] = []

        try:
            cpu_info = _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION()
            cpu_info.ControlFlags = 0x1 | 0x4  # ENABLE | HARD_CAP
            cpu_info.CpuRate = int(max(1, min(10000, round(cpu_rate_percent * 100.0))))
            if not kernel32.SetInformationJobObject(
                ctypes.c_void_p(self._handle), 15,
                ctypes.byref(cpu_info), ctypes.sizeof(cpu_info)
            ):
                raise OSError(ctypes.get_last_error(), "Update CPU job limit failed")
        except Exception as exc:
            failures.append(f"cpu_limit_update_failed ({type(exc).__name__}: {exc})")

        if int(memory_budget_bytes) <= 0:
            # Unknown baseline: retain any already-confirmed stricter cap,
            # but do not invent a new committed-memory cap from zero.
            if self.memory_limit_bytes == 0:
                self.status = "windows_job_cpu_hard_cap_memory_baseline_unknown"
        else:
            try:
                if int(memory_budget_bytes) < 64 * MiB:
                    raise MemoryError(
                        "Refusing to set a Windows job memory limit above the current 75% budget."
                    )
                memory_info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                memory_info.BasicLimitInformation.LimitFlags = 0x200  # JOB_MEMORY
                memory_info.JobMemoryLimit = int(memory_budget_bytes)
                if not kernel32.SetInformationJobObject(
                    ctypes.c_void_p(self._handle), 9,
                    ctypes.byref(memory_info), ctypes.sizeof(memory_info)
                ):
                    raise OSError(ctypes.get_last_error(), "Update job memory limit failed")
                self.memory_limit_bytes = int(memory_info.JobMemoryLimit)
            except Exception as exc:
                failures.append(f"memory_limit_update_failed ({type(exc).__name__}: {exc})")

        if failures:
            self.status = "; ".join(failures)
        elif self.memory_limit_bytes > 0:
            self.status = "windows_job_cpu_and_memory_hard_caps"
        else:
            self.status = "windows_job_cpu_hard_cap_memory_not_set"

    def close(self) -> None:
        if self._handle is not None:
            try:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
                kernel32.CloseHandle.restype = ctypes.c_int
                kernel32.CloseHandle(ctypes.c_void_p(self._handle))
            except Exception:
                pass
            self._handle = None


class ResourcePlanner:
    def __init__(self, *, cpu_fraction: float = 0.75, memory_fraction: float = 0.75,
                 gpu_fraction: float = 0.75, maximum_workers: int = MAX_WORKERS) -> None:
        for name, value in (
            ("cpu_fraction", cpu_fraction),
            ("memory_fraction", memory_fraction),
            ("gpu_fraction", gpu_fraction),
        ):
            if not 0.0 < value <= 0.75:
                raise ValueError(f"{name} must be in (0, 0.75]")
        self.cpu_fraction = cpu_fraction
        self.memory_fraction = memory_fraction
        self.gpu_fraction = gpu_fraction
        self.maximum_workers = max(1, int(maximum_workers))
        self.job = WindowsResourceJob()
        self._job_initialized = False

    def plan_batch(
        self,
        documents: Sequence[dict[str, str]],
        *,
        requested_workers: str | int,
        base_database: str | os.PathLike[str],
    ) -> ResourcePlan:
        warnings: list[str] = []
        logical = allowed_cpu_count()
        utilization = cpu_utilization()
        available_equivalents = max(0.25, logical * (1.0 - utilization))
        cpu_total_budget = max(
            1, min(logical, int(round(available_equivalents * self.cpu_fraction)))
        )
        # The Job Object caps the complete process tree, including the coordinator.
        # Do not reserve an artificial single core: workers and reducer run in
        # different phases and the coordinator is already inside the same cap.
        cpu_worker_budget = cpu_total_budget
        cpu_rate_percent = cpu_job_rate_percent(
            logical, utilization, self.cpu_fraction
        )

        ram_total, ram_available = physical_memory()
        ram_budget = int(ram_available * self.memory_fraction)
        commit_total, commit_available = committed_memory()
        commit_budget = int(commit_available * self.memory_fraction)
        process_private_commit = current_process_private_commit()
        # JobMemoryLimit is an absolute job-wide commit ceiling, so include
        # the Python coordinator's existing private commit plus the additional
        # free-commit budget admitted for this training job.
        if os.name == "nt" and process_private_commit is None:
            job_memory_cap = 0
            warnings.append(
                "Could not measure coordinator private commit; Windows Job Object "
                "commit cap is disabled and physical-RAM worker admission remains active."
            )
        else:
            job_memory_cap = int(process_private_commit or 0) + commit_budget
        if os.name == "nt" and documents and commit_budget < 64 * MiB:
            raise MemoryError(
                "Less than 64 MiB of the 75% free-commit budget is available; "
                "refusing to start another Windows worker batch."
            )
        try:
            base_bytes = Path(base_database).stat().st_size
        except OSError:
            base_bytes = 0
            warnings.append("Could not inspect canonical database size")

        largest_document = max(
            (len(str(item.get("text", "")).encode("utf-8")) for item in documents),
            default=0,
        )
        # Workers use a read-only shared feature-weight database: this estimate
        # deliberately excludes the multi-million-row feature_weights table copy.
        estimated_seed = min(128 * MiB, base_bytes // 8)
        per_worker = max(
            384 * MiB,
            256 * MiB + estimated_seed + largest_document * 20,
        )
        coordinator_reserve = min(512 * MiB, max(128 * MiB, ram_budget // 8))
        usable_worker_ram = max(0, ram_budget - coordinator_reserve)
        ram_worker_budget = int(usable_worker_ram // max(1, per_worker))
        if ram_worker_budget < 1 and documents:
            raise MemoryError(
                "Available RAM is below the 75% admission budget needed for one worker. "
                "Free RAM or reduce the size of the next documents."
            )

        if str(requested_workers).lower() == "auto":
            requested_cap = self.maximum_workers
            requested_label = "auto"
        else:
            requested_cap = int(requested_workers)
            if requested_cap <= 0:
                raise ValueError("workers must be 'auto' or a positive integer")
            requested_label = str(requested_cap)

        worker_count = min(
            self.maximum_workers,
            requested_cap,
            cpu_worker_budget,
            max(1, ram_worker_budget),
            max(1, len(documents)),
        ) if documents else 0

        if documents and worker_count < 1:
            raise MemoryError("Resource planner could not admit a worker")
        if worker_count < min(requested_cap, len(documents)):
            warnings.append(
                "Worker count reduced by live CPU/RAM budget; plan is refreshed for each batch"
            )

        worker_ram_slice = usable_worker_ram // max(1, worker_count)
        cache_per_worker = (
            max(8, min(32, int(worker_ram_slice // (8 * MiB))))
            if worker_count else 8
        )
        canonical_cache = max(32, min(256, int(ram_budget // (4 * MiB))))

        gpu_ok, gpu_index, gpu_name, gpu_total, gpu_free, gpu_warning = gpu_memory()
        gpu_budget = int(gpu_free * self.gpu_fraction) if gpu_ok else 0
        gpu_enabled = bool(gpu_ok and gpu_budget >= 128 * MiB)
        if gpu_ok and not gpu_enabled:
            gpu_warning = "CUDA detected but less than 128 MiB is available inside the 75% budget"
        if gpu_warning:
            warnings.append(gpu_warning)

        # Arrays are processed in bounded chunks; the cap is conservative for
        # both CUDA tensors and host-side sqlite row materialization.
        gpu_rows = (
            max(16_384, min(1_048_576, gpu_budget // 64))
            if gpu_enabled else 0
        )

        plan = ResourcePlan(
            cpu_logical_allowed=logical,
            cpu_utilization=round(utilization, 4),
            cpu_available_equivalents=round(available_equivalents, 3),
            cpu_budget_equivalents=round(cpu_total_budget, 3),
            cpu_rate_percent=round(cpu_rate_percent, 2),
            workers=worker_count,
            requested_workers=requested_label,
            ram_total_bytes=ram_total,
            ram_available_bytes=ram_available,
            ram_budget_bytes=ram_budget,
            commit_total_bytes=commit_total,
            commit_available_bytes=commit_available,
            commit_budget_bytes=commit_budget,
            process_private_commit_bytes=process_private_commit,
            job_memory_cap_bytes=job_memory_cap,
            ram_estimated_per_worker_bytes=per_worker,
            sqlite_worker_cache_mib=cache_per_worker,
            sqlite_canonical_cache_mib=canonical_cache,
            gpu_available=gpu_enabled,
            gpu_device_index=gpu_index if gpu_enabled else None,
            gpu_name=gpu_name if gpu_enabled else "",
            gpu_total_bytes=gpu_total,
            gpu_free_bytes=gpu_free,
            gpu_budget_bytes=gpu_budget if gpu_enabled else 0,
            gpu_batch_rows=int(gpu_rows),
            enforcement=self.job.status,
            warnings=tuple(warnings),
        )

        if gpu_enabled and gpu_index is not None:
            if not _set_gpu_allocator_cap(gpu_index, gpu_budget, gpu_total):
                plan.gpu_available = False
                plan.gpu_device_index = None
                plan.gpu_budget_bytes = 0
                plan.gpu_batch_rows = 0
                plan.warnings += ("PyTorch CUDA allocator cap unavailable; using CPU relation backend",)

        if not self._job_initialized:
            self.job.apply(cpu_rate_percent, job_memory_cap)
            self._job_initialized = True
        else:
            self.job.update_limits(cpu_rate_percent, job_memory_cap)
        plan.enforcement = self.job.status
        if "cpu_limit_update_failed" in plan.enforcement:
            raise RuntimeError(
                "Windows failed to refresh the process-tree CPU cap; "
                "refusing to start another worker batch."
            )
        if self.job._handle is not None:
            if job_memory_cap == 0 and self.job.memory_limit_bytes > 0:
                raise RuntimeError(
                    "Windows coordinator commit baseline is unknown while an older "
                    "Job Object memory cap is active; refusing an unverified next batch."
                )
            if (
                job_memory_cap > 0
                and self.job.memory_limit_bytes > job_memory_cap
            ):
                raise RuntimeError(
                    "Windows could not lower the existing Job Object committed-memory "
                    "cap to the current 75% budget; refusing to begin another batch."
                )
            if self.job.memory_limit_bytes == 0:
                plan.warnings += (
                    "Windows Job Object committed-memory cap is not active; "
                    "worker admission uses physical RAM estimates only.",
                )
        if documents and self.job._handle is None:
            # Without a Windows process-tree hard cap, fall back to a
            # conservative whole-core count. Never round the soft fallback
            # above 75% of estimated idle logical CPUs.
            soft_cpu_workers = int(
                math.floor(available_equivalents * self.cpu_fraction)
            )
            if soft_cpu_workers < 1:
                raise RuntimeError(
                    "Windows Job Object CPU hard cap is unavailable and less than "
                    "one logical CPU fits the 75% idle budget; refusing an "
                    "unbounded worker process."
                )
            if plan.workers > soft_cpu_workers:
                plan.workers = soft_cpu_workers
                plan.cpu_budget_equivalents = float(soft_cpu_workers)
                plan.warnings += (
                    "Windows Job Object hard cap unavailable; worker count "
                    "reduced to floor(75% of currently idle logical CPUs).",
                )
        if documents and self.job._handle is not None:
            if self.job.memory_limit_bytes < job_memory_cap:
                plan.warnings += (
                    "Windows Job Object committed-memory cap was not confirmed; "
                    "physical-RAM worker admission remains active.",
                )
        return plan

    def refresh_memory(self, plan: ResourcePlan) -> ResourcePlan:
        """Refresh CPU, RAM and VRAM budgets without changing this batch's worker count."""
        utilization = cpu_utilization()
        plan.cpu_utilization = round(utilization, 4)
        plan.cpu_available_equivalents = round(
            max(0.25, plan.cpu_logical_allowed * (1.0 - utilization)), 3
        )
        plan.cpu_budget_equivalents = round(
            max(
                1,
                min(
                    plan.cpu_logical_allowed,
                    int(round(plan.cpu_available_equivalents * self.cpu_fraction)),
                ),
            ),
            3,
        )
        plan.cpu_rate_percent = round(
            cpu_job_rate_percent(
                plan.cpu_logical_allowed, utilization, self.cpu_fraction
            ),
            2,
        )
        ram_total, ram_available = physical_memory()
        plan.ram_total_bytes = ram_total
        plan.ram_available_bytes = ram_available
        plan.ram_budget_bytes = int(ram_available * self.memory_fraction)
        commit_total, commit_available = committed_memory()
        plan.commit_total_bytes = commit_total
        plan.commit_available_bytes = commit_available
        plan.commit_budget_bytes = int(commit_available * self.memory_fraction)
        plan.process_private_commit_bytes = current_process_private_commit()
        if os.name == "nt" and plan.process_private_commit_bytes is None:
            plan.job_memory_cap_bytes = 0
            plan.warnings += (
                "Could not measure coordinator private commit; Windows Job Object "
                "commit cap is disabled and physical-RAM worker admission remains active.",
            )
        else:
            plan.job_memory_cap_bytes = (
                int(plan.process_private_commit_bytes or 0) + plan.commit_budget_bytes
            )
        if os.name == "nt" and plan.commit_budget_bytes < 64 * MiB:
            raise MemoryError(
                "Less than 64 MiB of the current 75% free-commit budget is available."
            )
        self.job.update_limits(plan.cpu_rate_percent, plan.job_memory_cap_bytes)
        plan.enforcement = self.job.status
        if "cpu_limit_update_failed" in plan.enforcement:
            raise RuntimeError(
                "Windows failed to refresh the process-tree CPU cap before reducer; "
                "the current batch will remain uncommitted and can be replayed."
            )
        if self.job._handle is not None:
            if (
                plan.job_memory_cap_bytes == 0
                and self.job.memory_limit_bytes > 0
            ):
                raise RuntimeError(
                    "Windows coordinator commit baseline became unknown while a prior "
                    "Job Object memory cap was active; current batch remains uncommitted."
                )
            if (
                plan.job_memory_cap_bytes > 0
                and self.job.memory_limit_bytes > plan.job_memory_cap_bytes
            ):
                raise RuntimeError(
                    "Windows could not lower the Job Object committed-memory cap "
                    "before reducer; the current batch remains uncommitted."
                )
            if self.job.memory_limit_bytes == 0:
                plan.warnings += (
                    "Windows Job Object committed-memory cap is not active; "
                    "physical RAM worker admission remains the fallback.",
                )

        gpu_ok, gpu_index, gpu_name, gpu_total, gpu_free, gpu_warning = gpu_memory()
        gpu_budget = int(gpu_free * self.gpu_fraction) if gpu_ok else 0
        gpu_enabled = bool(gpu_ok and gpu_budget >= 128 * MiB)
        allocator_warning = None
        if gpu_enabled and gpu_index is not None:
            if not _set_gpu_allocator_cap(gpu_index, gpu_budget, gpu_total):
                gpu_enabled = False
                allocator_warning = "PyTorch CUDA allocator cap unavailable; CPU fallback selected"
        plan.gpu_available = gpu_enabled
        plan.gpu_device_index = gpu_index if gpu_enabled else None
        plan.gpu_name = gpu_name if gpu_enabled else ""
        plan.gpu_total_bytes = gpu_total
        plan.gpu_free_bytes = gpu_free
        plan.gpu_budget_bytes = gpu_budget if gpu_enabled else 0
        plan.gpu_batch_rows = (
            max(16_384, min(1_048_576, gpu_budget // 64))
            if gpu_enabled else 0
        )
        warnings = [item for item in plan.warnings if not item.startswith("CUDA")]
        if gpu_warning:
            warnings.append(gpu_warning)
        if allocator_warning:
            warnings.append(allocator_warning)
        if gpu_ok and not gpu_enabled and not gpu_warning and not allocator_warning:
            warnings.append("CUDA detected but insufficient free VRAM inside the 75% budget")
        plan.warnings = tuple(warnings)
        return plan

    def close(self) -> None:
        self.job.close()


def _configure_sqlite(
    connection: sqlite3.Connection, cache_mib: int, *, read_only: bool = False
) -> None:
    connection.execute(f"PRAGMA cache_size=-{max(8, int(cache_mib)) * 1024}")
    if not read_only:
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("PRAGMA synchronous=NORMAL")


class HELDG04WorkerGraph(HELDG02WorkerGraph):
    """DG04 worker: mutable private delta DB + shared read-only base weights."""

    def __init__(
        self,
        database_path: str | os.PathLike[str],
        *,
        worker_index: int,
        base_feature_database: str | os.PathLike[str],
        cache_mib: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(database_path, worker_index=worker_index, **kwargs)
        base_path = Path(base_feature_database).resolve(strict=True)
        uri = "file:" + quote(base_path.as_posix(), safe="/:") + "?mode=ro"
        self._base_feature_connection = sqlite3.connect(uri, uri=True)
        self._base_feature_connection.row_factory = sqlite3.Row
        self._base_feature_connection.execute("PRAGMA query_only=ON")
        _configure_sqlite(self._base_feature_connection, cache_mib, read_only=True)
        _configure_sqlite(self.connection, cache_mib)

    def _feature_weight(
        self, domain_id: int, role: str, feature_id: int
    ) -> float | None:
        row = self._base_feature_connection.execute(
            "SELECT weight FROM feature_weights WHERE domain_id=? AND role=? "
            "AND feature_domain_id=?",
            (int(domain_id), str(role), int(feature_id)),
        ).fetchone()
        return None if row is None else float(row["weight"])

    def close(self) -> None:
        try:
            super().close()
        finally:
            connection = getattr(self, "_base_feature_connection", None)
            if connection is not None:
                connection.close()
                self._base_feature_connection = None


def create_worker_seed_shared(
    base_database: str | os.PathLike[str],
    worker_database: str | os.PathLike[str],
    model_args: dict[str, Any],
    cache_mib: int,
) -> str:
    """Copy only mutable graph indexes; feature_weights remain in shared read-only DB."""
    base_path = Path(base_database).resolve(strict=True)
    worker_path = Path(worker_database).expanduser().resolve()
    worker_path.parent.mkdir(parents=True, exist_ok=True)
    worker_path.unlink(missing_ok=True)
    for suffix in ("-wal", "-shm"):
        Path(str(worker_path) + suffix).unlink(missing_ok=True)

    source_uri = "file:" + quote(base_path.as_posix(), safe="/:") + "?mode=ro"
    source = sqlite3.connect(source_uri, uri=True)
    source.row_factory = sqlite3.Row
    source.execute("PRAGMA query_only=ON")
    _configure_sqlite(source, cache_mib, read_only=True)
    try:
        with HELDynamicGraph(worker_path, **model_args) as target_model:
            target = target_model.connection
            _configure_sqlite(target, cache_mib)
            target.execute("DELETE FROM meta")
            _copy_rows(source, target, "meta", ("key", "value"))
            _copy_rows(
                source, target, "domains",
                (
                    "domain_id", "kind", "label", "language", "status",
                    "support_count", "created_epoch", "created_at",
                ),
                query=(
                    "SELECT domain_id,kind,label,language,status,support_count,"
                    "created_epoch,created_at FROM domains "
                    "WHERE kind NOT LIKE 'context.%' ORDER BY domain_id"
                ),
            )
            _copy_rows(
                source, target, "surface_index",
                ("language", "normalized", "surface_domain_id"),
            )
            _copy_rows(
                source, target, "senses",
                ("sense_id", "surface_domain_id", "ordinal", "support_count", "status"),
            )
            _copy_rows(
                source, target, "composites",
                (
                    "left_domain_id", "right_domain_id", "composite_domain_id",
                    "depth", "support_count", "source_count",
                ),
            )
            _copy_rows(
                source, target, "sense_candidates",
                (
                    "candidate_id", "surface_domain_id", "left_domain_id",
                    "right_domain_id", "support_count", "status",
                    "promoted_sense_id", "context_signature",
                ),
            )
            _copy_rows(
                source, target, "sense_candidate_sources",
                ("candidate_id", "source_id"),
            )
            target.commit()
    finally:
        source.close()
    return str(worker_path)


def _seed_worker_entry(
    worker_index: int,
    base_database: str,
    worker_database: str,
    model_args: dict[str, Any],
    cache_mib: int,
) -> tuple[int, str]:
    started = time.perf_counter()
    path = create_worker_seed_shared(
        base_database, worker_database, model_args, cache_mib
    )
    return worker_index, f"{Path(path).stat().st_size}:{time.perf_counter() - started:.2f}"


def process_worker_document(
    worker_index: int,
    input_path: str,
    database_path: str,
    base_feature_database: str,
    epoch: int,
    model_args: dict[str, Any],
    cache_mib: int,
) -> dict[str, Any]:
    input_file = Path(input_path)
    database_file = Path(database_path)
    started = time.perf_counter()
    totals = {
        "documents": 0,
        "paragraphs": 0,
        "sentences": 0,
        "surface_occurrences": 0,
        "composite_units": 0,
    }
    print(
        f"worker_start id={worker_index} pid={os.getpid()} "
        f"input={input_file.name} shared_base_weights=True",
        flush=True,
    )
    with HELDG04WorkerGraph(
        database_file,
        worker_index=worker_index,
        base_feature_database=base_feature_database,
        cache_mib=cache_mib,
        **model_args,
    ) as model:
        with input_file.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                language = str(item["language"])
                source_id = str(item["source_id"])
                source_sha256 = str(item["source_sha256"])
                text = str(item["text"])
                document_started = time.perf_counter()
                print(
                    f"worker_document_start worker={worker_index} "
                    f"lang={language} bytes={len(text.encode('utf-8'))} "
                    f"source={source_id[:120]}",
                    flush=True,
                )

                def report_progress(event: dict[str, Any]) -> None:
                    if event.get("event") != "sentence_progress":
                        return
                    sentence_count = int(event.get("sentences_completed", 0))
                    if sentence_count and sentence_count % 250 == 0:
                        print(
                            f"worker_document_progress worker={worker_index} "
                            f"lang={language} paragraph={event['paragraph']} "
                            f"sentences={sentence_count} "
                            f"surfaces={event['surface_occurrences']}",
                            flush=True,
                        )

                result = model.ingest_document(
                    language=language,
                    source_id=source_id,
                    source_sha256=source_sha256,
                    text=text,
                    epoch=epoch,
                    progress_callback=report_progress,
                )
                totals["documents"] += 1
                for key in (
                    "paragraphs", "sentences", "surface_occurrences", "composite_units"
                ):
                    totals[key] += int(result[key])
                print(
                    f"worker_document_complete worker={worker_index} "
                    f"lang={language} sentences={result['sentences']} "
                    f"surfaces={result['surface_occurrences']} "
                    f"elapsed={time.perf_counter() - document_started:.1f}s",
                    flush=True,
                )
        model.connection.commit()
        model.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        model.connection.commit()

    totals["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    print(
        f"worker_complete id={worker_index} pid={os.getpid()} "
        f"documents={totals['documents']} sentences={totals['sentences']} "
        f"surfaces={totals['surface_occurrences']} "
        f"elapsed={totals['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return totals


def merge_worker_shards_with_progress(
    model: HELDynamicGraph,
    worker_databases: Sequence[str | os.PathLike[str]],
    *,
    epoch: int,
    log: Callable[[str], None],
) -> None:
    base_domain_ids, base_support_counts = read_base_domain_snapshot(
        model.database_path
    )
    _ensure_event_table(model.connection)
    for shard_id, path in enumerate(worker_databases):
        started = time.perf_counter()
        log(f"reducer_worker_start id={shard_id} path={Path(path).name}")
        _merge_one_worker(
            model,
            Path(path),
            epoch=epoch,
            base_domain_ids=base_domain_ids,
            base_support_counts=base_support_counts,
            shard_id=shard_id,
            progress_callback=(
                lambda stage, count, total, sid=shard_id: log(
                    f"reducer_progress worker={sid} stage={stage} "
                    f"rows={count}/{total}"
                )
            ),
        )
        log(
            f"reducer_worker_complete id={shard_id} "
            f"elapsed={time.perf_counter() - started:.1f}s"
        )


def _cpu_relation_update(
    weights: Any, positive: Any, negative: Any, total: Any, learning_rate: float,
    l2: float,
) -> Any:
    import numpy as np

    clipped = np.clip(weights, -40.0, 40.0)
    probability = 1.0 / (1.0 + np.exp(-clipped))
    gradient = (
        positive * (1.0 - probability) - negative * probability
    ) / np.maximum(total, 1.0) - l2 * weights
    return np.clip(weights + learning_rate * gradient, -8.0, 8.0).astype(np.float32)


def apply_relation_events_resource_aware(
    model: HELDynamicGraph,
    plan: ResourcePlan,
    *,
    log: Callable[[str], None],
) -> tuple[int, str]:
    """Chunked sparse gradient: CUDA when budgeted, NumPy CPU fallback otherwise."""
    import numpy as np

    connection = model.connection
    connection.execute(
        f"CREATE INDEX IF NOT EXISTS idx_dg04_relation_reduce "
        f"ON {EVENT_TABLE}(domain_id,role,feature_domain_id,shard_id)"
    )
    connection.execute(
        """
        CREATE TEMP TABLE IF NOT EXISTS dg04_event_batch (
            domain_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            feature_domain_id INTEGER NOT NULL,
            positive_mass REAL NOT NULL,
            negative_mass REAL NOT NULL,
            positive_count INTEGER NOT NULL,
            negative_count INTEGER NOT NULL,
            PRIMARY KEY(domain_id,role,feature_domain_id)
        ) WITHOUT ROWID
        """
    )
    connection.execute("DELETE FROM temp.dg04_event_batch")

    # The upper bound reflects Python sqlite-row + NumPy materialization,
    # not VRAM alone; GPU arrays remain chunked well below their free-memory cap.
    ram_chunk_rows = max(16_384, min(524_288, plan.ram_budget_bytes // 512))
    batch_rows = (
        min(ram_chunk_rows, max(16_384, int(plan.gpu_batch_rows)))
        if plan.gpu_available
        else ram_chunk_rows
    )
    backend = "cpu_numpy"
    torch = None
    device = None
    if plan.gpu_available and plan.gpu_device_index is not None:
        try:
            import torch as torch_module
            torch = torch_module
            device = torch.device(f"cuda:{plan.gpu_device_index}")
            torch.cuda.set_device(plan.gpu_device_index)
            backend = f"cuda:{plan.gpu_device_index}"
        except Exception as exc:
            torch = None
            device = None
            backend = "cpu_numpy"
            log(f"gpu_relation_backend_fallback reason={type(exc).__name__}: {exc}")

    log(
        f"relation_update_start backend={backend} chunk_rows={batch_rows} "
        f"gpu_budget_mib={plan.gpu_budget_bytes // MiB} "
        f"ram_budget_mib={plan.ram_budget_bytes // MiB}"
    )
    cursor = connection.execute(
        f"""
        SELECT domain_id,role,feature_domain_id,
               SUM(positive_mass),SUM(negative_mass),
               SUM(positive_count),SUM(negative_count)
        FROM {EVENT_TABLE}
        GROUP BY domain_id,role,feature_domain_id
        ORDER BY domain_id,role,feature_domain_id
        """
    )
    placeholders = ",".join("?" for _ in range(7))
    insert_temp = (
        "INSERT INTO temp.dg04_event_batch("
        "domain_id,role,feature_domain_id,positive_mass,negative_mass,"
        "positive_count,negative_count) VALUES(" + placeholders + ")"
    )
    join_sql = """
        SELECT e.domain_id,e.role,e.feature_domain_id,
               e.positive_mass,e.negative_mass,e.positive_count,e.negative_count,
               COALESCE(w.weight,0.0)
        FROM temp.dg04_event_batch e
        LEFT JOIN feature_weights w
          ON w.domain_id=e.domain_id AND w.role=e.role
         AND w.feature_domain_id=e.feature_domain_id
        ORDER BY e.domain_id,e.role,e.feature_domain_id
    """
    upsert_sql = """
        INSERT INTO feature_weights(
            domain_id,role,feature_domain_id,weight,positive_count,negative_count
        ) VALUES(?,?,?,?,?,?)
        ON CONFLICT(domain_id,role,feature_domain_id) DO UPDATE SET
            weight=excluded.weight,
            positive_count=feature_weights.positive_count+excluded.positive_count,
            negative_count=feature_weights.negative_count+excluded.negative_count
    """

    updated = 0
    chunks = 0
    try:
        while True:
            aggregated = cursor.fetchmany(batch_rows)
            if not aggregated:
                break
            connection.executemany(insert_temp, aggregated)
            rows = connection.execute(join_sql).fetchall()
            count = len(rows)
            if not count:
                connection.execute("DELETE FROM temp.dg04_event_batch")
                continue

            keys = [
                (int(row[0]), str(row[1]), int(row[2]))
                for row in rows
            ]
            positive_mass = np.fromiter(
                (float(row[3]) for row in rows), dtype=np.float32, count=count
            )
            negative_mass = np.fromiter(
                (float(row[4]) for row in rows), dtype=np.float32, count=count
            )
            positive_count = np.fromiter(
                (int(row[5]) for row in rows), dtype=np.int64, count=count
            )
            negative_count = np.fromiter(
                (int(row[6]) for row in rows), dtype=np.int64, count=count
            )
            weights = np.fromiter(
                (float(row[7]) for row in rows), dtype=np.float32, count=count
            )
            total = positive_count + negative_count

            new_weights = None
            if torch is not None and device is not None:
                try:
                    wt = torch.from_numpy(weights).to(device=device)
                    pos = torch.from_numpy(positive_mass).to(device=device)
                    neg = torch.from_numpy(negative_mass).to(device=device)
                    denom = torch.from_numpy(total.astype(np.float32, copy=False)).to(device=device)
                    probability = torch.sigmoid(wt)
                    gradient = (
                        pos * (1.0 - probability) - neg * probability
                    ) / torch.clamp(denom, min=1.0) - model.l2 * wt
                    new_weights = (
                        torch.clamp(wt + model.learning_rate * gradient, -8.0, 8.0)
                        .to(device="cpu")
                        .numpy()
                    )
                    del wt, pos, neg, denom, probability, gradient
                except Exception as exc:
                    log(
                        f"gpu_relation_chunk_fallback chunk={chunks + 1} "
                        f"reason={type(exc).__name__}: {exc}"
                    )
                    torch = None
                    device = None
                    backend = "cpu_numpy_fallback"
                    new_weights = None

            if new_weights is None:
                new_weights = _cpu_relation_update(
                    weights, positive_mass, negative_mass, total,
                    model.learning_rate, model.l2,
                )

            updates = [
                (
                    key[0], key[1], key[2], float(new_weights[index]),
                    int(positive_count[index]), int(negative_count[index]),
                )
                for index, key in enumerate(keys)
            ]
            connection.executemany(upsert_sql, updates)
            connection.execute("DELETE FROM temp.dg04_event_batch")
            updated += count
            chunks += 1
            if chunks == 1 or chunks % 4 == 0:
                log(
                    f"relation_update_progress backend={backend} "
                    f"updated={updated} chunks={chunks}"
                )
            del rows, keys, positive_mass, negative_mass, positive_count
            del negative_count, weights, total, new_weights, updates

    except Exception:
        # Keep the canonical transaction fail-closed; caller rolls it back.
        raise
    else:
        connection.execute(f"DELETE FROM {EVENT_TABLE}")
        connection.execute("DROP TABLE IF EXISTS temp.dg04_event_batch")
    finally:
        if torch is not None and device is not None:
            try:
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            except Exception:
                pass

    log(
        f"relation_update_complete backend={backend} "
        f"updated={updated} chunks={chunks}"
    )
    return updated, backend


def seed_worker_pool(
    base_database: str | os.PathLike[str],
    worker_databases: Sequence[str | os.PathLike[str]],
    model_args: dict[str, Any],
    *,
    workers: int,
    cache_mib: int,
    log: Callable[[str], None],
) -> None:
    futures = {}
    executor = ProcessPoolExecutor(
        max_workers=min(workers, len(worker_databases)),
        mp_context=get_context("spawn"),
    )
    try:
        for index, worker_database in enumerate(worker_databases):
            future = executor.submit(
                _seed_worker_entry,
                index,
                str(base_database),
                str(worker_database),
                model_args,
                cache_mib,
            )
            futures[future] = index
        for future in as_completed(futures):
            index, detail = future.result()
            size, elapsed = detail.split(":", 1)
            log(
                f"worker_seed_ready id={index} bytes={int(size)} "
                f"elapsed={float(elapsed):.2f}s shared_feature_weights=True"
            )
    except BaseException:
        terminate_process_pool(executor)
        raise
    else:
        executor.shutdown(wait=True)
