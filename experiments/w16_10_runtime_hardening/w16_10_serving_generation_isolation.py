"""Isolated W16.10-D serving-generation isolation prototype.

Stdlib-only architecture probe. It does not import or modify RFS2/PyTorch.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition, Lock, RLock
from typing import Any, Callable, Optional
import weakref
from uuid import uuid4


class ServingError(RuntimeError): pass
class StaleBase(ServingError): pass
class BuildCancelled(ServingError): pass
class RuntimeClosed(ServingError): pass
class CacheAlias(ServingError): pass
class LeaseClosed(ServingError): pass
class VerificationFailed(ServingError): pass


@dataclass(frozen=True)
class ServingArtifact:
    version: str
    model: Any
    executor: Any
    kv_cache_factory: Callable[[], Any]
    fingerprint: str
    dispose_model: Optional[Callable[[Any], None]] = None
    dispose_cache: Optional[Callable[[Any], None]] = None
    dispose_staging: Optional[Callable[[Any], None]] = None


@dataclass(frozen=True)
class GenerationInfo:
    generation_id: int
    version: str
    fingerprint: str
    request_leases: int
    build_pins: int
    retired: bool
    cleanup_pending: bool = False


@dataclass
class _Record:
    generation_id: int
    artifact: ServingArtifact
    requests: int = 0
    builders: int = 0
    retired: bool = False
    disposing: bool = False
    cleanup_error: Optional[str] = None


@dataclass
class _Build:
    build_id: str
    base_id: int
    target: str
    active: bool = True
    workers: int = 0
    cancel_requested: bool = False
    publishing: bool = False


class RequestLease:
    def __init__(self, runtime: "ServingGenerationRuntime", generation_id: int,
                 artifact: ServingArtifact, cache: Any):
        self._runtime = runtime
        self.generation_id = generation_id
        self.artifact = artifact
        self.kv_cache = cache
        self._closed = False
        self._close_lock = Lock()

    @property
    def closed(self) -> bool:
        with self._close_lock:
            return self._closed

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            # A cache cleanup failure keeps the Generation pin. The caller may retry
            # close(); retiring the model while a cache may still reference it is unsafe.
            if self.artifact.dispose_cache is not None:
                self.artifact.dispose_cache(self.kv_cache)
            self._closed = True
            self._runtime._release_request(self.generation_id, self.kv_cache)

    def __enter__(self) -> "RequestLease":
        with self._close_lock:
            if self._closed:
                raise LeaseClosed("request lease is closed")
            return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class BuildTicket:
    def __init__(self, runtime: "ServingGenerationRuntime", build_id: str):
        self._runtime = runtime
        self.build_id = build_id

    @property
    def base(self) -> ServingArtifact:
        return self._runtime._build_base(self.build_id)

    @property
    def base_generation_id(self) -> int:
        with self._runtime._cv:
            build = self._runtime._builds.get(self.build_id)
            if build is None or not build.active or build.cancel_requested or build.publishing:
                raise BuildCancelled("build ticket is no longer available")
            return build.base_id

    def publish(self, candidate: ServingArtifact,
                verifier: Callable[[ServingArtifact], bool]) -> int:
        return self._runtime._publish(self.build_id, candidate, verifier)

    def cancel(self) -> None:
        self._runtime._cancel_build(self.build_id)

    def work(self):
        """Pin the Base while a builder worker reads it; always use as a context manager."""
        return self._runtime._build_work(self.build_id)

    def checkpoint(self) -> None:
        self._runtime._build_checkpoint(self.build_id)

    def __enter__(self) -> "BuildTicket":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cancel()


class ServingGenerationRuntime:
    """Process-local CAS publication with request/build pins and per-request KV cache.

    Treat every published model, executor and tensor storage as immutable.
    Build Target privately; never mutate a published model in place.
    """
    def __init__(self, initial: ServingArtifact):
        self._cv = Condition(RLock())
        self._active: Optional[int] = 0
        self._records = {0: _Record(0, initial)}
        self._next_generation = 1
        self._builds: dict[str, _Build] = {}
        self._closed = False
        self._active_cache_objects: dict[int, Any] = {}
        self._weak_cache_refs: dict[int, Any] = {}
        self._staging_pending: dict[str, ServingArtifact] = {}

    @property
    def active_generation_id(self) -> int:
        with self._cv:
            if self._active is None:
                raise RuntimeClosed("there is no active generation")
            return self._active

    @property
    def active_version(self) -> str:
        with self._cv:
            if self._active is None:
                raise RuntimeClosed("there is no active generation")
            return self._records[self._active].artifact.version

    def begin_build(self, target: str,
                    expected_generation_id: Optional[int] = None) -> BuildTicket:
        if not isinstance(target, str) or not target.strip():
            raise ValueError("target version is required")
        with self._cv:
            if self._closed or self._active is None:
                raise RuntimeClosed("runtime is closed")
            base_id = self._active if expected_generation_id is None else expected_generation_id
            rec = self._records.get(base_id)
            if rec is None or rec.retired or base_id != self._active:
                raise StaleBase(f"requested Base generation {base_id} is not active")
            rec.builders += 1
            bid = "rfs2-build-" + uuid4().hex
            self._builds[bid] = _Build(bid, base_id, target)
            return BuildTicket(self, bid)

    def _build_base(self, build_id: str) -> ServingArtifact:
        with self._cv:
            build = self._builds.get(build_id)
            if build is None or not build.active or build.cancel_requested or build.publishing:
                raise BuildCancelled("build ticket is no longer available")
            return self._records[build.base_id].artifact

    @contextmanager
    def _build_work(self, build_id: str):
        with self._cv:
            build = self._builds.get(build_id)
            if build is None or not build.active or build.cancel_requested or build.publishing:
                raise BuildCancelled("build was cancelled or publication has started")
            build.workers += 1
            base = self._records[build.base_id].artifact
        retire_id = None
        try:
            yield base
        finally:
            with self._cv:
                build = self._builds.get(build_id)
                if build is not None:
                    build.workers -= 1
                    if build.workers < 0:
                        raise ServingError("build worker counter underflow")
                    if build.cancel_requested and build.workers == 0:
                        retire_id = build.base_id
                        self._release_builder_locked(build)
                        self._builds.pop(build_id, None)
                self._cv.notify_all()
            if retire_id is not None:
                self._try_retire(retire_id)

    def _build_checkpoint(self, build_id: str) -> None:
        with self._cv:
            build = self._builds.get(build_id)
            if build is None or not build.active or build.cancel_requested:
                raise BuildCancelled("build cancellation observed at checkpoint")

    def acquire_request(self) -> RequestLease:
        with self._cv:
            if self._closed or self._active is None:
                raise RuntimeClosed("runtime is closed")
            gid = self._active
            rec = self._records[gid]
            rec.requests += 1
            artifact = rec.artifact
        cache = None
        registered = False
        try:
            cache = artifact.kv_cache_factory()
            if cache is None:
                raise CacheAlias("KV-cache factory returned None")
            with self._cv:
                cache_id = id(cache)
                active_cache = self._active_cache_objects.get(cache_id)
                if active_cache is cache:
                    raise CacheAlias("KV-cache object is already active in another request")
                previous_ref = self._weak_cache_refs.get(cache_id)
                if previous_ref is not None and previous_ref() is cache:
                    raise CacheAlias("KV-cache factory reused a live cache object")

                owner_ref = weakref.ref(self)
                def forget_cache(reference, cache_id=cache_id, owner_ref=owner_ref):
                    owner = owner_ref()
                    if owner is not None:
                        owner._forget_weak_cache(cache_id, reference)
                try:
                    cache_ref = weakref.ref(cache, forget_cache)
                except TypeError:
                    # Non-weakrefable cache types are guarded for concurrent reuse.
                    # Their factory must still guarantee a fresh object per request.
                    cache_ref = None
                if cache_ref is not None:
                    self._weak_cache_refs[cache_id] = cache_ref
                self._active_cache_objects[cache_id] = cache
                registered = True
            return RequestLease(self, gid, artifact, cache)
        except Exception:
            self._release_request(gid, cache if registered else None)
            raise

    def _forget_weak_cache(self, cache_id: int, reference: Any) -> None:
        with self._cv:
            if self._weak_cache_refs.get(cache_id) is reference:
                self._weak_cache_refs.pop(cache_id, None)

    def _release_request(self, generation_id: int, cache: Any = None) -> None:
        with self._cv:
            if cache is not None:
                cache_id = id(cache)
                if self._active_cache_objects.get(cache_id) is cache:
                    self._active_cache_objects.pop(cache_id, None)
            rec = self._records.get(generation_id)
            if rec is None or rec.requests <= 0:
                raise ServingError("request lease counter underflow")
            rec.requests -= 1
            self._cv.notify_all()
        self._try_retire(generation_id)

    def _release_builder_locked(self, build: _Build) -> None:
        rec = self._records.get(build.base_id)
        if rec is not None:
            if rec.builders <= 0:
                raise ServingError("build pin counter underflow")
            rec.builders -= 1
        build.active = False
        self._cv.notify_all()

    def _candidate_aliases_live_generation(self, candidate: ServingArtifact) -> bool:
        for rec in self._records.values():
            if candidate.model is rec.artifact.model or candidate.executor is rec.artifact.executor:
                return True
        return False

    def _dispose_staging(self, build_id: str, candidate: ServingArtifact) -> None:
        callback = candidate.dispose_staging or candidate.dispose_model
        if callback is None:
            return
        try:
            callback(candidate.model)
        except Exception:
            with self._cv:
                self._staging_pending[build_id] = candidate

    def _finish_publishing_failure(self, build_id: str) -> None:
        retire_id = None
        with self._cv:
            build = self._builds.get(build_id)
            if build is not None and build.active:
                build.publishing = False
                build.cancel_requested = True
                if build.workers == 0:
                    retire_id = build.base_id
                    self._release_builder_locked(build)
                    self._builds.pop(build_id, None)
            self._cv.notify_all()
        if retire_id is not None:
            self._try_retire(retire_id)

    def _publish(self, build_id: str, candidate: ServingArtifact,
                 verifier: Callable[[ServingArtifact], bool]) -> int:
        with self._cv:
            build = self._builds.get(build_id)
            build_base_id = None if build is None else build.base_id
            build_target = None if build is None else build.target
            build_workers = 0 if build is None else build.workers
            cancelled = (
                build is None or not build.active or
                build.cancel_requested or self._closed
            )
        if build_workers:
            raise ServingError("builder workers must exit ticket.work() before publication")
        if cancelled:
            self._dispose_staging(build_id, candidate)
            raise BuildCancelled("build ticket was cancelled before publication")
        if not isinstance(candidate, ServingArtifact):
            self._cancel_build(build_id)
            raise TypeError("candidate must be a ServingArtifact")
        if not candidate.version or candidate.version != build_target:
            self._cancel_build(build_id)
            self._dispose_staging(build_id, candidate)
            raise ValueError("candidate version does not match build target")

        alias = False
        stale = False
        with self._cv:
            build = self._builds.get(build_id)
            if build is None or not build.active or build.cancel_requested or self._closed:
                stale = True
                cancelled = True
            elif self._active != build.base_id:
                stale = True
                cancelled = False
            elif build.workers:
                raise ServingError("builder workers must exit ticket.work() before publication")
            elif build.publishing:
                raise ServingError("another publication attempt is already active")
            elif self._candidate_aliases_live_generation(candidate):
                alias = True
                cancelled = False
            else:
                build.publishing = True

            if stale or alias:
                if build is not None and build.active and not build.publishing and build.workers == 0:
                    retire_id = build.base_id
                    self._release_builder_locked(build)
                    self._builds.pop(build_id, None)
                else:
                    retire_id = None
            else:
                retire_id = None

        if stale or alias:
            if retire_id is not None:
                self._try_retire(retire_id)
            # The rejected candidate may share its model or Executor object with a
            # live generation. Never call dispose_model on a potentially shared object.
            # The caller remains responsible for any private candidate resources.
            if not alias:
                self._dispose_staging(build_id, candidate)
            if alias:
                raise ServingError("Target must use a private model and Executor instance")
            if cancelled:
                raise BuildCancelled("build was cancelled or runtime closed before verification")
            raise StaleBase("Base generation changed before Target verification")

        try:
            verified = verifier(candidate)
        except Exception:
            self._finish_publishing_failure(build_id)
            self._dispose_staging(build_id, candidate)
            raise
        if verified is not True:
            self._finish_publishing_failure(build_id)
            self._dispose_staging(build_id, candidate)
            raise VerificationFailed("verifier must return literal True")

        with self._cv:
            build = self._builds.get(build_id)
            if build is not None and build.active:
                build.publishing = False
            if (build is None or not build.active or build.cancel_requested or
                    self._closed or self._active != build_base_id):
                stale = True
                cancelled = (
                    build is None or not build.active or
                    (build is not None and build.cancel_requested) or self._closed
                )
                alias = False
                if build is not None and build.active and build.workers == 0:
                    retire_id = build.base_id
                    self._release_builder_locked(build)
                    self._builds.pop(build_id, None)
                else:
                    retire_id = None
            else:
                stale = False
                cancelled = False
                alias = False
                old_id = self._active
                new_id = self._next_generation
                self._next_generation += 1
                self._records[new_id] = _Record(new_id, candidate)
                self._active = new_id
                self._records[old_id].retired = True
                self._release_builder_locked(build)
                self._builds.pop(build_id, None)
                self._cv.notify_all()
                retire_id = old_id

        if stale or alias:
            if retire_id is not None:
                self._try_retire(retire_id)
            self._dispose_staging(build_id, candidate)
            if cancelled:
                raise BuildCancelled("build was cancelled or runtime closed during verification")
            raise StaleBase("Base generation changed before Target publication")
        self._try_retire(old_id)
        return new_id

    def _cancel_build(self, build_id: str) -> None:
        retire_id = None
        with self._cv:
            build = self._builds.get(build_id)
            if build is None or not build.active:
                return
            build.cancel_requested = True
            if build.workers == 0 and not build.publishing:
                retire_id = build.base_id
                self._release_builder_locked(build)
                self._builds.pop(build_id, None)
            self._cv.notify_all()
        if retire_id is not None:
            self._try_retire(retire_id)

    def _try_retire(self, generation_id: int) -> bool:
        with self._cv:
            rec = self._records.get(generation_id)
            if rec is None or not rec.retired or rec.requests or rec.builders or rec.disposing:
                return False
            rec.disposing = True
            artifact = rec.artifact
        try:
            if artifact.dispose_model is not None:
                artifact.dispose_model(artifact.model)
        except Exception as exc:
            with self._cv:
                rec = self._records.get(generation_id)
                if rec is not None:
                    rec.disposing = False
                    rec.cleanup_error = f"{type(exc).__name__}: {exc}"
            return False
        with self._cv:
            self._records.pop(generation_id, None)
            self._cv.notify_all()
        return True

    def retry_retirement(self) -> dict[str, int]:
        with self._cv:
            pending = [gid for gid, rec in self._records.items()
                       if rec.retired and not rec.requests and not rec.builders and not rec.disposing]
        succeeded = sum(1 for gid in pending if self._try_retire(gid))
        return {"attempted": len(pending), "retired": succeeded, "pending": len(pending)-succeeded}

    def retry_staging_cleanup(self) -> dict[str, int]:
        with self._cv:
            pending = list(self._staging_pending.items())
        succeeded = 0
        for bid, artifact in pending:
            callback = artifact.dispose_staging or artifact.dispose_model
            try:
                if callback is not None:
                    callback(artifact.model)
            except Exception:
                continue
            with self._cv:
                self._staging_pending.pop(bid, None)
            succeeded += 1
        return {"attempted": len(pending), "cleaned": succeeded, "pending": len(pending)-succeeded}

    def snapshot(self) -> dict[str, Any]:
        with self._cv:
            return {
                "active_generation_id": self._active,
                "active_version": None if self._active is None else self._records[self._active].artifact.version,
                "closed": self._closed,
                "generations": [
                    GenerationInfo(r.generation_id, r.artifact.version, r.artifact.fingerprint,
                                   r.requests, r.builders, r.retired, r.cleanup_error is not None)
                    for _, r in sorted(self._records.items())
                ],
                "active_builds": sum(1 for b in self._builds.values() if b.active),
                "staging_cleanup_pending": len(self._staging_pending),
            }

    def close(self) -> None:
        with self._cv:
            if self._closed:
                return
            self._closed = True
            self._active = None
            for rec in self._records.values():
                rec.retired = True
            for build_id, build in list(self._builds.items()):
                if build.active:
                    build.cancel_requested = True
                    if build.workers == 0 and not build.publishing:
                        self._release_builder_locked(build)
                        self._builds.pop(build_id, None)
            gids = list(self._records)
        for gid in gids:
            self._try_retire(gid)

