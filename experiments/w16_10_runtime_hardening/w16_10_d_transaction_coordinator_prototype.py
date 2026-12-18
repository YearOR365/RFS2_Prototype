"""Experimental stdlib-only W16.10-D coordinator; not wired into W16.5-W16.9."""
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from threading import Condition, RLock
from typing import Any, Callable, Optional
from uuid import uuid4


class TxError(RuntimeError): pass
class SwitchCancelled(TxError):
    def __init__(self, txid: str, phase: str):
        super().__init__(f"{txid} cancelled at {phase}")
        self.phase = phase
class StaleGeneration(TxError): pass
class CleanupError(TxError): pass

class State(str, Enum):
    CREATED="CREATED"; PREPARING="PREPARING"; CANCEL_REQUESTED="CANCEL_REQUESTED"
    READY="READY_TO_COMMIT"; ABORTING="ABORTING"; CANCELLED="CANCELLED"
    COMMITTED="COMMITTED"; FAILED="FAILED"
class Cancel(str, Enum): ACCEPTED="CANCEL_ACCEPTED"; TOO_LATE="TOO_LATE"; DUPLICATE="ALREADY_REQUESTED"; TERMINAL="ALREADY_TERMINAL"

@dataclass(frozen=True)
class Generation:
    generation_id: int
    version_id: str
    payload: Any
@dataclass(frozen=True)
class Commit:
    transaction_id: str
    generation_id: int
    version_id: str
    commit_count: int
@dataclass
class _Tx:
    txid: str
    expected: int
    target: str
    state: State=State.CREATED
    cancelled: bool=False
    staging: Any=None
    cleanup: Optional[Callable[[Any],None]]=None
    workers: int=0
    failure: Optional[str]=None

class Coordinator:
    """Prototype: one pointer swap is the commit linearization point.

    Published payloads must be immutable. This prototype deliberately has no
    executor lease/refcount implementation and is not serving-runtime integration.
    """
    def __init__(self, version: str, payload: Any=None):
        self._cv=Condition(RLock()); self._active=Generation(0,version,payload)
        self._commits=0; self._tx: dict[str,_Tx]={}
    @property
    def active(self):
        with self._cv: return self._active
    @property
    def commit_count(self):
        with self._cv: return self._commits
    def begin(self,target: str,expected: Optional[int]=None)->str:
        if not target: raise ValueError("target version is required")
        with self._cv:
            txid=f"rfs2-tx-{uuid4().hex}"
            self._tx[txid]=_Tx(txid,self._active.generation_id if expected is None else expected,target)
            return txid
    def _get(self,txid):
        try: return self._tx[txid]
        except KeyError as e: raise TxError(f"unknown transaction: {txid}") from e
    def prepare(self,txid):
        with self._cv:
            t=self._get(txid)
            if t.cancelled: raise SwitchCancelled(txid,"prepare")
            if t.state!=State.CREATED: raise TxError(f"prepare from {t.state}")
            t.state=State.PREPARING
    def attach(self,txid,payload,cleanup=None):
        with self._cv:
            t=self._get(txid)
            if t.cancelled: raise SwitchCancelled(txid,"attach_staging")
            if t.state!=State.PREPARING or t.staging is not None: raise TxError("staging attach is invalid")
            t.staging=payload; t.cleanup=cleanup
    @contextmanager
    def work(self,txid):
        with self._cv:
            t=self._get(txid)
            if t.state!=State.PREPARING or t.cancelled: raise SwitchCancelled(txid,"work_acquire")
            t.workers+=1
        try: yield
        finally:
            with self._cv:
                t=self._get(txid); t.workers-=1
                if t.workers<0: t.state=State.FAILED; t.failure="worker counter underflow"; raise TxError(t.failure)
                self._cv.notify_all()
    def checkpoint(self,txid,phase):
        with self._cv:
            t=self._get(txid)
            if t.cancelled or t.state==State.ABORTING: raise SwitchCancelled(txid,phase)
            if t.state!=State.PREPARING: raise TxError(f"checkpoint from {t.state}")
    def ready(self,txid):
        with self._cv:
            t=self._get(txid)
            if t.cancelled: raise SwitchCancelled(txid,"before_commit")
            if t.state!=State.PREPARING or t.staging is None or t.workers: raise TxError("transaction is not ready")
            t.state=State.READY
    def cancel(self,txid)->Cancel:
        # Same lock as commit: whichever operation changes state first wins.
        with self._cv:
            t=self._get(txid)
            if t.state==State.COMMITTED: return Cancel.TOO_LATE
            if t.state in {State.CANCELLED,State.FAILED,State.ABORTING}: return Cancel.TERMINAL
            if t.cancelled: return Cancel.DUPLICATE
            t.cancelled=True; t.state=State.CANCEL_REQUESTED; self._cv.notify_all()
            return Cancel.ACCEPTED
    def abort(self,txid,reason="cancelled"):
        # Call from orchestrator, never from inside this transaction's work lease.
        with self._cv:
            t=self._get(txid)
            if t.state==State.COMMITTED: raise TxError("cannot abort after commit")
            if t.state==State.CANCELLED: return {"state":t.state.value,"staging_released":True,"workers_drained":t.workers}
            if t.state==State.FAILED: raise TxError(t.failure or reason)
            if t.state==State.ABORTING:
                while t.state==State.ABORTING: self._cv.wait()
                if t.state==State.CANCELLED: return {"state":t.state.value,"staging_released":True,"workers_drained":t.workers}
                raise TxError(t.failure or "concurrent abort failed")
            t.cancelled=True; t.state=State.ABORTING
            while t.workers: self._cv.wait()
            payload,cleanup=t.staging,t.cleanup
        try:
            if payload is not None:
                if cleanup is None: raise CleanupError("staging has no cleanup callback")
                cleanup(payload)
        except Exception as e:
            with self._cv:
                t=self._get(txid); t.state=State.FAILED; t.failure=f"cleanup: {type(e).__name__}: {e}"; self._cv.notify_all()
            raise CleanupError(t.failure) from e
        with self._cv:
            t=self._get(txid); t.staging=None; t.cleanup=None; t.state=State.CANCELLED; self._cv.notify_all()
            return {"state":t.state.value,"staging_released":True,"workers_drained":t.workers}
    def commit(self,txid)->Commit:
        with self._cv:
            t=self._get(txid)
            if t.cancelled or t.state in {State.CANCEL_REQUESTED,State.ABORTING,State.CANCELLED}: raise SwitchCancelled(txid,"commit_arbitration")
            if t.state!=State.READY or t.workers: raise TxError("transaction is not commit-ready")
            if self._active.generation_id!=t.expected:
                raise StaleGeneration(f"expected={t.expected}, active={self._active.generation_id}")
            new_id=self._active.generation_id+1
            # Linearization point: publish the complete prepared generation at once.
            self._active=Generation(new_id,t.target,t.staging); self._commits+=1
            t.staging=None; t.cleanup=None; t.state=State.COMMITTED
            return Commit(txid,new_id,t.target,self._commits)
    def state(self,txid):
        with self._cv:
            t=self._get(txid)
            return {"state":t.state.value,"workers":t.workers,"has_staging":t.staging is not None,"cancelled":t.cancelled}
