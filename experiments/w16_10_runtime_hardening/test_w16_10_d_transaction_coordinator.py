"""D09/D10/D11 CPU probes for the isolated W16.10-D transaction coordinator."""
import argparse, json, sys, threading, unittest
from datetime import datetime, timezone
from pathlib import Path
from w16_10_d_transaction_coordinator_prototype import (
    Coordinator, Cancel, State, SwitchCancelled, CleanupError,
    StaleGeneration, LeaseClosed
)

class D09Tests(unittest.TestCase):
    def test_cancel_checkpoints_cleanup_staging_and_preserve_base(self):
        for phase in ("after_target_decode","after_delta_apply","after_integrity_before_commit"):
            with self.subTest(phase=phase):
                c=Coordinator("base",{"w":"base"}); base=c.active; freed=[]
                tx=c.begin("target"); c.prepare(tx); stage={"w":"target"}; c.attach(tx,stage,freed.append)
                with c.work(tx):
                    self.assertEqual(c.cancel(tx),Cancel.ACCEPTED)
                    with self.assertRaises(SwitchCancelled) as e: c.checkpoint(tx,phase)
                    self.assertEqual(e.exception.phase,phase)
                result=c.abort(tx,phase)
                self.assertEqual(result["state"],State.CANCELLED.value)
                self.assertTrue(result["staging_released"]); self.assertEqual(freed,[stage])
                self.assertEqual(c.active,base); self.assertEqual(c.commit_count,0)
                self.assertEqual(c.state(tx),{"state":"CANCELLED","workers":0,"has_staging":False,"cancelled":True})

    def test_cleanup_failure_fails_closed_and_retains_staging_reference(self):
        c=Coordinator("base","base"); tx=c.begin("target"); c.prepare(tx)
        stage={"resource":"must-not-be-forgotten"}
        def fail_cleanup(_): raise OSError("injected release failure")
        c.attach(tx,stage,fail_cleanup); c.cancel(tx)
        with self.assertRaises(CleanupError): c.abort(tx,"D09 cleanup fault")
        self.assertEqual(c.state(tx),{"state":"FAILED","workers":0,"has_staging":True,"cancelled":True})
        self.assertEqual(c.active.version_id,"base"); self.assertEqual(c.commit_count,0)

    def test_abort_drains_worker_before_releasing_staging(self):
        c=Coordinator("base","base"); base=c.active; freed=[]
        tx=c.begin("target"); c.prepare(tx); c.attach(tx,"private",freed.append)
        entered=threading.Event(); release=threading.Event(); abort_started=threading.Event()
        worker_fault=[]; abort_result=[]; abort_error=[]
        def worker():
            try:
                with c.work(tx):
                    entered.set(); self.assertTrue(release.wait(5)); c.checkpoint(tx,"after_apply")
            except SwitchCancelled as e: worker_fault.append(e.phase)
        def aborter():
            abort_started.set()
            try: abort_result.append(c.abort(tx,"worker drain"))
            except Exception as e: abort_error.append(str(e))
        w=threading.Thread(target=worker); w.start()
        self.assertTrue(entered.wait(5)); self.assertEqual(c.cancel(tx),Cancel.ACCEPTED)
        a=threading.Thread(target=aborter); a.start(); self.assertTrue(abort_started.wait(5))
        self.assertEqual(c.state(tx)["workers"],1); self.assertEqual(freed,[])
        release.set(); w.join(5); a.join(5)
        self.assertFalse(w.is_alive()); self.assertFalse(a.is_alive()); self.assertEqual(abort_error,[])
        self.assertEqual(worker_fault,["after_apply"]); self.assertTrue(abort_result[0]["staging_released"])
        self.assertEqual(freed,["private"]); self.assertEqual(c.active,base); self.assertEqual(c.commit_count,0)

class D10Tests(unittest.TestCase):
    def ready_tx(self,c,target="target",expected=None,cleaned=None):
        tx=c.begin(target,expected=expected); c.prepare(tx)
        cleanup=(cleaned.append if cleaned is not None else (lambda _: None))
        c.attach(tx,{"version":target},cleanup); c.ready(tx); return tx

    def test_cancel_wins(self):
        c=Coordinator("base","base"); base=c.active; tx=self.ready_tx(c)
        self.assertEqual(c.cancel(tx),Cancel.ACCEPTED)
        with self.assertRaises(SwitchCancelled): c.commit(tx)
        self.assertEqual(c.abort(tx)["state"],State.CANCELLED.value)
        self.assertEqual(c.active,base); self.assertEqual(c.commit_count,0)

    def test_commit_wins(self):
        c=Coordinator("base","base"); tx=self.ready_tx(c); result=c.commit(tx)
        self.assertEqual(result.generation_id,1); self.assertEqual(result.commit_count,1)
        self.assertEqual(c.active.version_id,"target"); self.assertEqual(c.cancel(tx),Cancel.TOO_LATE)
        self.assertEqual(c.commit_count,1)

    def test_barrier_race_is_linearizable(self):
        # No sleeps. Two contenders cross the same Barrier and serialize on one lock.
        for _ in range(16):
            c=Coordinator("base","base"); base=c.active; tx=self.ready_tx(c)
            gate=threading.Barrier(3); out={}
            def cancel_op(): gate.wait(5); out["cancel"]=c.cancel(tx)
            def commit_op():
                gate.wait(5)
                try: out["commit"]=c.commit(tx)
                except SwitchCancelled: out["commit"]="CANCELLED_BEFORE_COMMIT"
            a=threading.Thread(target=cancel_op); b=threading.Thread(target=commit_op)
            a.start(); b.start(); gate.wait(5); a.join(5); b.join(5)
            self.assertFalse(a.is_alive()); self.assertFalse(b.is_alive())
            if hasattr(out["commit"],"generation_id"):
                self.assertEqual(out["cancel"],Cancel.TOO_LATE)
                self.assertEqual(c.active.version_id,"target"); self.assertEqual(c.commit_count,1)
            else:
                self.assertEqual(out["cancel"],Cancel.ACCEPTED)
                self.assertEqual(out["commit"],"CANCELLED_BEFORE_COMMIT")
                c.abort(tx); self.assertEqual(c.active,base); self.assertEqual(c.commit_count,0)

class D11Tests(unittest.TestCase):
    def ready_tx(self,c,target,expected,cleaned):
        tx=c.begin(target,expected=expected); c.prepare(tx)
        c.attach(tx,{"version":target},cleaned.append); c.ready(tx); return tx

    def test_two_switches_same_base_exactly_one_cas_commit(self):
        c=Coordinator("base","base"); expected=c.active.generation_id
        cleaned=[]; tx1=self.ready_tx(c,"target-a",expected,cleaned)
        tx2=self.ready_tx(c,"target-b",expected,cleaned)
        gate=threading.Barrier(3); outcomes=[]
        def contender(tx):
            gate.wait(5)
            try: outcomes.append(("commit",c.commit(tx),tx))
            except StaleGeneration as e: outcomes.append(("stale",str(e),tx))
        a=threading.Thread(target=contender,args=(tx1,))
        b=threading.Thread(target=contender,args=(tx2,))
        a.start(); b.start(); gate.wait(5); a.join(5); b.join(5)
        self.assertFalse(a.is_alive()); self.assertFalse(b.is_alive())
        self.assertEqual(sorted(x[0] for x in outcomes),["commit","stale"])
        self.assertEqual(c.commit_count,1); self.assertEqual(c.active.generation_id,1)
        stale_tx=next(x[2] for x in outcomes if x[0]=="stale")
        self.assertEqual(c.state(stale_tx)["state"],State.READY.value)
        c.abort(stale_tx,"stale request cleanup")
        self.assertEqual(len(cleaned),1)
        self.assertEqual(c.active.version_id,next(x[1].version_id for x in outcomes if x[0]=="commit"))

    def test_lease_pins_old_generation_until_release(self):
        c=Coordinator("base",{"weights":"base"})
        lease=c.acquire_active_generation(); base=lease.generation
        tx=self.ready_tx(c,"target",base.generation_id,[])
        c.commit(tx)
        self.assertEqual(c.active.version_id,"target")
        self.assertEqual(lease.generation,base)
        retired=c.retirement_snapshot()
        self.assertEqual(retired,[{"generation_id":0,"version_id":"base","active_leases":1,"retirement_ready":False}])
        lease.close()
        self.assertEqual(c.retirement_snapshot(),[{"generation_id":0,"version_id":"base","active_leases":0,"retirement_ready":True}])
        with self.assertRaises(LeaseClosed): _=lease.generation

    def test_reader_lease_observes_one_generation_across_publication(self):
        c=Coordinator("base",{"p1":"base-1","p2":"base-2"})
        acquired=threading.Event(); published=threading.Event(); seen=[]; thread_errors=[]
        def reader():
            try:
                with c.acquire_active_generation() as lease:
                    before=lease.generation
                    acquired.set()
                    if not published.wait(5): raise AssertionError("publication barrier timed out")
                    after=lease.generation
                    seen.extend([before.generation_id,before.version_id,before.payload,
                                 after.generation_id,after.version_id,after.payload])
            except BaseException as e:
                thread_errors.append(f"{type(e).__name__}: {e}")
        t=threading.Thread(target=reader); t.start()
        self.assertTrue(acquired.wait(5))
        tx=self.ready_tx(c,"target",0,[])
        c.commit(tx); published.set(); t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(thread_errors,[])
        self.assertEqual(seen,[0,"base",{"p1":"base-1","p2":"base-2"},0,"base",{"p1":"base-1","p2":"base-2"}])
        self.assertEqual(c.active.generation_id,1)
        self.assertEqual(c.retirement_snapshot()[0]["retirement_ready"],True)

    def test_lease_close_is_idempotent_under_concurrent_release(self):
        c=Coordinator("base","base")
        lease=c.acquire_active_generation()
        tx=self.ready_tx(c,"target",0,[])
        c.commit(tx)
        gate=threading.Barrier(3); errors=[]
        def closer():
            gate.wait(5)
            try: lease.close()
            except Exception as e: errors.append(type(e).__name__+":"+str(e))
        a=threading.Thread(target=closer); b=threading.Thread(target=closer)
        a.start(); b.start(); gate.wait(5); a.join(5); b.join(5)
        self.assertFalse(a.is_alive()); self.assertFalse(b.is_alive())
        self.assertEqual(errors,[])
        self.assertTrue(lease.closed)
        self.assertEqual(c.retirement_snapshot(),[{"generation_id":0,"version_id":"base","active_leases":0,"retirement_ready":True}])

    def test_new_switch_can_rebase_after_stale_request_rejected(self):
        c=Coordinator("base","base"); old=0; cleaned=[]
        stale=self.ready_tx(c,"target-stale",old,cleaned)
        winner=self.ready_tx(c,"target-winner",old,cleaned)
        c.commit(winner)
        with self.assertRaises(StaleGeneration): c.commit(stale)
        c.abort(stale,"rebase stale request")
        rebased=self.ready_tx(c,"target-next",c.active.generation_id,cleaned)
        result=c.commit(rebased)
        self.assertEqual(result.generation_id,2); self.assertEqual(c.active.version_id,"target-next")
        self.assertEqual(c.commit_count,2); self.assertEqual(len(cleaned),1)

def run():
    p=argparse.ArgumentParser(); p.add_argument("--report-dir",type=Path,required=True); args=p.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    def flat(s):
        for x in s:
            yield from flat(x) if isinstance(x,unittest.TestSuite) else (x,)
    tests=list(flat(suite)); result=unittest.TextTestRunner(verbosity=2).run(suite)
    failed={t.id() for t,_ in result.failures+result.errors}
    report={"stage":"W16.10-D_D09_D10_D11_GENERATION_LEASE_PROTOTYPE","created_utc":datetime.now(timezone.utc).isoformat(),
      "scope":{"stdlib_only":True,"isolated_experiment":True,"production_runtime_modified":False,
        "w16_5_to_w16_9_integrated":False,"serving_inference_atomicity_claimed":False,
        "published_payloads_must_be_immutable":True,"reader_file_cursor_concurrency_tested":False,"lease_close_thread_safe":True,"d12_cleanup_manager_implemented":False},
      "tests":{t.id():{"status":"FAIL" if t.id() in failed else "PASS"} for t in tests},
      "test_count":result.testsRun,"failure_count":len(result.failures),"error_count":len(result.errors),
      "overall_status":"PASS_D09_D10_D11_COORDINATOR_PROTOTYPE" if result.wasSuccessful() else "FAIL_D09_D10_D11_COORDINATOR_PROTOTYPE",
      "exit_code":0 if result.wasSuccessful() else 1}
    args.report_dir.mkdir(parents=True,exist_ok=True)
    path=args.report_dir/f"w16_10_d09_d10_d11_generation_lease_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2)); print(f"Report: {path}")
    return report["exit_code"]
if __name__=="__main__": raise SystemExit(run())
