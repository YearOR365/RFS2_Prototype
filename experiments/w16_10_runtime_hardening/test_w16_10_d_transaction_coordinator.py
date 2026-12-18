"""D09/D10 CPU probes for the isolated W16.10-D transaction coordinator."""
import argparse, json, sys, threading, unittest
from datetime import datetime, timezone
from pathlib import Path
from w16_10_d_transaction_coordinator_prototype import Coordinator, Cancel, State, SwitchCancelled, CleanupError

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
    def ready_tx(self,c):
        tx=c.begin("target"); c.prepare(tx); c.attach(tx,{"w":"target"},lambda _: None); c.ready(tx); return tx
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
            a=threading.Thread(target=cancel_op); b=threading.Thread(target=commit_op); a.start(); b.start(); gate.wait(5)
            a.join(5); b.join(5); self.assertFalse(a.is_alive()); self.assertFalse(b.is_alive())
            if hasattr(out["commit"],"generation_id"):
                self.assertEqual(out["cancel"],Cancel.TOO_LATE); self.assertEqual(c.active.version_id,"target"); self.assertEqual(c.commit_count,1)
            else:
                self.assertEqual(out["cancel"],Cancel.ACCEPTED); self.assertEqual(out["commit"],"CANCELLED_BEFORE_COMMIT")
                c.abort(tx); self.assertEqual(c.active,base); self.assertEqual(c.commit_count,0)

def run():
    p=argparse.ArgumentParser(); p.add_argument("--report-dir",type=Path,required=True); args=p.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    def flat(s):
        for x in s:
            yield from flat(x) if isinstance(x,unittest.TestSuite) else (x,)
    tests=list(flat(suite)); result=unittest.TextTestRunner(verbosity=2).run(suite)
    failed={t.id() for t,_ in result.failures+result.errors}
    report={"stage":"W16.10-D_D09_D10_TRANSACTION_COORDINATOR_PROTOTYPE","created_utc":datetime.now(timezone.utc).isoformat(),
      "scope":{"stdlib_only":True,"isolated_experiment":True,"production_runtime_modified":False,"w16_5_to_w16_9_integrated":False,"serving_inference_atomicity_claimed":False},
      "tests":{t.id():{"status":"FAIL" if t.id() in failed else "PASS"} for t in tests},
      "test_count":result.testsRun,"failure_count":len(result.failures),"error_count":len(result.errors),
      "overall_status":"PASS_D09_D10_COORDINATOR_PROTOTYPE" if result.wasSuccessful() else "FAIL_D09_D10_COORDINATOR_PROTOTYPE","exit_code":0 if result.wasSuccessful() else 1}
    args.report_dir.mkdir(parents=True,exist_ok=True); path=args.report_dir/f"w16_10_d09_d10_transaction_coordinator_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf-8"); print(json.dumps(report,indent=2)); print(f"Report: {path}")
    return report["exit_code"]
if __name__=="__main__": raise SystemExit(run())
