"""Actual worker.main command lifecycle with explicitly fake CUDA ownership.

No driver module import, native training, large archive or real GPU is used.
The native writer/reader, source digest, plan, file admission and commit are real.
"""
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch
import json
import sys
import unittest

from array import array
import worker
import packed_native
from test_packed_native import Pulls
from test_resident_layout import fixture


class Harness:
    def __init__(self,root):
        self.root=Path(root);self.cancel=self.root/"cancel";self.events=[];self.pulls=[]
        self.fail_pull=False;self.cancel_pull=False;self.fail_close=False;self.low_host=False
        self.native_path=self.root/"result.native"
        self.input=self.root/"game.json";self.input.write_text(json.dumps(fixture()))

    def modules(self):
        harness=self
        class Driver:
            def __init__(self):
                self.free_at_start=12<<30;self.bytes=dict(owned=0,diagnostic_readback=0)
                harness.events.append("device-open")
            def check_context(self):
                harness.events.append("context-check")
            def close(self):
                harness.events.append("device-close")
                assert not harness.native_path.exists(),"published before device close"
                if harness.fail_close:raise RuntimeError("injected context close failure")
        class Watch:
            def __init__(self,poll):
                self.poll=poll;self.rows=[(12<<30,0,0)];self.stats=[(0,0,0)];self.owned=0
                harness.events.append("monitor-open")
            def check(self):self.poll()
            def arm(self,owned):
                self.owned=owned;self.stats.append((owned,0,owned))
            def await_sample(self):
                self.check();self.stats.append((self.owned,0,self.owned))
            def phase(self,owned):return dict(owned=owned,samples=1,localFloor=owned,localPeak=owned,nonlocalPeak=0)
            def result(self):return dict(local_peak=max(v[0] for v in self.stats),nonlocal_peak=0,nonlocal_base=0,resident_samples=1)
            def close(self):
                harness.events.append("monitor-close")
                assert not harness.native_path.exists(),"published before monitor close"
        def memory():
            room=100<<20 if harness.low_host else 12<<30
            return dict(commit=room,available=room)
        class Engine:
            def __init__(self,game,ranks,monitor,driver,**kw):
                self.monitor,self.driver=monitor,driver
            def pull(self,k,words):
                assert "retain-average" in harness.events,"read before training end"
                harness.events.append("pull")
                harness.pulls.append((k,words))
                if k==1 and harness.cancel_pull:harness.cancel.write_bytes(b"")
                if k==1 and harness.fail_pull:raise OSError("injected native pull failure")
                out=array("f");out.frombytes(self.policy(k,words))
                self.driver.bytes["diagnostic_readback"]+=4*words
                return out
            def sample(self):self.monitor.await_sample()
        class Solver:
            def __init__(self,e,train,weights):
                self.e=e;self.train=train;self.e.policy=Pulls(train)
                self.avg=list(range(len(self.e.policy.raw)))
                self.e.driver.bytes["owned"]=train.state
                harness.events.append("solver-open")
            def run(self,until):
                harness.events.append("train")
                return dict(rounds=until,owned=self.train.state,state_bytes=self.train.state,
                            nodes=self.train.nodes,half_pct=2.,bb_ev=0.,sb_ev=0.,bb_br=1.,sb_br=1.)
            def retain_averages(self):
                harness.events.append("retain-average")
                self.e.monitor.owned=self.train.state//2
                self.e.driver.bytes["owned"]=self.train.state//2
            def close(self):
                harness.events.append("solver-close")
                assert not harness.native_path.exists(),"published before solver close"
        driver=ModuleType("driver");driver.BudgetedDriver=Driver
        monitor=ModuleType("monitor");monitor.Watch=Watch;monitor.memory=memory
        training=ModuleType("training");training.Engine=Engine;training.Solver=Solver
        river=ModuleType("river_fast");river.RiverEngine=Engine
        return dict(driver=driver,monitor=monitor,training=training,river_fast=river)

    def command(self,*args):
        out=StringIO();err=StringIO()
        def device(*_):return dict(uuid="fake-device",cudaFreeBytes=12<<30,nvmlFreeBytes=12<<30)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules,self.modules()))
            stack.enter_context(patch.object(worker,"device",side_effect=device))
            stack.enter_context(patch.object(worker,"sleep"))
            stack.enter_context(patch.object(worker,"build_hash",return_value="a"*64))
            stack.enter_context(patch.object(worker.audit,"Ranks",return_value=None))
            stack.enter_context(patch.object(sys,"argv",["worker.py",*map(str,args)]))
            stack.enter_context(redirect_stdout(out));stack.enter_context(redirect_stderr(err))
            code=worker.main()
        return code,json.loads(out.getvalue()),err.getvalue()

    def args(self,*extra):
        return ("solve",self.input,self.native_path,"--dcfr","--auto-layout-v2","--direct-native-policy",
                "--rounds","4","--target-half-pct","1","--cancel",self.cancel,"--phase-progress",*extra)


@unittest.skipUnless(sys.platform=="win32","research worker Windows contract")
class NativeWorker(unittest.TestCase):
    def test_plan_admission_and_direct_native_success(self):
        with TemporaryDirectory() as temp:
            h=Harness(temp)
            code,plan,_=h.command("plan",h.input,"--dcfr","--auto-layout-v2","--direct-native-policy")
            self.assertEqual(code,0);self.assertEqual(plan["policyExport"],packed_native.PRODUCER)
            self.assertEqual(plan["nativePlan"]["nativeAverageBytes"]*2,plan["trainingLayout"]["residentTableBytes"])
            self.assertEqual(h.events,[])
            code,old,_=h.command("plan",h.input,"--dcfr","--auto-layout-v2")
            self.assertEqual(code,0);self.assertEqual(old["policyExport"],"physical-pipeline/1")
            self.assertNotIn("nativePlan",old)
            code,error,_=h.command("plan",h.input,"--direct-native-policy")
            self.assertNotEqual(code,0);self.assertIn("E6M9",error["message"])
            code,error,_=h.command("plan",h.input,"--dcfr","--auto-layout-v2","--direct-native-policy","--direct-full")
            self.assertNotEqual(code,0);self.assertIn("choose one",error["message"])
            h.low_host=True
            code,error,_=h.command("preflight",h.input,"--dcfr","--auto-layout-v2","--direct-native-policy")
            self.assertNotEqual(code,0);self.assertIn("host RAM",error["message"]);self.assertEqual(h.events,[])
            h.low_host=False
            code,result,stderr=h.command(*h.args())
            self.assertEqual(code,0,result);self.assertTrue(h.native_path.is_file())
            receipt=result["nativePolicy"]
            self.assertTrue(receipt["archiveByteVerified"] and receipt["rootStrategyVerified"] and receipt["contextVerified"])
            self.assertFalse(receipt["archiveSemanticVerified"]);self.assertEqual(result["quality"],"not-evaluated")
            self.assertEqual(receipt["sourceQuality"]["basis"],"gpu-checkpoint");self.assertFalse(receipt["sourceQuality"]["targetMet"])
            self.assertEqual(receipt["publicNodes"],plan["publicNodes"])
            self.assertEqual(receipt["policyReadbackBytes"],plan["nativePlan"]["nativeAverageBytes"])
            self.assertEqual(receipt["policyReadbackBytes"],sum(words*4 for k,words in h.pulls))
            self.assertEqual([k for k,_ in h.pulls],list(range(1+plan["nativePlan"]["representativeBanks"])))
            self.assertIn("rl-progress audit",stderr);self.assertIn("rl-native-progress",stderr)
            self.assertIn("device-close",h.events);self.assertIn("monitor-close",h.events)
            self.assertFalse(list(h.root.glob("*.rlp")));self.assertFalse(list(h.root.glob("*.partial")))
            code,opened,_=h.command("native-open",h.native_path,"--manifest",result["manifestSha256"])
            self.assertEqual(code,0);self.assertTrue(opened["archiveByteVerified"])
            code,query,_=h.command("native-query",h.native_path,"[]","--manifest",result["manifestSha256"])
            self.assertEqual(code,0);self.assertEqual(query["page"]["kind"],"decision")
            self.assertFalse(query["archiveByteVerified"]);self.assertTrue(query["queriedChunksVerified"])
            code,_,_=h.command("open",h.native_path,"--manifest",result["manifestSha256"])
            self.assertNotEqual(code,0)

    def test_cancel_and_incomplete_pull_leave_no_candidate(self):
        for cancelled in (False,True):
            with self.subTest(cancelled=cancelled),TemporaryDirectory() as temp:
                h=Harness(temp);h.cancel_pull=cancelled;h.fail_pull=not cancelled
                code,error,_=h.command(*h.args())
                self.assertNotEqual(code,0);self.assertFalse(h.native_path.exists())
                self.assertFalse(list(h.root.glob("*.candidate.native")));self.assertFalse(list(h.root.glob("*.partial")))
                self.assertFalse(list(h.root.glob("*.rlp")))
                if cancelled:self.assertEqual(error["code"],"cancelled")
                else:self.assertTrue(error["trainingCompleted"]);self.assertFalse(error["nativePolicyRetained"])

    def test_complete_candidate_quarantined_on_context_failure(self):
        with TemporaryDirectory() as temp:
            h=Harness(temp);h.fail_close=True
            code,error,_=h.command(*h.args())
            self.assertNotEqual(code,0);self.assertFalse(h.native_path.exists())
            receipt=error["recovery"]
            self.assertEqual(receipt["kind"],"quarantined-native-policy")
            self.assertFalse(receipt["contextVerified"]);self.assertFalse(receipt["archiveByteVerified"])
            self.assertTrue(Path(receipt["archivePath"]).is_file());self.assertFalse(list(h.root.glob("*.rlp")))

    def test_corrupt_complete_candidate_and_late_cancel_never_publish(self):
        original=packed_native.write
        for late_cancel in (False,True):
            with self.subTest(late_cancel=late_cancel),TemporaryDirectory() as temp:
                h=Harness(temp)
                def sabotage(path,*args,**kwargs):
                    receipt=original(path,*args,**kwargs)
                    if late_cancel:h.cancel.write_bytes(b"")
                    else:
                        with path.open("r+b") as fp:
                            fp.seek(len(packed_native.MAGIC));x=fp.read(1);fp.seek(len(packed_native.MAGIC));fp.write(bytes([x[0]^1]))
                    return receipt
                with patch.object(packed_native,"write",side_effect=sabotage):
                    code,error,_=h.command(*h.args())
                self.assertNotEqual(code,0);self.assertFalse(h.native_path.exists())
                self.assertFalse(list(h.root.glob("*.rlp")));self.assertFalse(list(h.root.glob("*.partial")))
                if late_cancel:
                    self.assertEqual(error["code"],"cancelled")
                    self.assertFalse(list(h.root.glob("*.candidate.native")))
                else:
                    proof=error["recovery"];self.assertEqual(proof["kind"],"quarantined-native-policy")
                    self.assertTrue(proof["contextVerified"]);self.assertFalse(proof["archiveByteVerified"])
                    self.assertIn("checksum",error["recoveryError"]["message"])

    def test_destination_race_retains_verified_candidate(self):
        with TemporaryDirectory() as temp:
            h=Harness(temp);promote=worker.promote_native
            def conflict(candidate,out):
                out.write_bytes(b"existing destination");return promote(candidate,out)
            with patch.object(worker,"promote_native",side_effect=conflict):
                code,error,_=h.command(*h.args())
            self.assertNotEqual(code,0);self.assertEqual(h.native_path.read_bytes(),b"existing destination")
            receipt=error["recovery"];self.assertEqual(receipt["kind"],"verified-native-policy")
            self.assertTrue(receipt["contextVerified"] and receipt["archiveByteVerified"] and receipt["rootStrategyVerified"])
            self.assertTrue(Path(receipt["archivePath"]).is_file())
            self.assertFalse(list(h.root.glob("*.rlp")));self.assertFalse(list(h.root.glob("*.partial")))


if __name__=="__main__":
    unittest.main()
