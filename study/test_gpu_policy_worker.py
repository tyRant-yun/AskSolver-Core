"""Actual worker CLI and source/target publication, explicitly fake CUDA owner."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,mock
import json
import subprocess

from . import gpu_policy_frozen as policy, gpu_frozen, policy_archive
from .test_gpu_frozen_worker import Harness, NativeStudyWorker, worker


class PolicyWorker(TestCase):
    run_worker=NativeStudyWorker.run_worker

    def args(self,h,cmd="solve",*extra):
        sha=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
        flags=["--dcfr","--auto-layout-v2","--direct-policy-study","--source-commit",sha]
        if cmd=="solve":
            return (cmd,h.input,h.native_path,*flags,"--rounds","4","--target-half-pct","1","--cancel",h.cancel,*extra)
        return (cmd,h.input,*flags,*extra)

    def test_dynamic_workspace_cannot_bypass_per_study_or_volume_limits(self):
        from .capacity import MIB
        with TemporaryDirectory() as temp:
            h=Harness(temp);h.native_path=h.root/"result.rls"
            large=(81<<30)+233
            code,probe,_=self.run_worker(h,"storage-capabilities","--source-commit","a"*40)
            self.assertEqual(code,0,probe)
            self.assertEqual(probe["libraryBudget"],"workspace-bytes/1")
            self.assertFalse(probe["cudaInitialized"])
            for rejected in ("0","-5",str(1<<53),"1"):
                code,out,_=self.run_worker(h,*self.args(h,"solve","--library-bytes",rejected))
                self.assertNotEqual(code,0)
                self.assertFalse(h.native_path.exists())
                self.assertFalse(h.pulls)
            actual=policy.save_native_policy
            def checked(*args,**kwargs):
                self.assertEqual(kwargs["budget"].library_bytes,large)
                self.assertEqual(kwargs["budget"].study_bytes,256*MIB)
                return actual(*args,**kwargs)
            with mock.patch.object(policy,"save_native_policy",side_effect=checked):
                code,out,_=self.run_worker(h,*self.args(h,"solve","--study-limit-mib","256","--library-bytes",str(large)))
            self.assertEqual(code,0,out)
            self.assertTrue(h.native_path.exists())

    def test_disjoint_scratch_admission_preserves_the_frozen_average_map(self):
        # The harness fakes only the device. The worker CLI, encoder, checksum,
        # layout reconstruction and recovery readback are the real implementations.
        with TemporaryDirectory() as temp:
            h = Harness(temp)
            h.native_path = h.root / "result.rls"

            def run(cmd, cap):
                return self.run_worker(h, *self.args(h, cmd, "--cap", str(cap)))[:2]

            code, shared = run("plan", worker.RUNTIME)
            self.assertEqual(code, 0, shared)
            self.assertIn("frontierBatches", shared["trainingLayout"])
            self.assertNotIn("scratchReuse", shared["layoutSelection"])
            # Break an exact weighted suit orbit without changing any actions.
            spec = json.loads(h.input.read_text())
            spec["ranges"][0]["AdKd"] = .600000001
            h.input.write_text(json.dumps(spec))
            code, original = run("plan", 3 << 30)
            self.assertEqual(code, 0, original)
            initial = original["estimatedGpuBufferBytes"] + original["runtimeMarginBytes"]
            code, same = run("plan", initial)
            self.assertEqual(code, 0, same)
            self.assertNotIn("scratchReuse", same["layoutSelection"])
            code, plan = run("plan", initial - 1)
            self.assertEqual(code, 0, plan)
            self.assertFalse(h.events)
            needed = plan["estimatedGpuBufferBytes"] + plan["runtimeMarginBytes"]
            self.assertLess(needed, initial)
            self.assertEqual(initial - needed, original["scratchBytes"] - plan["scratchBytes"])
            self.assertNotIn("frontierBatches", plan["trainingLayout"])
            detail = plan["layoutSelection"]["scratchReuse"]
            self.assertGreater(detail["batches"], 1)
            self.assertEqual(detail["bytesSaved"], initial - needed)
            for key in ("trainingLayout", "mappingSha256", "nativePlan", "studyPlan",
                        "publicNodes", "fp32TableBytes", "reserveBytes", "runtimeMarginBytes"):
                self.assertEqual(plan[key], original[key], key)

            for cmd in ("preflight", "solve"):
                code, out = run(cmd, needed - 1)
                self.assertNotEqual(code, 0)
                self.assertEqual(out["code"], "gpu-out-of-memory", out)
                self.assertEqual(out["availableBytes"], needed - 1)
            self.assertNotIn("train", h.events)
            self.assertFalse(h.native_path.exists())
            modules = h.modules()
            real = modules["training"].Solver
            captures = []

            def inspect(engine, execution, weights):
                captures.append((execution.estimate, execution.workspace, len(execution.batches)))
                return real(engine, execution, weights)

            modules["training"].Solver = inspect
            with mock.patch.object(h, "modules", return_value=modules):
                for cmd in ("preflight", "solve"):
                    code, out = run(cmd, needed)
                    self.assertEqual(code, 0, out)
                    for key in ("layoutSelection", "trainingLayout", "mappingSha256",
                                "scratchBytes", "estimatedGpuBufferBytes"):
                        self.assertEqual(out[key], plan[key], key)
            self.assertEqual(captures, [(plan["estimatedGpuBufferBytes"], plan["scratchBytes"],
                                         detail["batches"])])
            study = out["study"]
            with policy_archive.open_policy(h.native_path, study["manifestSha256"]) as db:
                self.assertTrue(db.verify())
            # The retained source is independent of the transient scratch layout.
            again = h.root / "recovered.rls"
            code, reply, _ = self.run_worker(h, "resume-policy-study", study["retainedLeasePath"],
                                              again, "--lease-sha256", study["leaseSha256"])
            self.assertEqual(code, 0, reply)
            self.assertEqual(reply["study"]["physicalPolicySha256"], study["physicalPolicySha256"])
            self.assertEqual(h.events.count("train"), 1)

    def test_capability_plan_and_actual_policy_save(self):
        with TemporaryDirectory() as temp:
            h=Harness(temp);h.native_path=h.root/"result.rls"
            sha=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
            code,out,_=self.run_worker(h,"storage-capabilities","--source-commit",sha)
            self.assertEqual(code,0,out);self.assertEqual(h.events,[])
            self.assertEqual(out["policyProducer"],policy.PRODUCER)
            self.assertEqual(out["policyRecovery"],policy.LEASE_FORMAT)
            self.assertEqual(out["profiles"]["policy"]["profile"],policy.POLICY)
            self.assertEqual(out["policyEncoderSha256"],policy.encoder_identity())
            code,out,_=self.run_worker(h,*self.args(h,"plan"))
            self.assertEqual(code,0,out);self.assertEqual(h.events,[])
            self.assertEqual(out["requestedProfile"],policy.POLICY)
            self.assertEqual(out["studyPlan"]["valueEvaluationBytes"],0)
            code,out,_=self.run_worker(h,*self.args(h,"plan","--direct-study","compact"))
            self.assertNotEqual(code,0)
            actual=policy.save_native_policy
            def called(*args,**kwargs):
                self.assertTrue(all(x in h.events for x in ("solver-close","device-close","monitor-close")))
                return actual(*args,**kwargs)
            with mock.patch.object(policy,"save_native_policy",side_effect=called), \
                 mock.patch.object(gpu_frozen,"save_native_s3",side_effect=AssertionError("valued fallback forbidden")):
                code,out,_=self.run_worker(h,*self.args(h))
            self.assertEqual(code,0,out)
            study=out["study"]
            self.assertEqual(study["pipeline"],policy.PRODUCER)
            self.assertEqual(study["requestedProfile"],policy.POLICY)
            self.assertEqual(study["actualProfile"],policy.POLICY)
            self.assertFalse(out["nativeStagingRetired"])
            self.assertTrue(study["sourceRetained"])
            self.assertTrue(study["nativeSourceVerified"])
            src,lease=Path(study["retainedNativeSourcePath"]),Path(study["retainedLeasePath"])
            self.assertTrue(src.is_file() and lease.is_file())
            self.assertEqual(sha256(lease.read_bytes()).hexdigest(),study["leaseSha256"])
            self.assertEqual(json.loads(lease.read_text())["format"],policy.LEASE_FORMAT)
            self.assertFalse(list(h.root.glob("*.rlp")))
            with policy_archive.open_policy(h.native_path,study["manifestSha256"]) as db:
                self.assertTrue(db.verify());self.assertEqual(db.policy_summary([])["ev"],[None,None])

    def test_failure_cancel_and_uncertain_recovery_same_policy(self):
        with TemporaryDirectory() as temp:
            h=Harness(temp);h.native_path=h.root/"result.rls"
            h.cancel_pull=True
            code,out,_=self.run_worker(h,*self.args(h))
            self.assertNotEqual(code,0);self.assertEqual(out["code"],"cancelled")
            self.assertFalse(h.native_path.exists());self.assertFalse(list(h.root.glob("*.native")))
            h.cancel.unlink();h.cancel_pull=False
            def stop(*args,**kwargs):
                h.cancel.write_bytes(b"");kwargs["poll"]()
            with mock.patch.object(policy,"save_native_policy",side_effect=stop):
                code,out,_=self.run_worker(h,*self.args(h))
            self.assertNotEqual(code,0);self.assertEqual(out["code"],"cancelled")
            r=out["recovery"];src,lease=Path(r["archivePath"]),Path(r["leasePath"])
            self.assertEqual(r["kind"],"native-frozen-writer-index")
            self.assertTrue(src.is_file() and lease.is_file());self.assertFalse(h.native_path.exists())
            h.cancel.unlink()
            events,pulls=len(h.events),len(h.pulls)
            pin=r["leaseSha256"]
            # Wrong profile or pin does not create an archive.
            for command in (("resume-study",lease,h.native_path,"--lease-sha256",pin,"--storage","compact"),
                            ("resume-policy-study",lease,h.native_path,"--lease-sha256","0"*64)):
                code,out,_=self.run_worker(h,*command)
                self.assertNotEqual(code,0);self.assertFalse(h.native_path.exists())
            orig=src.read_bytes();src.write_bytes(orig[:8]+bytes([orig[8]^1])+orig[9:])
            code,out,_=self.run_worker(h,"resume-policy-study",lease,h.native_path,"--lease-sha256",pin)
            self.assertNotEqual(code,0);self.assertIn("checksum",out["message"])
            self.assertFalse(h.native_path.exists());src.write_bytes(orig)
            recovery=("resume-policy-study",lease,h.native_path,"--lease-sha256",pin)
            code,out,_=self.run_worker(h,*recovery,"--library-bytes",str(src.stat().st_size))
            self.assertNotEqual(code,0)
            self.assertFalse(h.native_path.exists())
            self.assertTrue(src.exists() and lease.exists())
            actual=policy.resume_native_policy
            def recovered(*args,**kwargs):
                self.assertEqual(kwargs["budget"].library_bytes,(90<<30)+55)
                return actual(*args,**kwargs)
            with mock.patch.object(policy,"resume_native_policy",side_effect=recovered):
                code,out,_=self.run_worker(h,*recovery,"--library-bytes",str((90<<30)+55))
            self.assertEqual(code,0,out)
            study=out["study"];self.assertTrue(study["recoveredFrozenSource"])
            self.assertTrue(study["archiveByteVerified"])
            self.assertEqual(study["targetWitness"]["verification"]["byteScope"],"full-readback")
            self.assertEqual(study["targetIntent"]["audit"],"writer-and-index")
            self.assertEqual(study["actualProfile"],policy.POLICY)
            self.assertTrue(src.is_file() and lease.is_file() and h.native_path.is_file())
            self.assertEqual((len(h.events),len(h.pulls)),(events,pulls))
            self.assertFalse(list(h.root.glob("*.rlp")))


    def test_late_promotion_failure_keeps_verified_policy_source(self):
        with TemporaryDirectory() as temp:
            h=Harness(temp);h.native_path=h.root/"result.rls"
            with mock.patch.object(worker,"promote_full",side_effect=OSError("injected final publication failure")):
                code,out,_=self.run_worker(h,*self.args(h))
            self.assertNotEqual(code,0);self.assertFalse(h.native_path.exists())
            r=out["recovery"]
            self.assertEqual(r["kind"],"verified-native-frozen-policy")
            self.assertTrue(r["archiveByteVerified"])
            self.assertTrue(Path(r["archivePath"]).is_file() and Path(r["leasePath"]).is_file())
            self.assertFalse(list(h.root.glob("*.rls")));self.assertFalse(list(h.root.glob("*.rlp")))
            before=(len(h.events),len(h.pulls))
            code,out,_=self.run_worker(h,"resume-policy-study",r["leasePath"],h.native_path,"--lease-sha256",r["leaseSha256"])
            self.assertEqual(code,0,out)
            self.assertEqual((len(h.events),len(h.pulls)),before)
