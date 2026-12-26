"""Actual worker command, real native/study writers, fake CUDA owner only."""
from hashlib import sha256
from tempfile import TemporaryDirectory
from unittest import TestCase,mock
from pathlib import Path
import subprocess
import sys

from . import gpu_frozen
from .stream_eval import _library

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"cuda"/"worker"))
from test_packed_native_worker import Harness
import worker
import packed_native


class NativeStudyWorker(TestCase):
    def args(self,h,mode):
        sha=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
        return ("solve",h.input,h.native_path,"--dcfr","--auto-layout-v2","--direct-study",mode,
                "--source-commit",sha,"--rounds","4","--target-half-pct","1","--cancel",h.cancel,"--phase-progress")

    def run_worker(self,h,*args):
        _library()
        # Explicit fake Windows driver boundary; real host C++ and file I/O.
        with mock.patch.object(worker.sys,"platform","win32"):
            return h.command(*args)

    def test_storage_capability_probe_no_fake_device(self):
        with TemporaryDirectory() as temp:
            h=Harness(temp);sha=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
            code,out,_=self.run_worker(h,"storage-capabilities","--source-commit",sha)
            self.assertEqual(code,0,out)
            self.assertFalse(out["cudaInitialized"]);self.assertEqual(h.events,[])
            self.assertEqual(set(out["profiles"]),{"full","standard","compact","policy"})
            self.assertIn("gpu_frozen.py",out["studyPins"]);self.assertIn("packed_native.py",out["workerPins"])

    def test_real_writer_after_fake_owner_teardown_all_modes(self):
        for mode in ("full","standard","compact"):
            with self.subTest(mode=mode),TemporaryDirectory() as temp:
                h=Harness(temp);h.native_path=h.root/"result.rls"
                actual=gpu_frozen.save_native_s3
                def check(*args,**kwargs):
                    self.assertTrue(all(x in h.events for x in ("solver-close","device-close","monitor-close")))
                    return actual(*args,**kwargs)
                with mock.patch.object(gpu_frozen,"save_native_s3",side_effect=check):
                    code,out,_=self.run_worker(h,*self.args(h,mode))
                self.assertEqual(code,0,out)
                self.assertEqual(out["study"]["requestedMode"],mode)
                self.assertEqual(out["study"]["actualMode"],mode)
                self.assertEqual(out["study"]["targetWitness"]["verification"]["numericAudit"],"not-independent")
                self.assertFalse(out["study"]["archiveByteVerified"])
                self.assertFalse(out["sourceQuality"]["targetMet"])
                self.assertEqual(out["study"]["policyReadbackBytes"],sum(words*4 for _,words in h.pulls))
                self.assertEqual(len(h.pulls),len(set(k for k,_ in h.pulls)))
                self.assertTrue(h.native_path.is_file());self.assertTrue(out["nativeStagingRetired"])
                self.assertFalse(list(h.root.glob("*.native")))
                self.assertFalse(list(h.root.glob("*.receipt.json")))
                self.assertFalse(list(h.root.glob("*.rlp")))

    def test_cancel_before_freeze_then_pending_after_freeze_and_resume(self):
        with TemporaryDirectory() as temp:
            h=Harness(temp);h.native_path=h.root/"result.rls";h.cancel_pull=True
            code,out,_=self.run_worker(h,*self.args(h,"compact"))
            self.assertNotEqual(code,0);self.assertEqual(out["code"],"cancelled")
            self.assertFalse(h.native_path.exists());self.assertFalse(list(h.root.glob("*.native")))
            h.cancel.unlink()
            h.cancel_pull=False
            def stop(*args,**kwargs):
                h.cancel.write_bytes(b"")
                kwargs["poll"]()
            with mock.patch.object(gpu_frozen,"save_native_s3",side_effect=stop):
                code,out,_=self.run_worker(h,*self.args(h,"compact"))
            self.assertNotEqual(code,0);self.assertEqual(out["code"],"cancelled")
            recovery=out["recovery"]
            self.assertEqual(recovery["kind"],"native-frozen-writer-index")
            self.assertFalse(recovery["archiveByteVerified"])
            self.assertTrue(recovery["requiresFullSourceAuthentication"])
            self.assertTrue(recovery["contextVerified"])
            self.assertFalse(h.native_path.exists());self.assertTrue(Path(recovery["archivePath"]).is_file())
            lease=Path(recovery["leasePath"]);pin=recovery["leaseSha256"]
            self.assertEqual(sha256(lease.read_bytes()).hexdigest(),pin)
            h.cancel.unlink()
            events=len(h.events);pulls=len(h.pulls)
            # Target and immutable receipt identity cannot be substituted.
            for mode,digest in (("standard",pin),("compact","0"*64)):
                code,out,_=self.run_worker(h,"resume-study",lease,h.native_path,
                                          "--lease-sha256",digest,"--storage",mode)
                self.assertNotEqual(code,0);self.assertFalse(h.native_path.exists())
            # Corrupt a duplicate source chunk, verify explicit recovery does not
            # accept bad data or rerun training. Restore fixture bytes afterward.
            src=Path(recovery["archivePath"]);original=src.read_bytes()
            with src.open("r+b") as fp:
                fp.seek(len(packed_native.MAGIC));b=fp.read(1);fp.seek(len(packed_native.MAGIC));fp.write(bytes([b[0]^1]))
            code,out,_=self.run_worker(h,"resume-study",lease,h.native_path,
                                      "--lease-sha256",pin,"--storage","compact")
            self.assertNotEqual(code,0);self.assertIn("checksum",out["message"])
            self.assertFalse(h.native_path.exists())
            src.write_bytes(original)
            code,out,_=self.run_worker(h,"resume-study",lease,h.native_path,
                                      "--lease-sha256",pin,"--storage","compact")
            self.assertEqual(code,0,out);self.assertTrue(h.native_path.is_file())
            self.assertTrue(out["study"]["recoveredFrozenSource"])
            self.assertTrue(src.is_file() and lease.is_file()) # Product owns retirement after registration
            self.assertEqual((len(h.events),len(h.pulls)),(events,pulls))
            self.assertFalse(list(h.root.glob("*.rlp")))
