"""Host-only synthetic native E6M9, tests never train or touch CUDA."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest import TestCase, mock
import json
import subprocess

from . import gpu_policy_frozen as direct, gpu_frozen, policy_archive, policy_views, archive
from .capacity import Budget, directory, publish
from .test_gpu_frozen import fixture, old_oracle, packed_native
from .test_policy_views import FixedPolicyViews


class NativePolicyDirect(TestCase):
    def test_same_physical_bytes_strategy_and_lazy_real_metrics(self):
        for shared in (True,False):
            with self.subTest(shared=shared), TemporaryDirectory() as temp:
                folder=Path(temp); historical=folder/"oracle";historical.mkdir()
                src,r,frame,g,t,tr,pulls=fixture(folder,shared)
                old=historical/"oracle.rlp";old_pin,bank_hashes=old_oracle(old,frame,g,t,tr,pulls)
                commit=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
                target=folder/"direct-policy.rls"
                with mock.patch("study.stream_eval.evaluate",side_effect=AssertionError("whole tree value evaluation forbidden")), \
                     mock.patch("study.gpu_frozen.evaluate",side_effect=AssertionError("direct whole tree value evaluation forbidden")), \
                     mock.patch("study.replay.Replay.run",side_effect=AssertionError("value replay forbidden")), \
                     mock.patch("study.parallel_full.write_groups",side_effect=AssertionError("valued writer forbidden")):
                    actual=direct.save_native_policy(src,r["manifestSha256"],target,source_commit=commit,
                        expected=r,workers=2)
                self.assertEqual(actual["physicalBankSha256"],bank_hashes)
                self.assertEqual(actual["logicalPolicyBytesConsumed"],t.state//2)
                self.assertEqual(actual["targetWitness"]["valueCoverage"],"strategy-reach-only/fixed-policy-lazy")
                self.assertEqual(actual["writerVerification"]["frozenRawAndLogicalAuthenticated"],True)
                self.assertEqual(actual["plan"]["valueEvaluationBytes"],0)
                self.assertFalse(actual["archiveByteVerified"])
                self.assertFalse(actual["archiveSemanticVerified"])
                self.assertEqual(actual["frozenSource"]["artifactSha256"],r["manifestSha256"])
                self.assertNotIn("manifestSha256",actual["provenance"])
                self.assertFalse(list(folder.glob("*.rlp")))
                self.assertTrue(src.exists())
                ref=historical/"legacy-policy.rls";start=perf_counter()
                legacy=policy_archive.save_rlp_policy(old,old_pin,ref,workers=2)
                ref_seconds=perf_counter()-start
                valued=historical/"full.rls";start=perf_counter()
                full=archive.save_tree(old,old_pin,valued,mode="full",workers=1)
                full_seconds=perf_counter()-start
                # Same compressed frames, exact raw policy hash. Only source
                # provenance differs; no float rounding, normalize-on-save or
                # discarded low-positive support.
                self.assertEqual(actual["provenance"]["policySha256"],legacy["provenance"]["policySha256"])
                with target.open("rb") as fp,ref.open("rb") as ofp:
                    x,xe,_=directory(fp,actual["manifestSha256"]);y,ye,_=directory(ofp,legacy["manifestSha256"])
                    self.assertEqual(x["blocks"],y["blocks"]);self.assertEqual(xe,ye)
                    fp.seek(8);ofp.seek(8);self.assertEqual(fp.read(xe-8),ofp.read(ye-8))
                paths=[[],[0],[0,0,"3c"],[0,0,"3c",0,0,"4d"]]
                with policy_archive.open_policy(target,actual["manifestSha256"]) as a,policy_archive.open_policy(ref,legacy["manifestSha256"]) as b:
                    self.assertTrue(a.verify())
                    self.assertEqual(a.meta["gameId"],b.meta["gameId"])
                    self.assertEqual(a.meta["contextId"],b.meta["contextId"])
                    for path in paths:
                        self.assertEqual(policy_views.strategy_query(a,"node",path,0),
                                         policy_views.strategy_query(b,"node",path,0))
                        for seat in (0,1):
                            self.assertEqual(policy_views.strategy_query(a,"range",path,seat),
                                             policy_views.strategy_query(b,"range",path,seat))
                    for path in ([0,0],[0,0,"3c",0,0]):
                        self.assertEqual(policy_views.strategy_query(a,"chance-menu",path,0),
                                         policy_views.strategy_query(b,"chance-menu",path,0))
                FixedPolicyViews.compare(self,(target,actual["manifestSha256"]),(valued,full["manifestSha256"]),paths)
                print("NATIVE_POLICY_BENCH "+json.dumps(dict(shared=shared,nodes=t.nodes,
                      nativeBytes=src.stat().st_size,logicalPolicyBytes=t.state//2,
                      policyArchiveBytes=target.stat().st_size,legacyRlpBytes=old.stat().st_size,
                      legacyPolicyArchiveBytes=ref.stat().st_size,valuedFullBytes=valued.stat().st_size,
                      directSeconds=actual["seconds"],legacyPolicySeconds=ref_seconds,
                      legacyValuedFullSeconds=full_seconds,saveTimings=actual["saveTimings"],
                      maxPhysicalBankBytes=actual["maxPhysicalBankBytes"],
                      maxNativeBankBytes=actual["maxNativeBankBytes"]),sort_keys=True),flush=True)

    def test_identity_cancel_capacity_audit_and_corrupt_source(self):
        with TemporaryDirectory() as temp:
            folder=Path(temp);src,r,*_=fixture(folder)
            commit=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
            dest=folder/"native.rls";kwargs=dict(source_commit=commit,expected=r)
            with self.assertRaisesRegex(ValueError,"source identity mismatch"):
                direct.save_native_policy(src,r["manifestSha256"],dest,**{**kwargs,"expected":dict(r,mappingSha256="b"*64)})
            with self.assertRaisesRegex(ValueError,"insufficient host"):
                direct.save_native_policy(src,r["manifestSha256"],dest,host_room=1,**kwargs)
            with self.assertRaisesRegex(ValueError,"study byte limit"):
                direct.save_native_policy(src,r["manifestSha256"],dest,budget=Budget(study_bytes=10),**kwargs)
            with self.assertRaises(InterruptedError):
                direct.save_native_policy(src,r["manifestSha256"],dest,cancel=lambda:True,**kwargs)
            stopped=[False]
            with self.assertRaises(InterruptedError):
                direct.save_native_policy(src,r["manifestSha256"],dest,cancel=lambda:stopped[0],
                    progress=lambda *_:stopped.__setitem__(0,True),**kwargs)
            self.assertFalse(dest.exists())
            self.assertTrue(src.exists());self.assertFalse(list(folder.glob("*.partial")))
            actual=direct.save_native_policy(src,r["manifestSha256"],dest,audit=True,**kwargs)
            self.assertTrue(actual["archiveByteVerified"])
            self.assertFalse(actual["archiveSemanticVerified"])
            # A legitimate manifest digest cannot authorize inconsistent identity.
            bad=folder/"bad.rls"
            with dest.open("rb") as fp:
                obj,end,_=directory(fp,actual["manifestSha256"]);fp.seek(8)
                obj["meta"]["provenance"]["sourceManifestSha256"]="a"*64
                with publish(bad,"compact",dest.stat().st_size,Budget()) as sink:
                    sink.write(fp.read(end-8));pin=sink.finish(obj)
            with self.assertRaisesRegex(ValueError,"native policy source provenance mismatch"):
                policy_archive.open_policy(bad,pin)
            dest.unlink()
            with packed_native.NativePolicy(src,r["manifestSha256"]) as db:
                at=db.offsets[-1][-1]
            with src.open("r+b") as f:
                f.seek(at);raw=f.read(1);f.seek(at);f.write(bytes([raw[0]^1]))
            with self.assertRaisesRegex(ValueError,"chunk checksum"):
                direct.save_native_policy(src,r["manifestSha256"],dest,**kwargs)
            self.assertFalse(dest.exists());self.assertTrue(src.exists())
            self.assertFalse(list(folder.glob("*.partial")))

    def test_recovery_no_clobber_and_no_leaf_symlink_escape(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);inside=root/"trusted";outside=root/"outside"
            inside.mkdir();outside.mkdir()
            src,r,_,g,t,tr,_=fixture(inside)
            r["physicalAverageBytes"]=t.state//2
            commit=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
            plan=direct.requirements(t,tr)
            lease=direct.seal_policy_lease(src,r,source_commit=commit,plan=plan)
            lease_path=Path(lease["leasePath"]);pin=lease["leaseSha256"]
            original=sha256(src.read_bytes()).hexdigest();lease_hash=sha256(lease_path.read_bytes()).hexdigest()
            def fresh(out,source=src):
                return direct.save_native_policy(source,r["manifestSha256"],out,source_commit=commit,expected=r)
            def resume(out,lease_file=lease_path):
                return direct.resume_native_policy(lease_file,pin,out)
            sentinel=inside/"existing.rls";sentinel.write_bytes(b"unchanged")
            for write in (fresh,resume):
                with self.assertRaises(FileExistsError):write(sentinel)
                self.assertEqual(sentinel.read_bytes(),b"unchanged")
                with self.assertRaises(ValueError):write(outside/"outside.rls")
            self.assertFalse((outside/"outside.rls").exists())
            escaped=outside/"escaped.rls";dangling=inside/"dangling.rls"
            # This is an actual OS-level link, not a path mock; Windows may
            # require Developer Mode or SeCreateSymbolicLinkPrivilege.
            try:
                dangling.symlink_to(escaped)
            except OSError as exc:
                if getattr(exc,"winerror",None)==1314 or exc.errno in (1,13,38,95):
                    self.skipTest(f"OS symlink privilege unavailable: {exc}")
                raise
            target=outside/"unchanged.rls";target.write_bytes(b"outside sentinel")
            linked=inside/"linked.rls";linked.symlink_to(target)
            for write in (fresh,resume):
                for output in (dangling,linked):
                    with self.assertRaises(FileExistsError):write(output)
                self.assertFalse(escaped.exists());self.assertTrue(dangling.is_symlink())
                self.assertEqual(target.read_bytes(),b"outside sentinel");self.assertTrue(linked.is_symlink())
            alias=inside/"alias.native";alias.symlink_to(src)
            with self.assertRaisesRegex(ValueError,"invalid native policy source file"):
                fresh(inside/"alias.rls",alias)
            alias_lease=inside/"alias.native.receipt.json";alias_lease.symlink_to(lease_path)
            with self.assertRaisesRegex(ValueError,"invalid native policy recovery lease"):
                resume(inside/"alias-lease.rls",alias_lease)
            # The leased source itself must not be replaced with a link after
            # sealing, even if it points to identical retained bytes.
            original_name=inside/"retained.native";src.rename(original_name)
            try:
                src.symlink_to(original_name)
                with self.assertRaisesRegex(ValueError,"native policy recovery source extent changed"):
                    resume(inside/"source-link.rls")
                self.assertEqual(sha256(original_name.read_bytes()).hexdigest(),original)
                self.assertTrue(src.is_symlink())
            finally:
                if src.is_symlink():src.unlink()
                original_name.rename(src)
            regular=inside/"recovered.rls";result=resume(regular)
            self.assertTrue(result["archiveByteVerified"] and result["sourceRetained"])
            with policy_archive.open_policy(regular,result["manifestSha256"]) as db:self.assertTrue(db.verify())
            self.assertEqual(sha256(src.read_bytes()).hexdigest(),original)
            self.assertEqual(sha256(lease_path.read_bytes()).hexdigest(),lease_hash)
            self.assertFalse(list(inside.glob("*.partial")));self.assertFalse((inside/".study-save.lock").exists())
