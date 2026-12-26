"""Tiny existing public geometry, fixed synthetic policy; no CFR or native solver."""
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock
import os

import numpy as np

from . import candidate, compact, cpu_frozen, frozen_policy, storage_target
from .capacity import Budget
from .store import open_study
from .test_frozen_policy import SMALL, packed_fixture


def witness_file(tree, path):
    with path.open("wb") as fp:
        for n in chain(tree.trunk,tree.group):
            if n.kind=="d": row=["d",n.seat,n.amount,*(k for k,_ in n.edges)]
            elif n.kind=="f": row=["f",n.seat,int(2*n.amount)]
            elif n.kind=="c": row=["c",n.amount]
            else: row=["s",int(2*n.amount)]
            fp.write((" ".join(map(str,row))+"\n").encode())


class FrozenRecovery(TestCase):
    def setup_spool(self,folder,frame=SMALL,packed=False):
        folder.mkdir()
        g,tree=compact.geometry(frame)
        witness_file(tree,folder/"topology.tsv")
        slots=tree.turn_cells+tree.river_cells
        codes=np.ones(slots,dtype="<f4")
        if packed: packed_fixture(folder,codes.astype("<u2"),16)
        else: codes.tofile(folder/"policy.f32")
        return g,tree,slots

    def test_full_value_only_exact_blocks_root_and_resume_no_train(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            folder=root/".cpu-frozen-test"
            g,tree,slots=self.setup_spool(folder)
            old=root/"old.rls"
            # First independent reference may compute BR; the new storage path
            # uses this exact frozen source and does not claim another audit.
            opts=dict(budget=Budget(library=root),cancel=lambda:False,progress=lambda i,n:None,workers=1,publishing=lambda:None)
            old_result=compact.save_full(SMALL,folder,old,{"bits":16},**opts)
            quality=old_result["encodingQuality"]
            args=SimpleNamespace(action="resume",mode="full",output=root/"resume.rls",
                library=root,library_bytes=10**10,archive_bytes=None,bits=16,threads=1,
                rounds=1,symmetry="iso",time_ms=0,target=0.,interval=10,audit=False,native_export=False,
                quality_cadence="fixed-target",quality_max_gap=None,freeze_dir=folder,
                source="a"*40,pin="b"*64,exe=Path("not-used.exe"),cancel_file=None,
                target_intent=storage_target.target_intent(storage_target.FULL))
            provenance=dict(sourceCommit=args.source,candidateSha256=args.pin,exeSha256="c"*64,
                bits=16,threads=1,rounds=1,stop="rounds",targetCbb=0.,targetMet=False,solverTargetMet=False,
                evCbb=[100*x for x in quality["evBb"]],brCbb=[100*x for x in quality["brBb"]],
                trainingEvCbb=[100*x for x in quality["evBb"]],trainingBrCbb=[100*x for x in quality["brBb"]],
                halfCbb=50*quality["nashConvBb"],scoreSource="training",auditRequested=False,
                startStreet="flop",activeThreads=1,symmetry="iso",experimentalPrecision=False)
            census=dict(banks=1,workspace=100,replay=100,budget=10**10,bound="ram",bits=16)
            record,key=cpu_frozen.seal(args,SMALL,folder,provenance,census,{},lambda:False)
            args.frozen_receipt_sha256=record["receiptSha256"];args.recovery_sha256=key
            events=[]
            with mock.patch.object(candidate,"worker",side_effect=AssertionError("retraining forbidden")),mock.patch.object(candidate,"available",return_value=10**10),mock.patch.object(compact,"save_full",side_effect=OSError("injected target writer failure")):
                with self.assertRaisesRegex(OSError,"target writer failure"):
                    candidate.run(args,SMALL,lambda **x:None)
            self.assertTrue((folder/cpu_frozen.NAME).is_file() and (folder/"policy.f32").is_file())
            self.assertFalse(args.output.exists())
            with mock.patch.object(candidate,"worker",side_effect=AssertionError("retraining forbidden")), mock.patch.object(candidate,"available",return_value=10**10):
                candidate.run(args,SMALL,lambda **x:events.append(x))
            r=events[-1]["result"]
            self.assertEqual(events[-1]["stage"],"saved")
            self.assertIsNone(r["encodingQuality"])
            self.assertEqual(r["encodingValues"]["evBb"],quality["evBb"])
            self.assertEqual(r["targetWitness"]["verification"]["numericAudit"],"not-independent")
            self.assertEqual(r["targetWitness"]["verification"]["byteScope"],"writer-index")
            self.assertEqual(r["logicalPolicyBytesConsumed"],slots*4)
            print("tiny fixed-policy Full paired:",{"rawSourceBytes":slots*4,
                "oldNativeEvalTaskS":old_result["saveTimings"]["group_native_eval_task_s"],
                "newNativeEvalTaskS":r["saveTimings"]["group_native_eval_task_s"],
                "oldSaveS":old_result["seconds"],"newSaveS":r["seconds"],
                "archiveBytesOld":old_result["archiveBytes"],"archiveBytesNew":r["archiveBytes"]})
            self.assertTrue(r["sourceRetained"] and (folder/cpu_frozen.NAME).is_file())
            with open_study(old,old_result["manifestSha256"]) as a, open_study(args.output,r["manifestSha256"]) as b:
                for field in ("frozenSource","frozenSourceSha256","physicalPolicySha256"):
                    self.assertEqual(b.meta["provenance"].get(field),r[field],field)
                self.assertTrue(a.verify() and b.verify())  # separate acceptance, not default save
                self.assertEqual({k:v[2] for k,v in a._blocks.index.items()},
                                 {k:v[2] for k,v in b._blocks.index.items()})
                self.assertEqual(len(a._blocks.index),2402)
                for path in ([],[0,0,"9s"],[0,0,"9s",0,0,"4c"]):
                    left,right=a.summary(path),b.summary(path)
                    # Different source provenance game identities, same exact policy-derived fields.
                    for field in ("board","kind","ev","eq","frequencies","actions"):
                        self.assertEqual(left.get(field),right.get(field),field)
            for profile,mode in ((storage_target.STANDARD,"standard"),(storage_target.COMPACT,"compact")):
                historical=root/("old-"+mode+".rls")
                base=compact.save_shared(SMALL,folder,historical,{"bits":16},
                    budget=Budget(library=root),mode=mode,audit=False)
                args.mode=mode;args.output=root/("new-"+mode+".rls");args.target_intent=storage_target.target_intent(profile)
                events=[]
                with mock.patch.object(candidate,"worker",side_effect=AssertionError("retraining forbidden")),mock.patch.object(candidate,"available",return_value=10**10):
                    candidate.run(args,SMALL,lambda **x:events.append(x))
                target=events[-1]["result"]
                with open_study(historical,base["manifestSha256"]) as a,open_study(args.output,target["manifestSha256"]) as b:
                    self.assertEqual({k:v[2] for k,v in a._blocks.index.items()},
                                     {k:v[2] for k,v in b._blocks.index.items()})
                    for field in ("frozenSource","frozenSourceSha256","physicalPolicySha256"):
                        self.assertEqual(b.meta["provenance"].get(field),target[field],field)
                    self.assertTrue(a.verify() and b.verify())
                self.assertEqual(target["targetWitness"]["profile"],profile)
            args.mode="compact";args.output=root/"policy-only.rls";args.target_intent=storage_target.target_intent(storage_target.POLICY)
            events=[]
            from .policy_archive import open_policy
            with mock.patch.object(candidate,"worker",side_effect=AssertionError("retraining forbidden")),mock.patch.object(candidate,"available",return_value=10**10),mock.patch("study.stream_eval._library",side_effect=AssertionError("no values in policy-only save")):
                candidate.run(args,SMALL,lambda **x:events.append(x))
            only=events[-1]["result"]
            self.assertEqual(only["targetWitness"]["valueCoverage"],"strategy-reach-only/fixed-policy-lazy")
            with open_policy(args.output,only["manifestSha256"]) as db:
                self.assertTrue(db.verify())
                self.assertEqual(db.policy_summary([])["ev"],[None,None])
                self.assertEqual(db.policy_page([],0)["rows"][0]["eq"],None)
            # The actual writer may finish its manifest but a failed selected
            # readback must still leave no final candidate or lease.
            for profile,mode,reader in ((storage_target.FULL,"full","study.store.open_study"),
                    (storage_target.STANDARD,"standard","study.store.open_study"),
                    (storage_target.COMPACT,"compact","study.store.open_study"),
                    (storage_target.POLICY,"compact","study.policy_archive.open_policy")):
                args.mode=mode;args.output=root/("bad-"+profile.replace("/","-")+".rls");args.target_intent=storage_target.target_intent(profile)
                with mock.patch.object(candidate,"worker",side_effect=AssertionError("retraining forbidden")),mock.patch.object(candidate,"available",return_value=10**10),mock.patch(reader,side_effect=ValueError("injected root readback failure")):
                    with self.assertRaisesRegex(candidate.Failure,"verification"):
                        candidate.run(args,SMALL,lambda **x:None)
                self.assertFalse(args.output.exists());self.assertTrue((folder/cpu_frozen.NAME).exists())
                self.assertFalse((root/".study-save.lock").exists())
                self.assertFalse(list(root.glob("*.partial")))
            args.output=root/"rejected.rls";args.recovery_sha256="d"*64
            with mock.patch.object(candidate,"worker",side_effect=AssertionError("retraining forbidden")),mock.patch.object(candidate,"available",return_value=10**10):
                with self.assertRaisesRegex(ValueError,"receipt changed"):
                    candidate.run(args,SMALL,lambda **x:None)
            self.assertFalse(args.output.exists());self.assertTrue((folder/"policy.f32").exists())
            # User data or unrelated source cannot be removed by cleanup.
            foreign=folder/"unknown.rls";foreign.write_bytes(b"user")
            with self.assertRaisesRegex(ValueError,"unknown"):
                cpu_frozen.release_source(folder,root,key,record["receiptSha256"],root/"resume.rls",r["manifestSha256"])
            self.assertTrue(foreign.exists() and (folder/"policy.f32").exists())
            foreign.unlink()
            result=cpu_frozen.release_source(folder,root,key,record["receiptSha256"],root/"resume.rls",r["manifestSha256"])
            self.assertTrue(result["released"] and result["removedBytes"]>=slots*4)
            self.assertFalse(folder.exists())
            self.assertTrue(cpu_frozen.release_source(folder,root,key,record["receiptSha256"],root/"resume.rls",r["manifestSha256"])["alreadyAbsent"])

    def test_packed_valued_source_binding_matches_archive_and_missing_field_refuses_publication(self):
        turn=b"""riverline-flop-capacity/1
2c,7d,Jh,9s
500
1000
100
AcAd:1,QcQd:1
KcKd:1,AsAh:1
-
0/-/-/-/-
0/5000/-/-/-
"""
        from .policy_archive import open_policy
        for frame,street in ((SMALL,"flop"),(turn,"turn")):
            with self.subTest(street=street), TemporaryDirectory() as tmp:
                root=Path(tmp).resolve();folder=root/".cpu-frozen-packed"
                _,_,slots=self.setup_spool(folder,frame,packed=True)
                args=SimpleNamespace(action="resume",mode="full",output=root/"out.rls",
                    library=root,library_bytes=10**10,archive_bytes=None,bits=16,threads=1,
                    rounds=1,symmetry="iso",time_ms=0,target=0.,interval=10,audit=False,native_export=True,
                    quality_cadence="fixed-target",quality_max_gap=None,freeze_dir=folder,
                    source="a"*40,pin="b"*64,exe=Path("not-used.exe"),cancel_file=None,
                    target_intent=storage_target.target_intent(storage_target.FULL))
                # Synthetic frozen strategy and deterministic synthetic source receipt.
                # This is a binding test, not a training-quality or convergence claim.
                provenance=dict(sourceCommit=args.source,candidateSha256=args.pin,exeSha256="c"*64,
                    bits=16,threads=1,rounds=1,stop="rounds",targetCbb=0.,targetMet=False,solverTargetMet=False,
                    evCbb=[0.,0.],brCbb=[10.,10.],trainingEvCbb=[0.,0.],trainingBrCbb=[10.,10.],
                    halfCbb=10.,scoreSource="training",auditRequested=False,startStreet=street,
                    activeThreads=1,symmetry="iso",experimentalPrecision=False,policySourceEncoding=frozen_policy.FORMAT)
                census=dict(banks=1,workspace=100,replay=100,budget=10**10,bound="ram",bits=16)
                record,key=cpu_frozen.seal(args,frame,folder,provenance,census,{"freeze_s":0.},lambda:False)
                args.frozen_receipt_sha256=record["receiptSha256"];args.recovery_sha256=key
                profiles=[(storage_target.FULL,"full"),(storage_target.STANDARD,"standard"),(storage_target.COMPACT,"compact")]
                if street=="flop":profiles.append((storage_target.POLICY,"compact"))
                for i,(profile,mode) in enumerate(profiles):
                    args.mode=mode;args.output=root/f"target-{i}.rls";args.target_intent=storage_target.target_intent(profile)
                    events=[]
                    with mock.patch.object(candidate,"worker",side_effect=AssertionError("retraining forbidden")),mock.patch.object(candidate,"available",return_value=10**10):
                        candidate.run(args,frame,lambda **x:events.append(x))
                    result=events[-1]["result"]
                    reader=open_policy if profile==storage_target.POLICY else open_study
                    with reader(args.output,result["manifestSha256"]) as db:
                        for field in ("frozenSource","frozenSourceSha256","physicalPolicySha256"):
                            self.assertEqual(db.meta["provenance"].get(field),result[field],field)
                        self.assertEqual(result["logicalPolicyBytesConsumed"],slots*4)
                        self.assertTrue(db.verify())
                # A result-only provenance field cannot substitute for an immutable
                # on-disk manifest. Inject omission before the writer serializes.
                actual=compact.bind_valued_source
                for i,(profile,mode) in enumerate(profiles[:3]):
                    args.mode=mode;args.output=root/f"wrong-{i}.rls";args.target_intent=storage_target.target_intent(profile)
                    def omit(*a,**kw):
                        bound=actual(*a,**kw);bound.pop("physicalPolicySha256",None);return bound
                    with mock.patch.object(compact,"bind_valued_source",side_effect=omit),mock.patch.object(candidate,"available",return_value=10**10):
                        with self.assertRaisesRegex(candidate.Failure,"verification"):
                            candidate.run(args,frame,lambda **x:None)
                    self.assertFalse(args.output.exists());self.assertTrue((folder/cpu_frozen.NAME).exists())
                    self.assertFalse(list(root.glob("*.partial")))

    def test_packed_bound_stream_current_street_checks_consumed_digest(self):
        frame=b"""riverline-flop-capacity/1
2c,7d,Jh,9s
500
1000
100
AcAd:1,QcQd:1
KcKd:1,AsAh:1
-
0/-/-/-/-
0/5000/-/-/-
"""
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/"packed"
            _,tree,slots=self.setup_spool(folder,frame,packed=True)
            with frozen_policy.PackedPhysicalPolicy(folder,slots,16) as fp:
                pins=fp.capture()
            provenance=dict(bits=16,policySourceEncoding=frozen_policy.FORMAT,**pins)
            stats={}
            with mock.patch.object(frozen_policy.PackedPhysicalPolicy,"capture",side_effect=AssertionError("redundant scan")):
                with compact.source(frame,folder,provenance,audit=True,source_stats=stats) as (_,_,meta,top,banks):
                    count=sum(1 for _ in banks)
                    self.assertEqual(count,tree.groups+1)
                    self.assertEqual(meta["provenance"]["policySha256"],pins["policySha256"])
            self.assertEqual(stats["captureSeconds"],0.)
            path=folder/frozen_policy.DATA
            initial=path.stat()
            with path.open("r+b") as fp: fp.write(b"\x02\x00")
            os.utime(path,ns=(initial.st_atime_ns,initial.st_mtime_ns))
            with compact.source(frame,folder,provenance,audit=False) as (_,_,_,_,banks):
                with self.assertRaisesRegex(ValueError,"digest mismatch|changed"):
                    for _ in banks: pass

    def test_value_only_native_group_cancel_and_capability_probe_no_training(self):
        from .parallel_full import Encoder
        from .replay import Replay
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/"source"
            g,tree,slots=self.setup_spool(folder)
            tree.layouts(g.masks,g.cards)
            with (folder/"policy.f32").open("rb") as fp:
                raw=np.fromfile(fp,"<f4",count=tree.units[0])
                top=np.concatenate([raw[n.offset:n.offset+len(n.edges)*tree.widths[n.seat]] for n in tree.trunk if n.kind=="d"])
                bank=np.fromfile(fp,"<f4",count=tree.infos[0][0])
            with self.assertRaises(InterruptedError):
                Encoder(tree,Replay(g,tree,top)).evaluate(1,bank,quality_response=False,cancel=lambda:True)
            expected="a"*40
            # Exercise the real manifest so the capability probe cannot drift
            # from the writer. Only the two native describe calls are simulated.
            exe = folder/"synthetic-exe"
            exe.write_bytes(b"test")
            base = f"compact-study/2 source={expected} average=physical-average/2 rounds=1000 bits=8,16,32 streets=3,4,5".encode()
            packed = f"compact-study-packed/1 source={expected} average={frozen_policy.FORMAT} rounds=1000 bits=8,16,32 streets=3,4,5".encode()
            with mock.patch.object(candidate.subprocess, "check_output", side_effect=[base, packed]) as run:
                result = candidate.storage_capabilities(exe, expected)
                self.assertEqual(result["storagePolicyStreets"], ["flop", "turn", "river"])
                self.assertEqual(result["sourceEncodings"], ["physical-average/2", frozen_policy.FORMAT])
                self.assertEqual([call.args[0] for call in run.call_args_list],
                                 [[exe, "--describe-v2"], [exe, "--describe-packed-v1"]])
