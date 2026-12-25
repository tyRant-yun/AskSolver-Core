"""Actual host C++ decoder and S3 writer with a deterministic public native source.

No new CUDA solve. The independent old physical RLP is test-only.
"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest
import subprocess

from . import gpu_frozen, rlp, archive
from .capacity import Budget
from .store import open_study
from .policy_archive import _witness_sha
from .stream_eval import _library
from .test_stream_eval import positions

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"cuda"/"worker"))
from test_packed_native import data, Pulls, physical_payload
import packed_native
import e6m9
import resident_layout


def fixture(folder,shared=True):
    frame,game,tree,train=data(shared)
    quality=dict(basis="gpu-checkpoint",halfPct=1.2,targetHalfPct=.1,targetMet=False,stopReason="iteration-limit")
    src=folder/"source.native"
    pulls=Pulls(train)
    native=packed_native.write(src,frame,game,tree,train,pulls,rounds=64,build_sha256="a"*64,checkpoint=quality)
    native.update(inputSha256=sha256(frame).hexdigest(),buildSha256="a"*64,rounds=64,sourceQuality=quality,publicNodes=tree.nodes)
    return src,native,frame,game,tree,train,pulls


def old_oracle(path,frame,game,tree,train,pulls):
    reader=rlp._reader(None)
    with path.open("wb") as fp:
        banks=physical_payload(fp,game,tree,train,pulls)
        summary=dict(inputSha256=sha256(frame).hexdigest(),algorithm=e6m9.ALGORITHM,
                     publicNodes=tree.nodes,handCounts=game.widths,fp32TableBytes=tree.state,
                     estimatedGpuBufferBytes=train.estimate,
                     trainingLayout=resident_layout.description(tree,train,True,True),
                     gpu=dict(rounds=64,nodes=tree.nodes,state_bytes=train.state),
                     memory=dict(resident_samples=1),policyValidated=True,
                     quality="not-evaluated",contextVerified=True)
        digest=reader.write_manifest(fp,json.dumps(dict(format=reader.FORMAT,outcome="complete",
            input=frame.decode(),banks=banks,summary=summary)).encode())
    return digest,banks


class NativeStudy(unittest.TestCase):
    def test_exact_valued_formats_and_legacy_block_bytes(self):
        for shared in (True,False):
            with self.subTest(shared=shared),TemporaryDirectory() as temp:
                folder=Path(temp);test_only=folder/"oracle";test_only.mkdir()
                src,r,frame,g,t,tr,pulls=fixture(folder,shared)
                old=test_only/"oracle.rlp";pin,hashes=old_oracle(old,frame,g,t,tr,pulls)
                commit=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
                for mode in ("full","standard","compact"):
                    final=folder/(mode+".rls");reference=test_only/(mode+".rls")
                    actual=gpu_frozen.save_native_s3(src,r["manifestSha256"],final,mode=mode,
                        source_commit=commit,expected=r,budget=Budget())
                    baseline=archive.save_tree(old,pin,reference,mode=mode)
                    self.assertEqual(actual["physicalBankSha256"],hashes)
                    self.assertEqual(actual["maximumError"],baseline["maximumError"])
                    self.assertFalse(actual["archiveByteVerified"])
                    self.assertTrue(actual["archiveSampledReadback"])
                    self.assertTrue(actual["targetWitness"]["verification"]["rootReadback"])
                    self.assertEqual(actual["logicalPolicyBytesConsumed"],t.state//2)
                    self.assertFalse(actual["archiveSemanticVerified"])
                    self.assertEqual(actual["quality"],"not-evaluated")
                    self.assertFalse(actual["sourceQuality"]["targetMet"])
                    self.assertEqual(actual["frozenSource"]["topologySha256"],_witness_sha(t))
                    self.assertLessEqual(actual["maxPhysicalBankBytes"],actual["plan"]["largestPhysicalBankBytes"])
                    self.assertLessEqual(actual["maxNativeBankBytes"],actual["plan"]["largestNativeBankBytes"])
                    with open_study(final,actual["manifestSha256"]) as new,open_study(reference,baseline["manifestSha256"]) as legacy:
                        # Explicit CI acceptance scans actual full archive bytes;
                        # this is deliberately not the default runtime gate.
                        self.assertTrue(new.verify())
                        self.assertEqual(new.meta["storageMode"],mode)
                        self.assertNotIn("manifestSha256",new.meta["provenance"])
                        self.assertEqual({k:x[2] for k,x in new._blocks.index.items()},
                                         {k:x[2] for k,x in legacy._blocks.index.items()})
                        # Actual cold root, turn, river metrics from legacy reader.
                        for pos in ([],[0,0,"3c"],[0,0,"3c",0,0,"4d"]):
                            self.assertEqual(new.summary(pos),legacy.summary(pos))
                self.assertFalse(list(folder.glob("*.rlp")))
                self.assertFalse(list(folder.glob("*.partial")))

    def test_source_corruption_identity_capacity_cancel_fail_closed(self):
        with TemporaryDirectory() as temp:
            folder=Path(temp);src,r,*_=fixture(folder)
            commit=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
            dest=folder/"test.rls"
            kwargs=dict(mode="standard",source_commit=commit,expected=r)
            with self.assertRaisesRegex(ValueError,"source identity mismatch"):
                gpu_frozen.save_native_s3(src,r["manifestSha256"],dest,**{**kwargs,"expected":dict(r,buildSha256="b"*64)})
            with self.assertRaisesRegex(ValueError,"insufficient host"):
                gpu_frozen.save_native_s3(src,r["manifestSha256"],dest,host_room=1,**kwargs)
            with self.assertRaises(InterruptedError):
                gpu_frozen.save_native_s3(src,r["manifestSha256"],dest,cancel=lambda:True,**kwargs)
            with packed_native.NativePolicy(src,r["manifestSha256"]) as db:
                offset=db.offsets[-1][-1]
            with src.open("r+b") as f:
                f.seek(offset);raw=f.read(1);f.seek(offset);f.write(bytes([raw[0]^1]))
            with self.assertRaisesRegex(ValueError,"chunk checksum"):
                gpu_frozen.save_native_s3(src,r["manifestSha256"],dest,**kwargs)
            self.assertFalse(dest.exists())
            self.assertFalse(list(folder.glob("*.partial")))
            self.assertFalse(list(folder.glob("*.rlp")))


if __name__=="__main__":unittest.main()
