"""Native-width physical freeze opt-in proof, tiny fixtures only."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import compact, frozen_policy
from .capacity import Budget
from .store import open_study
from research.cpu_freeze_census import census
from research.test_cpu_freeze_census import direct
from .test_compact import FRAME


SMALL = b"""riverline-flop-capacity/1
2c,7d,Jh
500
1000
100
AcAd:1,QcQd:1
KcKd:1,AsAh:1
0/-/-/-/-
0/-/-/-/-
0/5000/-/-/-
"""


def packed_fixture(folder, codes, bits):
    dtype, npdtype = frozen_policy.DTYPES[bits]
    code = np.array(codes, dtype=npdtype)
    (folder/frozen_policy.DATA).write_bytes(code.tobytes())
    descriptor = dict(format=frozen_policy.FORMAT,dtype=dtype,bits=bits,slots=len(code),
                      bytes=code.nbytes,order="physical-average/2",forcedCode=1,
                      normalization="positive-sum-uniform-zero/1")
    (folder/frozen_policy.DESCRIPTOR).write_text(json.dumps(descriptor),"ascii")
    return code.astype("<f4")


class PackedTransport(unittest.TestCase):
    def test_exact_codes_and_raw_logical_digests(self):
        for bits in (8,16,32):
            with TemporaryDirectory() as tmp:
                folder=Path(tmp)
                codes = [0,1,13,255] if bits==8 else [0,1,255,65535] if bits==16 else [0,1,0.125,65535.25]
                raw=packed_fixture(folder,codes,bits)
                with frozen_policy.PackedPhysicalPolicy(folder,len(raw),bits) as reader:
                    pin=reader.capture()
                    left=reader.read_words(1)
                    right=reader.read_words(3)
                    self.assertEqual(np.concatenate((left,right)).tobytes(),raw.tobytes())
                    self.assertEqual(pin["policySha256"],sha256(raw).hexdigest())
                    self.assertEqual(pin["nativePolicySha256"],sha256(reader.path.read_bytes()).hexdigest())
                    self.assertEqual(reader.finish(),pin)
    def test_bounded_scan(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            q=frozen_policy.SCAN_WORDS+12345
            packed_fixture(folder,np.arange(q,dtype=np.uint32)%256,8)
            with frozen_policy.PackedPhysicalPolicy(folder,q,8) as reader:
                reader.capture()
                while reader.pos<reader.slots:
                    reader.read_words(min(3333,reader.slots-reader.pos))
                reader.finish()
                self.assertLess(reader.stats["maxReadSlots"],q)
                self.assertEqual(reader.stats["peakDecodedBytes"],frozen_policy.SCAN_WORDS*4)

    def test_truncation_trailing_metadata_digest_and_cancel(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            packed_fixture(folder,[0,1,255],8)
            path=folder/frozen_policy.DATA
            desc=folder/frozen_policy.DESCRIPTOR
            original=path.read_bytes()
            for corrupted in (original[:-1],original+b"x"):
                path.write_bytes(corrupted)
                with self.assertRaises(ValueError):
                    frozen_policy.PackedPhysicalPolicy(folder,3,8)
            path.write_bytes(original)
            metadata=desc.read_bytes()
            desc.write_bytes(metadata.replace(b'"forcedCode": 1',b'"forcedCode": 0'))
            with self.assertRaises(ValueError):
                frozen_policy.PackedPhysicalPolicy(folder,3,8)
            desc.write_bytes(metadata)
            with frozen_policy.PackedPhysicalPolicy(folder,3,8) as reader:
                with self.assertRaises(InterruptedError):
                    reader.capture(lambda:True)
                reader.capture()
                reader.read_words(1)
                with self.assertRaises(ValueError):
                    reader.finish()
            with frozen_policy.PackedPhysicalPolicy(folder,3,8) as reader:
                reader.capture()
                identity=path.stat()
                path.write_bytes(b"\x01"+original[1:])
                os.utime(path,ns=(identity.st_atime_ns,identity.st_mtime_ns))
                reader.read_words(3)
                with self.assertRaisesRegex(ValueError,"digest mismatch|changed"):
                    reader.finish()


@unittest.skipUnless(os.environ.get("COMPACT_PACKED_EXE"),"needs isolated native packed candidate")
class NativeDelivery(unittest.TestCase):
    def freeze(self, folder, frame, bits, packed):
        exe=Path(os.environ["COMPACT_PACKED_EXE"]).resolve()
        folder.mkdir()
        cmd=[exe,"study-packed-v1" if packed else "study-v2",str(bits),"1","1","512","iso","0","0","1","0"]
        result=subprocess.run(cmd,cwd=folder,input=frame,capture_output=True,check=True,timeout=40)
        fields=dict(re.findall(r"(\w+)=(\[[^\]]*\]|\S+)",result.stdout.decode()))
        provenance=dict(bits=bits,rounds=int(fields["rounds"]),stop=fields["stop"],
                        halfCbb=float(fields["half_cbb"]),targetCbb=0.,targetMet=False,
                        evCbb=json.loads(fields["ev"]),brCbb=json.loads(fields["br"]),
                        scoreSource="training")
        if packed:
            provenance["policySourceEncoding"]=frozen_policy.FORMAT
        return provenance, float(fields["freeze_s"])

    def test_physical_native_matches_legacy_all_streets(self):
        # Unchanged representative maps, blockers and forced rows on actual native outputs.
        for frame in (SMALL,direct(FRAME,b"Jh,9d,2d,3c",4),direct(FRAME,b"Jh,9d,2d,3c,4d",5)):
            q=census(frame)
            for bits in (8,16,32):
                with TemporaryDirectory() as tmp:
                    folder=Path(tmp)
                    self.freeze(folder/"legacy",frame,bits,False)
                    self.freeze(folder/"packed",frame,bits,True)
                    old=(folder/"legacy/policy.f32").read_bytes()
                    self.assertEqual(len(old),q["physicalFP32Spool"])
                    with frozen_policy.PackedPhysicalPolicy(folder/"packed",q["physicalSlots"],bits) as reader:
                        pin=reader.capture()
                        self.assertEqual(pin["policySha256"],sha256(old).hexdigest())
                        # Sequential fixed-size chunks: never materialize a whole large spool.
                        offset=0
                        while offset<q["physicalSlots"]:
                            size=min(127,q["physicalSlots"]-offset)
                            self.assertEqual(reader.read_words(size).tobytes(),old[offset*4:(offset+size)*4])
                            offset+=size
                        self.assertEqual(reader.finish(),pin)
                    self.assertFalse((folder/"packed/policy.f32").exists())

    def test_archive_modes_identical_frozen_planes(self):
        # One real freeze each; reuse its immutable spools for all archive modes.
        results=[]
        for bits in (8,16):
            with TemporaryDirectory() as tmp:
                folder=Path(tmp)
                legacy,ft1=self.freeze(folder/"legacy",SMALL,bits,False)
                packed,ft2=self.freeze(folder/"packed",SMALL,bits,True)
                physical_stats={}
                with compact.source(SMALL,folder/"legacy",legacy,audit=False) as a, compact.source(
                    SMALL,folder/"packed",packed,audit=False,source_stats=physical_stats
                ) as b:
                    self.assertEqual(a[2]["provenance"]["policySha256"],b[2]["provenance"]["policySha256"])
                    self.assertTrue(np.array_equal(a[3],b[3]))
                    for x,y in zip(a[4],b[4],strict=True):
                        self.assertEqual(x[0],y[0])
                        self.assertTrue(all(np.array_equal(i,j) for i,j in zip(x[1:],y[1:],strict=True)))
                q=census(SMALL)
                self.assertLessEqual(physical_stats["peakDecodedBytes"],max(frozen_policy.SCAN_WORDS*4, max(a[1].units)*4))
                for mode in ("compact","standard","full"):
                    archives=[]
                    for which,p in (("legacy",legacy),("packed",packed)):
                        dest=folder/(which+"-"+mode+".rls")
                        options=dict(budget=Budget(library=folder),cancel=lambda:False,progress=lambda i,n:None)
                        if mode=="full":
                            receipt=compact.save_full(SMALL,folder/which,dest,p,**options,workers=1,publishing=lambda:None)
                        else:
                            receipt=compact.save_shared(SMALL,folder/which,dest,p,**options,mode=mode,audit=False)
                        with open_study(dest,receipt["manifestSha256"]) as db:
                            self.assertTrue(db.verify())
                            root=db.summary([])
                            turn=db.summary([0,0,"9s"])
                            river=db.summary([0,0,"9s",0,0,"4c"])
                            # Every authenticated block, including action EV/EQ caches, must match.
                            blocks={key:v[2] for key,v in db._blocks.index.items()}
                        archives.append((receipt,blocks,[root,turn,river]))
                    a,b=archives
                    self.assertEqual(a[0]["provenance"]["policySha256"],b[0]["provenance"]["policySha256"])
                    self.assertEqual(a[1],b[1])
                    self.assertEqual(a[2],b[2])
                    results.append(dict(bits=bits,mode=mode,legacyFreezeSeconds=ft1,
                                        nativeFreezeSeconds=ft2,physicalInputBytes=q["physicalFP32Spool"],
                                        nativeInputBytes=physical_stats["nativeSpoolBytes"],
                                        nativeRead=b[0]["nativeFreezeRead"],blockCount=len(b[1]),
                                        legacyBytes=a[0]["archiveBytes"],nativeBytes=b[0]["archiveBytes"]))
        if os.environ.get("COMPACT_PACKED_EVIDENCE"):
            Path(os.environ["COMPACT_PACKED_EVIDENCE"]).write_text(json.dumps(results,indent=2),"utf8")


if __name__=="__main__":
    unittest.main()
