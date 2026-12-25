"""No training: compare independent shape/map census with pinned zero-round worker."""
import numpy as np
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unittest
from research.cpu_freeze_census import census
from study.test_compact import FRAME

PAIRED = b"""riverline-flop-capacity/1
7c,7d,Ah
200
400
1
AcKc:0.5,AdKd:0.5,2s3s:0.7
AcQc:0.9,AdQd:0.9,9hTs:1
1/-/5000/5000/5000
0/3300/-/-/-
0/-/5000/-/-
"""

def direct(frame, board, start):
    head=frame.splitlines()
    head[1]=board
    for i in range(start-3): head[7+i]=b"-"
    return b"\n".join(head)+b"\n"

class Census(unittest.TestCase):
    def test_symmetry_and_forced_rows(self):
        q=census(FRAME)
        full=census(FRAME,False)
        self.assertEqual(q["nativeTurnRepCount"],36)
        self.assertEqual(q["nativeRiverRepCount"],1429)
        self.assertGreater(q["physicalForcedSlots"],0)
        self.assertEqual(full["cells"],full["physicalNonforcedSlots"])
        self.assertLess(q["cells"],full["cells"])
        self.assertEqual(q["physicalFP32Spool"],full["physicalFP32Spool"])
        self.assertEqual(q["packed16"]["canonicalAverageOnly"],2*q["cells"])
    def test_weight_and_paired_flop(self):
        q=census(FRAME.replace(b"AdKs:0.5", b"AdKs:0.5000000000000001"))
        self.assertEqual(q["nativeTurnRepCount"],49)
        self.assertEqual(q["nativeRiverRepCount"],2352)
        self.assertIn([0,1],census(PAIRED)["transpositions"])
    @unittest.skipUnless(os.environ.get("COMPACT_CENSUS_EXE"), "needs pinned worker for zero-round admission check")
    def test_native_shape(self):
        exe=Path(os.environ["COMPACT_CENSUS_EXE"]).resolve()
        fixtures = [FRAME,FRAME.replace(b"AdKs:0.5", b"AdKs:0.5000000000000001"),PAIRED, direct(FRAME,b"Jh,9d,2d,3c",4),direct(FRAME,b"Jh,9d,2d,3c,4d",5)]
        for frame in fixtures:
            for iso in [True,False]:
                q=census(frame,iso)
                with TemporaryDirectory() as tmp:
                    result=subprocess.run([exe,"study-v2","16","1","0","512",
                                            "iso" if iso else "full","0","0","1","0"],
                                           cwd=tmp,input=frame,capture_output=True,check=True,timeout=30)
                data=dict(re.findall(r"(\w+)=(\S+)",result.stdout.decode()))
                self.assertEqual(int(data["cells"]),q["cells"])
                self.assertEqual(int(data["decisions"]),q["decisions"])
                self.assertEqual(int(data["full_cells"]),q["physicalNonforcedSlots"] if len(q["board"])==3 else q["physicalSlots"])
                self.assertEqual(int(data["turns"]),q["nativeTurnRepCount"])
                self.assertEqual(int(data["rivers"]),q["nativeRiverRepCount"])
                self.assertEqual(int(data["nodes"]),q["nodes"])
                self.assertEqual(int(data["banks"]),4*q["cells"]+8*q["decisions"])
    @unittest.skipUnless(os.environ.get("COMPACT_CENSUS_EXE"), "needs pinned worker for tiny actual frozen bytes")
    def test_packed_physical_lossless_handoff(self):
        # One direct river, one round, no archive writer or wide calculation.
        # This tests exact representation of emitted codes, not canonical export.
        frame=direct(FRAME,b"Jh,9d,2d,3c,4d",5)
        q=census(frame)
        exe=Path(os.environ["COMPACT_CENSUS_EXE"]).resolve()
        for bits in (8,16):
            with TemporaryDirectory() as tmp:
                subprocess.run([exe,"study-v2",str(bits),"1","1","512","iso","0","0","1","0"], cwd=tmp,input=frame,capture_output=True,check=True,timeout=30)
                raw=(Path(tmp)/"policy.f32").read_bytes()
            floats=np.frombuffer(raw,dtype="<f4")
            packed=floats.astype("u1" if bits==8 else "<u2")
            self.assertEqual(len(raw),q["physicalFP32Spool"])
            self.assertEqual(len(packed.tobytes()),q["packed8" if bits==8 else "packed16"]["physicalPackedSpool"])
            self.assertEqual(packed.astype("<f4").tobytes(),raw)

if __name__=="__main__":
    unittest.main()
