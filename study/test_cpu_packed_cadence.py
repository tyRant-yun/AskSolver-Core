"""CPU packed physical transport and adaptive cadence orthogonality gate.

Synthetic direct river only; no user ranges, wide tree, paid or GPU operation.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from . import candidate, compact
from .store import open_study
from .test_frozen_policy import SMALL
from .test_native_cadence import FRAME


class CombinedAdmission(unittest.TestCase):
    def test_transport_decode_reserve_survives_serial_fallback(self):
        _, tree=compact.geometry(SMALL)
        native=dict(bits=16,banks=1024,workspace=1024,replay=0,budget=10**10,bound="ram")
        legacy=candidate.capacity(tree,native,10**10,10**10,"compact",audit=False,threads=1)
        packed=candidate.capacity(tree,native,10**10,10**10,"compact",audit=False,threads=1,native_export=True)
        self.assertEqual(packed["spoolBytes"]*2,legacy["spoolBytes"])
        decode=packed["nativeSpoolDecodeBytes"]
        self.assertGreater(decode,0)
        self.assertEqual(packed["saveBytes"],legacy["saveBytes"]+decode)
        self.assertEqual(packed["serialSaveBytes"],legacy["serialSaveBytes"]+decode)
        proposed=dict(packed,encoderWorkers=2,saveBytes=packed["saveBytes"]+1024)
        self.assertFalse(candidate.serial_if_headroom_changed(proposed,packed["serialSaveBytes"]-1,"compact",False))
        self.assertTrue(candidate.serial_if_headroom_changed(proposed,packed["serialSaveBytes"],"compact",False))
        self.assertEqual(proposed["saveBytes"],packed["serialSaveBytes"])


@unittest.skipUnless(os.environ.get("COMPACT_COMBINED_EXE"), "requires pinned combined native executable")
class CombinedNative(unittest.TestCase):
    def test_actual_cli_composition_same_policy_and_quality(self):
        exe=Path(os.environ["COMPACT_COMBINED_EXE"]).resolve()
        cmd=[sys.executable,"-B","-m","study.candidate"]
        evidence=[]
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            manifest=folder/"manifest.json"
            base=[str(exe),str(manifest),"--request-id","combined-native"]
            pin=json.loads(subprocess.check_output([*cmd,"seal",*base]))["pin"]

            def run(label, *, packed=False, adaptive=False, target=1e-9, ms=0, invalid=False):
                dest=folder/(label+".rls")
                args=[*cmd,"run",*base,"--pin",pin,"--output",str(dest),
                      "--bits","16","--threads","1","--rounds","30","--memory","512",
                      "--mode","compact","--target",str(target),"--interval","3","--time-ms",str(ms)]
                if packed:
                    args.append("--native-export")
                if adaptive:
                    args.extend(("--quality-cadence","adaptive-v1"))
                    if not invalid:
                        args.extend(("--quality-max-gap","10"))
                result=subprocess.run(args,input=FRAME,capture_output=True,timeout=40)
                events=[json.loads(line) for line in result.stdout.splitlines()]
                if invalid:
                    self.assertNotEqual(result.returncode,0)
                    self.assertEqual(events[-1]["code"],"quality-cadence-arguments")
                    self.assertFalse(dest.exists())
                    return
                self.assertEqual(result.returncode,0,(events[-1],result.stderr))
                q=next(event["result"] for event in events if event["stage"]=="preflight")
                receipt=events[-1]["result"]
                p=receipt["provenance"]
                quality=next(event["data"] for event in events if "quality_profile" in event.get("data",{}))
                self.assertEqual(quality["quality_profile"],"adaptive-v1" if adaptive else "fixed-target")
                self.assertEqual(int(quality["final_checked_round"]),p["rounds"])
                self.assertEqual("qualityCadence" in p,adaptive)
                self.assertEqual("qualityCadence" in q,adaptive)
                self.assertEqual("nativeFreezeRead" in receipt,packed)
                self.assertEqual("sourceSpoolEncoding" in q,packed)
                self.assertIn("final_quality_s",receipt["nativeTimings"])
                self.assertIn("step_s",receipt["nativeTimings"])
                if adaptive:
                    c=p["qualityCadence"]
                    self.assertEqual(c["finalCheckedRound"],p["rounds"])
                    self.assertEqual(c["targetCbb"],target)
                    self.assertEqual(c["checks"],int(quality["quality_checks"]))
                    self.assertEqual(c["maxGap"],10)
                    self.assertEqual(c["checkedRounds"][0],1)
                    self.assertEqual(c["checkedRounds"][-1],p["rounds"])
                    self.assertEqual(len(c["checkTriggers"]),c["checks"])
                    self.assertTrue(all(1<=b-a<=10 for a,b in zip(c["checkedRounds"],c["checkedRounds"][1:])))
                if packed:
                    self.assertEqual(receipt["nativeFreezeRead"]["nativeSpoolBytes"],q["spoolBytes"])
                    self.assertEqual(q["spoolBytes"]*2,receipt["nativeFreezeRead"]["logicalSpoolBytes"])
                    self.assertEqual(p["nativePolicy"]["dtype"],"u16le")
                with open_study(dest,receipt["manifestSha256"]) as db:
                    self.assertTrue(db.verify())
                    summary=db.summary([])
                    block_hashes={str(k):v[2] for k,v in db._blocks.index.items()}
                evidence.append(dict(label=label,packed=packed,adaptive=adaptive,
                                     target=target,timeMs=ms,quality=quality,receipt=receipt,preflight=q,
                                     blockHashes=block_hashes))
                return p, summary, block_hashes

            fixed=run("fixed-legacy")
            packed=run("fixed-packed",packed=True)
            adaptive=run("adaptive-legacy",adaptive=True)
            both=run("adaptive-packed",packed=True,adaptive=True)
            for p,node,blocks in (fixed,packed,adaptive,both):
                self.assertEqual((p["rounds"],p["stop"],p["targetMet"]),(30,"rounds",False))
                self.assertEqual(p["policySha256"],fixed[0]["policySha256"])
                self.assertEqual(p["halfCbb"],fixed[0]["halfCbb"])
                self.assertEqual(p["evCbb"],fixed[0]["evCbb"])
                self.assertEqual(p["brCbb"],fixed[0]["brCbb"])
                self.assertEqual(node,fixed[1])
                self.assertEqual(blocks,fixed[2])
            p,*_=run("adaptive-packed-target",packed=True,adaptive=True,target=1000000)
            self.assertEqual((p["rounds"],p["stop"],p["solverTargetMet"]),(1,"target",True))
            p,*_=run("adaptive-packed-time",packed=True,adaptive=True,ms=1)
            self.assertIn(p["stop"],("time","rounds"))
            self.assertEqual(p["qualityCadence"]["finalCheckedRound"],p["rounds"])
            self.assertFalse(p["targetMet"])
            run("invalid-missing-max",packed=True,adaptive=True,invalid=True)
        out=os.environ.get("COMPACT_COMBINED_EVIDENCE")
        if out:
            Path(out).write_text(json.dumps(evidence,indent=2),"utf8")


if __name__=="__main__":
    unittest.main()
