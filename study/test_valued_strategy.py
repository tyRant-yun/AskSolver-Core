"""Valued navigation must not decode any metric plane or replay a river."""
from copy import deepcopy
from pathlib import Path
import json
import os
import subprocess
import sys
from unittest import TestCase,mock
import unittest

from study import reports, physical
from study.replay import Replay
from study.stream_reader import strategy_query
from study.store import open_study
from study.test_stream_reader import _open, _Planes, _spec

def projected(full):
    x=deepcopy(full)
    def blank(row):
        for k in ("ev","eq","eqr","actionEv","bestEvBb","actionLossBb","strategyLossBb"):
            if k in row:row[k]=None
    def node(row):
        row.update(ev=[None,None],eq=[None,None],eqr=[None,None],valueStatus="stored-deferred")
    if "rows" in x:
        node(x["node"])
        for row in x["rows"]:blank(row)
        for row in x["classes"].values():blank(row)
    else:node(x)
    return x

class StoredStrategy(TestCase):
    def test_s2_planes_and_data_contract(self):
        planes=_Planes(_spec())
        with _open(planes) as db:
            path=[0,0,"3c",0,0,"4d"]
            result=strategy_query(db,"strategy-range",path,0)
            self.assertTrue(planes.reads)
            self.assertEqual({r[1] for r in planes.reads},{"strategies"})
            self.assertEqual(result,projected(reports.range_report(db,path,0)))

    @unittest.skipUnless(os.environ.get("VALUED_QA_PROFILES") and os.environ.get("VALUED_QA_OLD_CORE"),
                         "public frozen profile cube/old reader not supplied")
    def test_actual_archives_old_reader_oracle(self):
        root=Path(os.environ["VALUED_QA_PROFILES"])
        old=Path(os.environ["VALUED_QA_OLD_CORE"])
        jobs=[(d,m) for d in ("base","new","medium","current") for m in ("full","standard","compact","s2")
              if (root/d/(m+".rls")).exists()]
        self.assertTrue(jobs)
        for group,mode in jobs:
            with self.subTest(group=group,mode=mode):
                file=root/group/(mode+".rls")
                receipt=json.loads((root/group/(mode+".json")).read_text())
                argv=[sys.executable,"-B","-m","study.view",str(file),receipt["manifestSha256"],"serve"]
                proc=subprocess.Popen(argv,cwd=old,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
                try:
                    self.assertEqual(json.loads(proc.stdout.readline()),{"ready":True})
                    def oracle(op,path,seat=0):
                        proc.stdin.write(json.dumps(dict(op=op,path=path,seat=seat))+"\n");proc.stdin.flush()
                        result=json.loads(proc.stdout.readline())
                        self.assertNotIn("error",result)
                        return result
                    with open_study(file,receipt["manifestSha256"]) as info:
                        board=info.meta["game"]["board"]
                        from cuda.worker.game import DECK
                        deals=[c for c in DECK if c not in board]
                        paths=[[],[0]]
                        if len(board)==3:
                            turn=deals[0];river=deals[1]
                            paths.extend([[0,0],[0,0,turn],[0,0,turn,0,0],[0,0,turn,0,0,river],[0,0,turn,0,0,river,0]])
                        elif len(board)==4:
                            paths.extend([[0,0],[0,0,deals[0]],[0,0,deals[0],0]])
                    for path in paths:
                        for seat in (0,1):
                            expect=oracle("range",path,seat)
                            with open_study(file,receipt["manifestSha256"]) as db:
                                with mock.patch.object(Replay,"run",side_effect=AssertionError("valued replay")):
                                    if isinstance(db._blocks,physical.PhysicalBlocks):
                                        with mock.patch.object(db._blocks,"_decode",side_effect=AssertionError("value bank decode")):
                                            result=strategy_query(db,"strategy-range",path,seat)
                                            self.assertEqual(result,projected(expect))
                                            self.assertIsNone(db._blocks.replay)
                                            self.assertLessEqual(db._blocks.used+db._blocks.policy_used,physical._CACHE_BYTES)
                                    else:
                                        original=db._blocks.read
                                        def read(group,name,*a):
                                            self.assertEqual(name,"strategies")
                                            return original(group,name,*a)
                                        with mock.patch.object(db._blocks,"read",side_effect=read):
                                            result=strategy_query(db,"strategy-range",path,seat)
                                            self.assertEqual(result,projected(expect))
                                self.assertEqual(reports.range_report(db,path,seat),expect)
                                self.assertEqual(reports.node(db,path),oracle("node",path))
                    # Force oversized banks with tiny budget, using exactly the
                    # same production logic; actual native >32MiB field remains separate.
                    if mode!="s2" and len(board)<5:
                        river_path=paths[-2]
                        expect=oracle("range",river_path,0)
                        with mock.patch.object(physical,"_CACHE_BYTES",1),open_study(file,receipt["manifestSha256"]) as db:
                            b=db._blocks
                            with mock.patch.object(b,"_decode",wraps=b._decode) as dec:
                                value=reports.range_report(db,river_path,0)
                                self.assertEqual(value,expect)
                                self.assertEqual(dec.call_count,1)
                                self.assertFalse(b.cache)
                                self.assertFalse(b.policy_cache)
                            # Report retains only exact node-size slices; repeated
                            # value and action reads must not replay again.
                            with mock.patch.object(b,"_decode",side_effect=AssertionError("repeated value bank")):
                                self.assertEqual(reports.range_report(db,river_path,0),expect)
                            self.assertIsNone(b.temporary_policy)
                    print(json.dumps(dict(group=group,mode=mode,archiveBytes=file.stat().st_size,
                                          paths=len(paths),seats=2,boards=len(board))))
                finally:
                    proc.stdin.close();proc.wait(20);proc.stdout.close()
