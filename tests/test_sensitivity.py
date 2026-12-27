"""Independent direct enumeration of the tiny river and scenario risk table."""
from itertools import product
from unittest import TestCase

import numpy as np

from node_lock import opponent
from node_lock.sensitivity import run
from tests.test_node_lock import river, value, make_study
from tests.test_opponent import request, rule


class Sensitivity(TestCase):
    def test_weighted_mean_wrong_read_and_robust_bound(self):
        db=river(self)
        q=request(db,scales=(0., .2, .5, .8, 1.))
        q["rule"]["scenarios"][1]["weight"]=3
        preview=opponent.preview(db,q,memory_bytes=512<<20)
        result=run(db,q,memory_bytes=512<<20)
        self.assertEqual(result["reportSha256"],preview["reportSha256"])
        self.assertEqual(result["windowBuilds"],1)
        v=result["variants"]
        self.assertEqual(len(v),5)
        b=[r["strategy"][1] for r in db.policy_page([],0)["rows"]]
        c=[r["strategy"][1] for r in db.policy_page([1],1)["rows"]]
        see=result["hero"]
        self.assertEqual(see["actions"],["fold","call"])
        mix=[[b[0]*(1-r["scale"]), b[1]] for r in v]
        pure=list(product((0.,1.),repeat=2))
        best=lambda bets:max(-value(bets,p) for p in pure)
        base=[-value(x,c) for x in mix]
        self.assertAlmostEqual(result["baseline"]["evBb"][1],best(b))
        for i,side in enumerate(v):
            self.assertAlmostEqual(side["heroEvBb"],best(mix[i]))
            self.assertAlmostEqual(side["deltaBb"],best(mix[i])-best(b))
            self.assertAlmostEqual(side["exploitBb"],best(mix[i])-base[i])
            self.assertAlmostEqual(side["frozenHeroEvBb"],base[i])
            self.assertAlmostEqual(side["restricted"]["halfNashConvBb"],0.)
            calls=[r["scenarios"][i][1] for r in see["rows"]]
            for j,bet in enumerate(mix):
                self.assertAlmostEqual(result["risk"]["payoffsBb"][i][j],-value(bet,calls))
            denom=10*mix[i][0]+mix[i][1]
            self.assertAlmostEqual(side["observe"]["reach"],denom/11)
        weights=np.array([r["weight"] for r in v])
        expected=max(np.average([-value(x,calls) for x in mix],weights=weights) for calls in pure)
        risk=result["risk"]
        self.assertAlmostEqual(risk["mean"]["meanBb"],expected)
        self.assertGreaterEqual(risk["robust"]["worstGainBb"],-1e-12)
        self.assertGreaterEqual(risk["certificate"]["upperBb"]+1e-12,risk["robust"]["worstGainBb"])
        # Check a grid of correlated strategies as a lower bound on the best
        # achievable worst-case gain. The returned dual must upper-bound it.
        grid=np.linspace(0,1,21)
        oracle=max(min(-value(x,y)-u for x,u in zip(mix,base)) for y in product(grid,repeat=2))
        self.assertLessEqual(oracle,risk["certificate"]["upperBb"]+1e-10)
        self.assertAlmostEqual(risk["certificate"]["gapBb"],
                               risk["certificate"]["upperBb"]-risk["robust"]["worstGainBb"])
        for name in ("source","light","mean","robust"):
            calls=[r[name][1] for r in see["rows"]]
            for x,ev in zip(mix,risk[name]["returnsBb"],strict=True):
                self.assertAlmostEqual(ev,-value(x,calls))
        self.assertGreater(see["switchCount"],0)
        self.assertIn("KcKd",[s["combo"] for s in see["switches"]])

    def test_equilibrium_keeps_constrained_and_open_best_replies_separate(self):
        db=river(self)
        q=request(db,scales=(0.,1.))
        q.update(mode="equilibrium",rounds=128)
        result=run(db,q,memory_bytes=512<<20)
        base=result["baseline"]
        self.assertAlmostEqual(result["variants"][0]["heroEvBb"],base["evBb"][1])
        last=result["variants"][1]
        self.assertAlmostEqual(last["lock"]["frequencies"][1],1/11,delta=.01)
        self.assertGreaterEqual(last["unrestricted"]["halfNashConvBb"]+1e-12,last["restricted"]["halfNashConvBb"])
        self.assertIn("targetMet",last)
        self.assertEqual(result["risk"]["basis"],"realized-opponent-policies")

    def test_multistreet_reach_and_cancel(self):
        db=make_study(self,"2c,7d,Jh,9s",["-","0/5000/-/-/-","0/5000/-/-/-"],200)
        root=rule(street="turn",filter="all",change=-.5)
        later=rule(id="later",filter="all",path=[0,0,"3d"],change=-.25)
        q=request(db,root,later,scales=(.5,1.),observe=(0,0,"3d",1))
        q["rule"]["inspect"]["index"]=1
        result=run(db,q,memory_bytes=512<<20)
        child=result["selection"]["sites"][1]
        self.assertGreater(child["modelReach"],child["referenceReach"])
        self.assertLess(child["modelReach"],1/44)
        calls=iter([False]*10+[True]*500)
        with self.assertRaises(InterruptedError):
            run(db,q,memory_bytes=512<<20,cancel=lambda:next(calls))

    def test_wire_page_never_splits_an_action_vector(self):
        page = []
        row = dict(mix=[1/256]*256)
        ok, used = opponent.fits(page,row,0,4)
        self.assertTrue(ok)
        self.assertEqual(opponent.fits(page,row,used,4),(False,used))
        self.assertEqual(page,[row])

    def test_cli_binds_plan_and_reports_a_public_reason(self):
        import json
        from pathlib import Path
        import subprocess
        import sys

        db = river(self)
        q = request(db, scales=(0.,.25,.5,.75,1.))
        q["rule"]["model"]["name"] = "三个街道 🂡"
        def call(action, status=0, budget=512<<20):
            cmd = [sys.executable, "-I", "-B", "-X", "utf8", "-c",
                   "import sys;sys.path.insert(0,sys.argv.pop(1));"
                   "from node_lock.__main__ import main;raise SystemExit(main())",
                   str(Path(__file__).resolve().parents[1]),db._blocks.fp.name,db._blocks.digest,
                   "--source-nodes",str(db._tree.nodes),"--memory-bytes",str(budget)]
            body = json.dumps(dict(action=action,plan=q), ensure_ascii=False).encode()
            child = subprocess.run(cmd,input=body,capture_output=True,timeout=20)
            self.assertEqual(child.returncode,status,child.stdout+child.stderr)
            return json.loads(child.stdout)
        a = call("preview")["result"]
        b = call("solve")["result"]
        self.assertEqual(a["reportSha256"],b["reportSha256"])
        self.assertGreater(b["cost"]["estimatedReaderBytes"],0)
        self.assertEqual(len(b["variants"]),5)
        self.assertEqual(call("solve",1,1024)["code"],"RESOURCE_LIMIT")
        q["rule"]["policySha256"] = "f"*64
        self.assertEqual(call("preview",1),dict(error="MODEL_SOURCE",code="LOCK_INVALID"))
        q["rule"]["policySha256"] = db.meta["provenance"]["policySha256"]
        q["rule"]["model"]["rules"][0]["filter"] = "semi-bluff"
        self.assertEqual(call("solve",1),dict(error="MODEL_NO_MATCH",code="LOCK_INVALID"))
