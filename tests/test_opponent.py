"""Public CPU studies with explicit fractions and independently enumerable replies."""
from unittest import TestCase

import numpy as np

from node_lock import opponent
from tests.test_node_lock import river, make_study


def rule(**changes):
    return dict(dict(id="reduce", preset="underbluff", street="river", path=[], action="bet",
                     filter="bluff", method="frequency", change=-1., redistribute="passive"), **changes)


def request(db, *rules, scales=(.2, .5), root=(), path=(), observe=(1,)):
    seat = db.policy_summary(path)["actor"]
    return dict(studyId=db._blocks.digest, root=list(root), path=list(path), mode="response", rounds=1,
                rule=dict(kind="opponent", version="asksolver.experiment-plan/1",
                          policySha256=db.meta["provenance"]["policySha256"], targetPctPot=.1,
                          model=dict(version="asksolver.opponent-model/1", name="River hypothesis", seat=seat,
                                     conflict="reject", rules=list(rules) or [rule()], overrides=[]),
                          scenarios=[dict(scale=x, weight=1) for x in scales], observe=list(observe),
                          inspect=dict(index=0, offset=0)))


class SemanticRules(TestCase):
    def setUp(self):
        self.db=river(self)

    def preview(self, plan):
        return opponent.preview(self.db, plan, memory_bytes=512 << 20, cancel=None)

    def test_physical_role_and_per_combo_frequency(self):
        report=self.preview(request(self.db))
        self.assertEqual(report["referenceStudyId"],self.db._blocks.digest)
        self.assertEqual(report["inspection"]["actions"],["check","bet-to:100"])
        bluff, nuts=report["inspection"]["rows"]
        self.assertEqual((bluff["combo"],nuts["combo"]),("QcQd","AcAd"))
        self.assertIn("bluff",bluff["roles"])
        self.assertIn("nuts",nuts["roles"])
        self.assertEqual(bluff["equity"],0.)
        self.assertEqual(nuts["equity"],1.)
        self.assertAlmostEqual(bluff["share"],10/11)
        self.assertAlmostEqual(bluff["after"][1],bluff["before"][1]*.8)
        self.assertEqual(nuts["after"],nuts["before"])
        self.assertIn("reduce",bluff["rules"])
        self.assertGreater(report["cost"]["work"],0)
        self.assertEqual(report["selection"]["nodes"],1)

    def test_normalized_share_and_preserved_total(self):
        p=request(self.db,rule(method="share",change=.25),scales=(1.,))
        rows=self.preview(p)["inspection"]["rows"]
        amount=[r["after"][1]*r["share"] for r in rows]
        self.assertAlmostEqual(amount[0]/sum(amount),.25)
        p=request(self.db,rule(method="swap",change=-.01),scales=(1.,))
        rows=self.preview(p)["inspection"]["rows"]
        mass=lambda side:sum(r[side][1]*r["share"] for r in rows)
        self.assertAlmostEqual(mass("before"),mass("after"))
        self.assertGreater(rows[1]["after"][1],rows[1]["before"][1])
        with self.assertRaisesRegex(ValueError,"MODEL_CAPACITY"):
            self.preview(request(self.db,rule(method="swap",change=-1.),scales=(1.,)))

    def test_conflicts_override_and_input_identity(self):
        p=request(self.db,rule(),rule(id="other"))
        with self.assertRaisesRegex(ValueError,"MODEL_CONFLICT"):
            self.preview(p)
        model=p["rule"]["model"]
        model["conflict"]="compose"
        result=self.preview(p)
        bluff=result["inspection"]["rows"][0]
        self.assertAlmostEqual(bluff["after"][1],bluff["before"][1]*.8**2)
        model["overrides"]=[dict(path=[],actions=["check","bet-to:100"],rows={"QcQd":[.5,.5]})]
        self.assertEqual(self.preview(p)["inspection"]["rows"][0]["after"],[.5,.5])
        model["overrides"][0]["rows"]["QcQd"]=[.5,.7]
        with self.assertRaises(ValueError):
            self.preview(p)
        model["overrides"]=[]
        p["rule"]["policySha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"MODEL_SOURCE"):
            self.preview(p)

    def test_heterogeneous_mass_and_allocation(self):
        # Put the same proportional reduction on the total, redistribute
        # preferentially by the public strength order, never by a hidden deal.
        p=request(self.db,rule(method="mass",filter="all",change=-.3),scales=(1.,))
        rows=self.preview(p)["inspection"]["rows"]
        mass=lambda f:sum(r["share"]*r[f][1] for r in rows)
        self.assertAlmostEqual(mass("after"),mass("before")*.7)
        self.assertFalse(np.allclose([r["before"][1]*.7 for r in rows],[r["after"][1] for r in rows]))
        for r in rows:
            self.assertAlmostEqual(sum(r["after"]),1.)
            self.assertTrue(min(r["after"])>=0.)

    def test_bad_scenario_and_empty_filter_do_not_produce_guesses(self):
        for scales in ((.5,.5),(-.1,), (float("nan"),)):
            with self.assertRaises(ValueError):
                self.preview(request(self.db,scales=scales))
        with self.assertRaisesRegex(ValueError,"MODEL_NO_MATCH"):
            self.preview(request(self.db,rule(filter="semi-bluff")))
        with self.assertRaises(InterruptedError):
            opponent.preview(self.db,request(self.db),memory_bytes=512<<20,cancel=lambda:True)


class Streets(TestCase):
    def compare(self, db, plan):
        from study import policy_views
        view = opponent.preview(db,plan,memory_bytes=1024<<20,cancel=None)
        seat = plan["rule"]["model"]["seat"]
        value = policy_views.metric_query(db,policy_views.PolicyMetrics(db),plan["path"],seat)
        for a,b in zip(view["inspection"]["rows"], value["rows"], strict=True):
            self.assertEqual(a["combo"],b["combo"])
            if not b["jointMass"]:
                self.assertEqual(a["share"],0.)
                self.assertIsNone(a["equity"])
                self.assertIsNone(a["actionEvBb"])
                continue
            self.assertAlmostEqual(a["equity"],b["eq"],places=6)
            self.assertAlmostEqual(a["evBb"],b["ev"],places=5)
            np.testing.assert_allclose(a["actionEvBb"],b["actionEv"],rtol=1e-6,atol=1e-6)
            np.testing.assert_allclose(a["before"],b["strategy"],rtol=1e-12,atol=1e-12)
        return view

    def test_turn_and_physical_river_opponent_price_and_collision(self):
        db=make_study(self,"2c,7d,Jh,9s",["-","0/5000,7500/-/-/-","0/5000/-/-/-"],200)
        r=rule(street="turn",path=[1],action="fold",filter="all",change=.2)
        child=rule(id="river",path=[0,0,"Ac",1],action="call",filter="all",change=.2,redistribute="fold")
        q=request(db,r,child,path=[1],observe=[])
        a=self.compare(db,q)
        self.assertEqual(a["selection"]["nodes"],2)
        self.assertEqual(a["inspection"]["callCbb"],100)
        self.assertAlmostEqual(a["inspection"]["sizes"][0],.5)
        q["path"]=child["path"]
        b=self.compare(db,q)
        self.assertTrue(next(r["blocked"] for r in b["inspection"]["rows"] if r["combo"]=="KhAc"))
        q["rule"]["model"]["overrides"]=[dict(path=q["path"],actions=["fold","call"],rows={"KhAc":[.3,.7]})]
        with self.assertRaisesRegex(ValueError,"MODEL_UNREACHABLE"):
            opponent.preview(db,q,memory_bytes=512<<20)

    def test_all_three_streets_share_one_window_and_physical_blockers(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from study import policy_archive
        from tests.test_node_lock import synthetic_flop
        file,digest=synthetic_flop(Path(self.enterContext(TemporaryDirectory())))
        db=self.enterContext(policy_archive.open_policy(file,digest))
        flop=rule(street="flop",filter="all",change=-.2)
        turn=rule(id="turn",street="turn",filter="all",path=[0,0,"2c"],change=-.3)
        river=rule(id="river",filter="all",path=[0,0,"2c",0,0,"3d"],change=-.4)
        q=request(db,flop,turn,river)
        result=self.compare(db,q)
        self.assertEqual(result["selection"]["nodes"],3)
        self.assertEqual([x["board"] for x in result["selection"]["sites"]][0],["Th","Jh","Qh"])
        self.assertIn("weak-draw",result["inspection"]["rows"][0]["roles"])
        self.assertTrue(any(row["improvement"]>0 for row in result["inspection"]["rows"]))

    def test_ancestor_blocks_later_hands_and_expansion_has_a_real_budget(self):
        from study import policy_views
        db=make_study(self,"2c,7d,Jh",["0/5000/5000/-/-"]*3)
        self.assertEqual(db._tree.nodes,31124)
        r=rule(street="flop",filter="all",change=-.2)
        out=opponent.preview(db,request(db,r),memory_bytes=512<<20)
        self.assertEqual(out["cost"]["nodes"],31124)
        low=out["cost"]["estimatedBytes"]-1
        with self.assertRaises(policy_views.ResourceBudgetExceeded):
            opponent.preview(db,request(db,r),memory_bytes=low)
        # Zero out the original check. The source continuation remains
        # positive but no fixed opponent can reach this later hand.
        early=rule(street="flop",filter="all",method="points",change=1.)
        late=rule(id="turn",street="turn",filter="all",path=[0,0,"2s"])
        with self.assertRaisesRegex(ValueError,"MODEL_ANCESTOR"):
            opponent.preview(db,request(db,early,late,scales=(1.,)),memory_bytes=512<<20)

    def test_unseen_sizes_and_bounded_structural_diagnosis(self):
        from study import policy_views
        db=make_study(self,"2c,7d,Jh,9s",["-","0/5000,7500/-/-/-","0/5000/-/-/-"],200)
        r=rule(street="turn",filter="all",change=-.2,minPot=.7)
        out=self.compare(db,request(db,r))
        self.assertEqual(out["inspection"]["actionIndex"],2)
        for row in out["inspection"]["rows"]:
            self.assertAlmostEqual(row["before"][1],row["after"][1])
        with self.assertRaises(policy_views.ResourceBudgetExceeded) as err:
            opponent.preview(db,request(db,r),memory_bytes=1)
        self.assertEqual(err.exception.detail["stage"],"window")

    def test_missed_draw_rule_does_not_remove_a_value_bet(self):
        db=make_study(self,"2d,7d,Jd,9s,Ah",["-","-","0/5000/-/-/-"])
        q=request(db,rule(filter="missed-flush-bluff"),scales=(1.,))
        a,b=opponent.preview(db,q,memory_bytes=512<<20)["inspection"]["rows"]
        self.assertEqual([a["combo"],b["combo"]],["QcQd","AcAd"])
        for r in (a,b):
            self.assertIn("missed-flush",r["roles"])
        self.assertIn("missed-flush-bluff",a["roles"])
        self.assertEqual(a["after"][1],0.)
        self.assertIn("strong-value",b["roles"])
        self.assertNotIn("missed-flush-bluff",b["roles"])
        self.assertEqual(b["after"],b["before"])

    def test_direct_batch_and_fully_classified_path_agree_across_physical_pages(self):
        from unittest.mock import patch
        db = make_study(self,"2c,7d,Jh,9s",["-","0/5000/-/-/-","0/5000,7500/-/-/-"],200)
        r = rule(filter="all", change=.73, method="points")
        r.pop("path")
        p = request(db,r,scales=(0., .2, .5, 1.),path=(0,0,"3d"))
        p["rule"]["inspect"]={"index":3,"offset":0,"siteOffset":24}
        a = opponent.preview(db,p,memory_bytes=512<<20)
        self.assertGreater(a["selection"]["nodes"],24)
        self.assertGreater(a["selection"]["scenarios"][-1]["clipped"],0)
        with patch.object(opponent,"_direct",return_value=False):
            ref = opponent.preview(db,p,memory_bytes=512<<20)
        self.assertEqual(a["reportSha256"],ref["reportSha256"])
        self.assertEqual(a["constraintSha256"],ref["constraintSha256"])
        p["rule"]["inspect"]["siteOffset"]=0
        b = opponent.preview(db,p,memory_bytes=512<<20)
        self.assertEqual(a["constraintSha256"],b["constraintSha256"])
