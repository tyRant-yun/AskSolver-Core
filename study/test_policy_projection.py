"""Fixed synthetic policies, native EQ/projected value correctness and cache gates."""
from pathlib import Path
from io import BytesIO
import json
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, mock

import numpy as np

from . import compact, policy_archive, policy_views, policy_equity, policy_view, reports
from .capacity import Budget
from .store import open_study
from .test_compact import FRAME
from .test_policy_archive import PolicyPrototype


class PolicyProjection(TestCase):
    def setUp(self):
        self.folder=Path(self.enterContext(TemporaryDirectory()))
        _,_,self.src=PolicyPrototype.cpu_spool(self)
        self.lazy=self.folder/"strategy.rls"
        self.receipt=policy_archive.save_policy(FRAME,self.src,self.lazy,{})
        self.db=self.enterContext(policy_archive.open_policy(self.lazy,self.receipt["manifestSha256"]))

    def test_independent_equity_and_selected_output_match_full_saved_policy(self):
        full=self.folder/"full.rls"
        full_receipt=compact.save_full(FRAME,self.src,full,{},budget=Budget(),workers=1,
                    cancel=None,progress=lambda *_:None,publishing=lambda:None)
        oracle=self.enterContext(open_study(full,full_receipt["manifestSha256"]))
        metrics=policy_views.PolicyMetrics(self.db)
        equity=policy_equity.PolicyEquity(self.db)
        numeric_zero=False; absent=False
        for path in ([],[0],[0,1],[0,0,"2c"],[0,0,"2c",1],[0,0,"2c",0,0,"3c"],[0,0,"Ad"]):
            for seat in (0,1):
                with mock.patch("study.policy_views._local",side_effect=AssertionError("EQ must not replay subtree")), \
                     mock.patch("study.policy_views._flop",side_effect=AssertionError("EQ must not replay subtree")):
                    er=policy_equity.equity_query(self.db,equity,path,seat)
                expected=reports.range_report(oracle,path,seat)
                got=policy_views.metric_query(self.db,metrics,path,seat)
                self.assertEqual(er["node"]["valueStatus"],"equity-ready")
                self.assertEqual(er["node"]["ev"],[None,None])
                self.assertEqual(er["evaluation"]["cacheHit"],bool(seat))
                for x,y,z in zip(er["rows"],got["rows"],expected["rows"],strict=True):
                    for name in ("combo","strategy","reach","opponentMass","jointMass"):
                        self.assertEqual(x[name],z[name],(path,seat,name))
                    self.assertIsNone(x["ev"]);self.assertIsNone(x["actionEv"])
                    if z["eq"] is None:
                        self.assertIsNone(x["eq"],(path,seat,x["combo"]))
                        absent=True
                    else:
                        self.assertAlmostEqual(x["eq"],z["eq"],delta=2e-6)
                        self.assertAlmostEqual(x["eq"],y["eq"],delta=2e-6)
                        numeric_zero|=x["eq"]==0
                    for k in ("ev","actionEv"):
                        if isinstance(z[k],list):
                            np.testing.assert_allclose(y[k],z[k],rtol=0,atol=2e-6)
                        elif z[k] is None:
                            self.assertIsNone(y[k])
                        else:
                            self.assertAlmostEqual(y[k],z[k],delta=2e-6)
        self.assertTrue(absent)
        self.assertTrue(numeric_zero)
        self.assertLessEqual(equity.used,policy_views.MAX_EQUITY_CACHE_BYTES)

    def test_future_policy_does_not_change_current_equity_but_changes_ev(self):
        original=policy_views.PolicyMetrics(self.db).read([])[0]
        eq1=policy_equity.PolicyEquity(self.db).read([])[0][0]
        p=self.src/"policy.f32"
        data=np.fromfile(p,"<f4")
        np.ones_like(data).tofile(p)
        changed=self.folder/"changed-future.rls"
        proof=policy_archive.save_policy(FRAME,self.src,changed,{})
        with policy_archive.open_policy(changed,proof["manifestSha256"]) as db:
            self.assertNotEqual(db._blocks.digest,self.db._blocks.digest)
            eq2=policy_equity.PolicyEquity(db).read([])[0][0]
            other=policy_views.PolicyMetrics(db).read([])[0]
            np.testing.assert_array_equal(eq1,eq2)
            self.assertGreater(float(np.max(np.abs(original.values[0]-other.values[0]))),1e-5)
        # Same (changed) future policy and physical hand domain, different incoming range.
        altered=FRAME.replace(b"AcQc:0.9",b"AcQc:0.2")
        self.assertNotEqual(altered,FRAME)
        reach_path=self.folder/"changed-reach.rls"
        a=policy_archive.save_policy(altered,self.src,reach_path,{})
        with policy_archive.open_policy(reach_path,a["manifestSha256"]) as db:
            eq3=policy_equity.PolicyEquity(db).read([])[0][0]
            self.assertGreater(float(np.max(np.abs(eq2-eq3))),1e-5)

    def test_equity_gate_cancel_and_bank_resume_reuse(self):
        cancelled=Event()
        cache=policy_views.PolicyMetrics(self.db)
        progress=[]
        def stop(done,total):
            progress.append((done,total))
            if done==2:cancelled.set()
        with self.assertRaises(InterruptedError):
            cache.read([],cancelled.is_set,progress=stop)
        self.assertEqual(cache.frontiers.completed,2)
        self.assertFalse(cache.cache)
        self.assertLessEqual(cache.frontiers.sums.nbytes,policy_views.MAX_FRONTIER_CACHE_BYTES)
        cancelled.clear()
        resumed=cache.read([],progress=lambda done,total:progress.append((done,total)))[0]
        self.assertEqual(cache.frontiers.completed,self.db._tree.groups)
        self.assertEqual(cache.frontiers.bank_runs,self.db._tree.groups)
        independent=policy_views.PolicyMetrics(self.db).read([])[0]
        np.testing.assert_array_equal(resumed.values,independent.values)
        np.testing.assert_array_equal(resumed.action,independent.action)
        with mock.patch("study.policy_views._dense",wraps=policy_views._dense) as dense:
            late=cache.read([0,1])[0]
            self.assertEqual([x.args[1] for x in dense.call_args_list],[0])
        self.assertEqual(cache.frontiers.bank_runs,self.db._tree.groups)
        other=policy_views.PolicyMetrics(self.db).read([0,1])[0]
        np.testing.assert_array_equal(late.values,other.values)
        np.testing.assert_array_equal(late.action,other.action)
        with self.assertRaisesRegex(ValueError,"resource budget"):
            policy_equity.PolicyEquity(self.db,limit=1).read([])
        e=policy_equity.PolicyEquity(self.db)
        with self.assertRaises(InterruptedError):
            e.read([],lambda:True)
        self.assertFalse(e.cache)
        self.assertEqual(e.native_calls,0)

    def test_cancelled_intra_bank_never_commits_scratch(self):
        cache=policy_views.PolicyMetrics(self.db)
        original=policy_views.Replay.run
        def run(receiver,layout,group,*args,**kw):
            if group==2:
                receiver.sums.fill(12345.)
                raise InterruptedError("test aborted private scratch")
            return original(receiver,layout,group,*args,**kw)
        with mock.patch("study.policy_views.Replay.run",new=run):
            with self.assertRaises(InterruptedError):
                cache.read([])
        self.assertEqual(cache.frontiers.completed,1)
        self.assertEqual(cache.frontiers.bank_runs,1)
        expected=policy_views.PolicyMetrics(self.db).read([])[0]
        actual=cache.read([])[0]
        np.testing.assert_array_equal(actual.values,expected.values)
        np.testing.assert_array_equal(actual.action,expected.action)
    def test_equity_jsonl_mode_is_distinct_and_no_cache_is_not_recomputed(self):
        request=lambda op:json.dumps(dict(op=op,path=[0,0,"2c"],seat=0)).encode()+bytes([10])
        with mock.patch("study.policy_views._local",side_effect=AssertionError("EQ lane must not replay")):
            src=BytesIO(request("equity-range")+request("metric-range"))
            sink=BytesIO()
            policy_view.serve(self.db,"equity",src,sink)
        ready,valid,invalid=map(json.loads,sink.getvalue().splitlines())
        self.assertEqual(ready,dict(ready=True,profile="fixed-policy-lazy/1",mode="equity"))
        self.assertEqual(valid["node"]["valueStatus"],"equity-ready")
        self.assertEqual(valid["node"]["ev"],[None,None])
        self.assertEqual(valid["evaluation"]["method"],policy_equity.EQUITY_METHOD)
        self.assertIn("error",invalid)
        for mode in ("strategy","metrics"):
            sink=BytesIO()
            policy_view.serve(self.db,mode,BytesIO(request("equity-range")),sink)
            _,invalid=map(json.loads,sink.getvalue().splitlines())
            self.assertIn("error",invalid)
        e=policy_equity.PolicyEquity(self.db,cache_bytes=0)
        got=policy_equity.equity_query(self.db,e,[0,0,"2c"],0)
        self.assertEqual(e.native_calls,1)
        self.assertFalse(e.cache)
        self.assertEqual(got["node"]["valueStatus"],"equity-ready")
