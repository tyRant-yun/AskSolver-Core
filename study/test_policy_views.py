"""Lossless read, explicit lazy value correctness and resource gates."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import os
from concurrent.futures import ThreadPoolExecutor

from . import compact, parallel_full, policy_archive, policy_views, reports
from .capacity import Budget
from .store import open_study
from .test_compact import FRAME
from . import test_policy_archive
from .test_stream_eval import fixture
from .test_evaluate import spot


class FixedPolicyViews(TestCase):
    def setUp(self):
        self.folder=Path(self.enterContext(TemporaryDirectory()))

    def compare(self,new,old,paths):
        with policy_archive.open_policy(new[0],new[1]) as db, open_study(old[0],old[1]) as expected:
            cache=policy_views.PolicyMetrics(db)
            for path in paths:
                with mock.patch("study.policy_views._local",side_effect=AssertionError("lazy replay forbidden")), \
                     mock.patch("study.policy_views._flop",side_effect=AssertionError("lazy replay forbidden")):
                    q=policy_views.strategy_query(db,"range",path,0)
                self.assertEqual(q["node"]["valueStatus"],"deferred")
                self.assertEqual(q["node"]["ev"],[None,None])
                self.assertTrue(all(x["actionEv"] is None for x in q["rows"]))
                for s in (0,1):
                    wanted=reports.range_report(expected,path,s)
                    actual=policy_views.metric_query(db,cache,path,s)
                    self.assertEqual(actual["node"]["valueStatus"],"ready")
                    self.assertEqual(actual["evaluation"]["cacheHit"],bool(s))
                    for x,y in zip(actual["rows"],wanted["rows"],strict=True):
                        for k in ("combo","reach","opponentMass","jointMass","strategy"):
                            self.assertEqual(x[k],y[k],(path,s,k))
                        for k in ("ev","eq","actionEv"):
                            if isinstance(y[k],list):
                                for a,b in zip(x[k],y[k],strict=True):
                                    self.assertAlmostEqual(a,b,delta=2e-6,msg=(path,s,k))
                            elif x[k] is None or y[k] is None:
                                self.assertIs(x[k],y[k],(path,s,k))
                            else:
                                self.assertAlmostEqual(x[k],y[k],delta=2e-6,msg=(path,s,k))

    def test_cpu_exact_three_streets_from_same_spool(self):
        _,_,src=test_policy_archive.PolicyPrototype.cpu_spool(self)
        lazy=self.folder/"lazy.rls";full=self.folder/"full.rls"
        a=policy_archive.save_policy(FRAME,src,lazy,{})
        b=compact.save_full(FRAME,src,full,{},budget=Budget(),workers=1,
                            cancel=None,progress=lambda *_:None,publishing=lambda:None)
        self.compare((lazy,a["manifestSha256"]),(full,b["manifestSha256"]),
                     [[],[0],[0,1],[0,0,"2c"],[0,0,"2c",1],
                      [0,0,"2c",0,0,"3c"],[0,0,"2c",0,0,"3c",0,1]])

    def test_gpu_exact_saved_policy_and_rejected_work(self):
        spec=spot("jam")
        spec["ranges"]=[{"AcAd":1,"QcQd":.3,"AcKh":.01},{"AcAd":1,"KcKd":.25,"8h8s":2**-90}]
        src=self.folder/"gpu.rlp";f=fixture(src,spec)
        lazy=self.folder/"lazy.rls";full=self.folder/"full.rls"
        a=policy_archive.save_rlp_policy(src,f,lazy)
        b=parallel_full.save(src,f,full,workers=1)
        expected=(full,b["manifestSha256"]);actual=(lazy,a["manifestSha256"])
        self.compare(actual,expected,[[],[0],[0,0,"2d"],[0,0,"2d",0,0,"2h"],
                                      [0,0,"2d",0,0,"2h",1]])
        with policy_archive.open_policy(*actual) as db:
            cache=policy_views.PolicyMetrics(db,limit=1)
            with self.assertRaisesRegex(ValueError,"resource budget"):
                cache.read([])
            self.assertFalse(cache.cache)
            cache=policy_views.PolicyMetrics(db)
            with self.assertRaises(InterruptedError):
                cache.read([],lambda:True)
            self.assertFalse(cache.cache)
            with ThreadPoolExecutor(2) as pool:
                hits=list(pool.map(lambda _:cache.read([])[1],range(2)))
            self.assertEqual(sorted(hits),[False,True])
            self.assertGreater(cache.used,0)
            # Alter only the duplicate test artifact timestamp.
            st=lazy.stat();os.utime(lazy,ns=(st.st_atime_ns,st.st_mtime_ns+1_000_000_000))
            with self.assertRaisesRegex(ValueError,"archive changed"):
                cache.read([])

    def test_partitioned_flop_and_turn_equal_bulk_without_training(self):
        import numpy as np
        _,_,src=test_policy_archive.PolicyPrototype.cpu_spool(self)
        lazy=self.folder/"partition.rls"
        a=policy_archive.save_policy(FRAME,src,lazy,{})
        with policy_archive.open_policy(lazy,a["manifestSha256"]) as db:
            for path in ([],[0,1],[0,0],[0,0,"2c"],[0,0,"2c",1]):
                position=db._position(tuple(path))
                bound=policy_views.MAX_WORK_BYTES
                if position.group:
                    expected=policy_views._local(db,position,None,bound)
                    split=policy_views._turn_stream(db,position,path,None,bound)
                else:
                    expected=policy_views._flop(db,position,None,bound)
                    split=policy_views._flop_stream(db,position,path,None,bound)
                np.testing.assert_allclose(split[0],expected[0],rtol=0,atol=2e-6)
                np.testing.assert_allclose(split[1],expected[1],rtol=0,atol=2e-6)
                if position.group:
                    np.testing.assert_allclose(split[3],expected[3],rtol=0,atol=1e-8)
            # Force the bulk gate while leaving a legal smaller continuation.
            with mock.patch("study.policy_views._flop",side_effect=policy_views.ResourceBudgetExceeded("synthetic bank budget")):
                r=policy_views.PolicyMetrics(db).read([0,1])[0]
                self.assertTrue(np.isfinite(r.values).all())
            with mock.patch("study.policy_views._host_room",return_value=1):
                with self.assertRaisesRegex(ValueError,"resource budget"):
                    policy_views.PolicyMetrics(db).read([])