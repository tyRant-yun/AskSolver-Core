"""Public frozen-policy hybrid scheduler: real native reads, no training."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, mock
import json
import os

import numpy as np

from . import policy_archive, policy_views, policy_equity, policy_hybrid
from .test_compact import FRAME
from .test_policy_archive import PolicyPrototype


class HybridTests(TestCase):
    def setUp(self):
        self.folder=Path(self.enterContext(TemporaryDirectory()))
        _,_,src=PolicyPrototype.cpu_spool(self)
        self.src=src
        self.path=self.folder/"fixed.rls"
        receipt=policy_archive.save_policy(FRAME,src,self.path,{})
        self.db=self.enterContext(policy_archive.open_policy(self.path,receipt["manifestSha256"]))

    def scheduler(self,**kw):
        sched=policy_hybrid.PolicyHybrid(self.db,**kw)
        self.addCleanup(sched.close)
        return sched

    def test_fixed_policy_attribution_matches_independent_full_on_both_streets(self):
        from . import analysis, compact, reports
        from .capacity import Budget
        from .store import open_study
        full=self.folder/"full.rls"
        receipt=compact.save_full(FRAME,self.src,full,{},budget=Budget(),workers=1,
                    cancel=None,progress=lambda *_:None,publishing=lambda:None)
        oracle=self.enterContext(open_study(full,receipt["manifestSha256"]))
        scheduler=self.scheduler()
        for path in ([0,0,"2c"],[0,0,"2c",0],[0,0,"2c",0,0,"3c"],
                     [0,0,"2c",0,0,"3c",0],[0,0,"Ad",0,0,"3c",0,1]):
            seat=oracle.summary(path)["actor"]
            token=scheduler.request(path,seat,"attribution","UI")
            other=scheduler.request(path,seat,"attribution","agent")
            self.assertEqual(scheduler.wait(token)["status"],"ready",path)
            self.assertEqual(scheduler.state(token)["jobId"],scheduler.state(other)["jobId"])
            result=scheduler.result(other)
            self.assertEqual(result["evaluation"]["method"],"fixed-policy-attribution/1")
            self.assertEqual(result["evaluation"]["archiveSha256"],self.db._blocks.digest)
            self.assertEqual(result["evaluation"]["evaluatorSha256"],scheduler.state(token)["evaluatorSha256"])
            self.assertEqual(result["node"]["path"],path)
            self.assertEqual(result["seat"],seat)
            self.assertAlmostEqual(sum(r["reach"] for r in result["rows"]),1)
            expected={r["combo"]:r for r in reports.range_report(oracle,path,seat)["rows"] if r["jointMass"]}
            self.assertEqual(set(expected),{r["combo"] for r in result["rows"]})
            mass=sum(r["jointMass"] for r in expected.values())
            for row in result["rows"]:
                combo=row["combo"]
                want=analysis.contributions(oracle,path,seat,combo)
                self.assertAlmostEqual(row["reach"],expected[combo]["jointMass"]/mass)
                self.assertAlmostEqual(row["totalEv"],want["totalEv"],places=5)
                self.assertAlmostEqual(sum(row["probabilities"]),1)
                self.assertEqual(len(row["probabilities"]),6)
                self.assertAlmostEqual(sum(row["contributions"]),want["nodeEv"],places=5)
                for name in ("ev","probability"):
                    def parts(r):
                        return {(p["action"],p["outcome"]):p[name] for p in r["parts"] if p["probability"]}
                    a,b=parts(row),parts(want)
                    self.assertEqual(set(a),set(b))
                    for key in a:
                        self.assertAlmostEqual(a[key],b[key],places=5)
            scheduler.release(other)
            scheduler.release(token)

    def test_attribution_visits_the_native_subtree_once_or_partitions_by_river(self):
        from . import analysis
        path=[0,0,"2c"]
        with mock.patch("study.policy_views._local",wraps=policy_views._local) as replay:
            cache=policy_views.PolicyMetrics(self.db)
            expected=analysis.policy_attribution(self.db,cache,path,0)
            self.assertEqual(replay.call_count,1)
            self.assertTrue(cache.read(path)[1])
        # The full river decomposition cannot spend a second work budget.
        with mock.patch("study.policy_views.MAX_STREAM_VISIT_CELLS",1):
            with self.assertRaises(policy_views.ResourceBudgetExceeded) as err:
                analysis.policy_attribution(self.db,cache,path,0)
            self.assertEqual(err.exception.code,"VALUE_LIMIT_TOTAL_CELLS")
            self.assertEqual(err.exception.detail["stage"],"attribution")
        with mock.patch("study.policy_views.MAX_VISIT_CELLS",1000):
            streamed=analysis.policy_attribution(self.db,cache,path,0)
        self.assertEqual(expected["visitedNodes"],streamed["visitedNodes"])
        for a,b in zip(streamed["rows"],expected["rows"],strict=True):
            self.assertEqual(a["combo"],b["combo"])
            for key in ("probabilities","contributions"):
                np.testing.assert_allclose(a[key],b[key],rtol=1e-12,atol=1e-11)

    def test_attribution_limits_cancel_and_no_unavailable_seat_fallback(self):
        from . import analysis
        cache=policy_views.PolicyMetrics(self.db)
        path=[0,0,"2c"]
        for bad,seat in (([],0),([0,0],0),(path,1),(path+[0,0],0)):
            with self.assertRaises(ValueError):
                analysis.policy_attribution(self.db,cache,bad,seat)
        with self.assertRaises(policy_views.ResourceBudgetExceeded) as err:
            analysis.policy_attribution(self.db,cache,path,0,limit=2)
        self.assertEqual(err.exception.code,"VALUE_LIMIT_ATTRIBUTION_NODES")
        self.assertEqual(err.exception.detail["limit"],2)
        self.assertEqual(err.exception.detail["required"],3)
        with self.assertRaises(InterruptedError):
            analysis.policy_attribution(self.db,cache,path,0,cancel=lambda:True)
        scheduler=self.scheduler(result_bytes=50)
        token=scheduler.request(path,0,"attribution","UI")
        self.assertEqual(scheduler.wait(token)["error"],"VALUE_LIMIT_RESULT")
        self.assertIsNone(scheduler.result(token))

    def test_ui_ai_exact_node_share_values_both_seats_and_equity_is_independent(self):
        s=self.scheduler()
        s.pause_background()
        back=s.request([0,0,"2c"],0,"values","background",priority="background")
        self.assertEqual(s.state(back)["status"],"paused")
        ui=s.request([0,0,"2c"],0,"ev","UI")
        ai=s.request([0,0,"2c"],1,"action-ev","AI")
        for token in (back,ui,ai):
            self.assertEqual(s.wait(token)["status"],"ready")
        self.assertEqual(s.state(ui)["jobId"],s.state(ai)["jobId"])
        self.assertEqual(s.state(back)["attempts"],1)
        self.assertEqual(s.executions,1)
        got=s.result(ai)
        want=policy_views.metric_query(self.db,policy_views.PolicyMetrics(self.db),[0,0,"2c"],1)
        self.assertEqual(got["rows"],want["rows"])
        self.assertEqual(got["node"]["ev"],want["node"]["ev"])
        self.assertEqual(s.state(ai)["readiness"]["action-ev"],"not-applicable")
        # New equity-only node does not request EV; both seats share one EQ task.
        with mock.patch("study.policy_views._local",side_effect=AssertionError("EQ must not run EV")), \
             mock.patch("study.policy_views._flop",side_effect=AssertionError("EQ must not run EV")):
            e0=s.request([0,0,"2c",0,0,"3c"],0,"equity","UI")
            e1=s.request([0,0,"2c",0,0,"3c"],1,"equity","AI")
            self.assertEqual(s.wait(e0)["status"],"ready")
            self.assertEqual(s.wait(e1)["jobId"],s.state(e0)["jobId"])
        self.assertEqual(s.equity.native_calls,1)
        self.assertEqual(s.state(e0)["readiness"],{"equity":"ready","ev":"deferred","action-ev":"deferred"})
        self.assertEqual(s.result(e0)["node"]["ev"],[None,None])
        self.assertNotEqual(s.state(e0)["evaluatorSha256"],s.state(ui)["evaluatorSha256"])
        self.assertEqual(s.executions,2)

    def test_foreground_latest_preempts_private_bank_stale_waiter_and_resumes(self):
        s=self.scheduler()
        entered=Event();release=Event();resumed=Event();resume_release=Event()
        original=policy_views.Replay.run
        seen=0
        def run(receiver,layout,group,*args,**kw):
            nonlocal seen
            if group==2 and kw.get("projection")=="summary":
                seen+=1
                if seen==1:
                    entered.set()
                    if not release.wait(5):raise AssertionError("test release")
                    # Prove the cancelled bank could have dirty scratch.
                    self.assertTrue(kw["cancel"]())
                    receiver.sums.fill(987654.)
                    raise InterruptedError("preempted private bank")
                if seen==2:
                    resumed.set()
                    if not resume_release.wait(5):raise AssertionError("test resume")
            return original(receiver,layout,group,*args,**kw)
        with mock.patch("study.policy_views.Replay.run",new=run):
            try:
                back=s.start_background([[],[0,1]])
                self.assertTrue(entered.wait(5))
                first=s.request([0,0,"2c"],0,"ev","UI",replace=True)
                latest=s.request([0,0,"2c",0,0,"3c"],0,"ev","UI",replace=True)
                peer=s.request([0,0,"2c",0,0,"3c"],1,"action-ev","AI")
                release.set()
                self.assertEqual(s.wait(latest)["status"],"ready")
                self.assertEqual(s.wait(peer)["jobId"],s.state(latest)["jobId"])
                self.assertTrue(resumed.wait(5))
                self.assertEqual(s.state(first)["status"],"cancelled")
                self.assertIsNone(s.result(first))
                self.assertNotEqual(s.state(back[0])["status"],"ready")
                self.assertEqual(s.metrics.frontiers.completed,1)
                self.assertEqual(s.metrics.frontiers.bank_runs,1)
                self.assertEqual(s.state(back[0])["preemptions"],1)
                resume_release.set()
                for token in back:
                    self.assertEqual(s.wait(token)["status"],"ready")
                self.assertEqual(s.metrics.frontiers.bank_runs,self.db._tree.groups)
                self.assertEqual(s.background_status(back)["coverage"],"requested-targets-only")
                self.assertTrue(s.background_status(back)["complete"])
                expected=policy_views.metric_query(self.db,policy_views.PolicyMetrics(self.db),[],0)
                self.assertEqual(s.result(back[0])["rows"],expected["rows"])
                self.assertEqual(s.result(back[0])["node"]["ev"],expected["node"]["ev"])
            finally:
                release.set();resume_release.set()

    def test_cancel_only_one_waiter_and_pause_resume_background(self):
        s=self.scheduler()
        s.pause_background()
        a,b=s.start_background([[],[0,1]])
        alias=s.request([],1,"ev","another-background",priority="background")
        self.assertEqual(s.state(a)["jobId"],s.state(alias)["jobId"])
        s.cancel(a)
        self.assertIsNone(s.result(a))
        self.assertEqual(s.state(alias)["status"],"paused")
        self.assertEqual(s.executions,0)
        s.resume_background()
        self.assertEqual(s.wait(alias)["status"],"ready")
        self.assertEqual(s.wait(b)["status"],"ready")
        self.assertEqual(s.state(a)["status"],"cancelled")
        self.assertEqual(s.metrics.frontiers.bank_runs,self.db._tree.groups)
        s.release(a);s.release(b);s.release(alias)
        self.assertEqual(len(s.subscriptions),0)
        s.close()
        self.assertEqual(s.used,0)
        self.assertIsNone(s.metrics.frontiers.sums)

    def test_resource_failure_stale_source_and_true_metric_readiness(self):
        s=self.scheduler(work_bytes=29*policy_views.MIB)
        low=s.request([],0,"equity","AI")
        self.assertEqual(s.wait(low)["status"],"resource-limit")
        self.assertIsNone(s.result(low))
        s.close()
        # The full untouched strategy reader remains usable, with null values.
        status=policy_views.strategy_query(self.db,"range",[],0)
        self.assertEqual(status["node"]["valueStatus"],"deferred")
        s=self.scheduler()
        eq=s.request([],0,"equity","UI")
        self.assertEqual(s.wait(eq)["status"],"ready")
        st=self.path.stat()
        os.utime(self.path,ns=(st.st_atime_ns,st.st_mtime_ns+1_000_000_000))
        with self.assertRaisesRegex(ValueError,"changed"):
            s.result(eq)

    def test_disjoint_native_scratch_and_explicit_ceiling(self):
        # This public fixture's old aggregate was 34,873,224 bytes. The
        # trunk's 1,177 rank rows are never live during a turn replay.
        s=self.scheduler(work_bytes=61*policy_views.MIB)
        reference=policy_views.PolicyMetrics(self.db)
        for path in ([],[0]):
            tokens=[s.request(path,i,"values",str(i)) for i in (0,1)]
            for i,t in enumerate(tokens):
                state=s.wait(t)
                self.assertEqual(state["status"],"ready",state)
                self.assertEqual(state["bankProgress"],{"completed":49,"total":49})
                got=s.result(t)
                expected=policy_views.metric_query(self.db,reference,path,i)
                self.assertEqual(got["rows"],expected["rows"])
                self.assertEqual(got["node"],expected["node"])
                self.assertLessEqual(got["evaluation"]["estimatedBytes"],33*policy_views.MIB)
        self.assertEqual(s.metrics.frontiers.bank_runs,49)
        s.close()
        limited=self.scheduler(work_bytes=46_742_128)
        eq=limited.request([],0,"equity","foreground")
        self.assertEqual(limited.wait(eq)["status"],"ready")
        for priority in ("background","foreground"):
            t=limited.request([],0,"values",priority,priority=priority)
            st=limited.wait(t)
            self.assertEqual((st["status"],st["error"]),("resource-limit","VALUE_LIMIT_WORKSPACE"))
            self.assertEqual(st["bankProgress"],{"completed":0,"total":49})
            self.assertIsNone(limited.result(t))

    def test_foreground_flop_uses_only_relevant_branches_then_completes_once(self):
        db = self.db
        reference = policy_views.PolicyMetrics(db)
        reference.read([], cooperative=True)
        scheduler = self.scheduler()
        # OOP check / IP bet / raise / reraise has only one call continuation.
        # The next request needs two other lines. The root needs the fourth.
        paths = policy_views._partition_turns(db)
        self.assertEqual(len(paths), 4)
        visited = []
        replay = policy_views.Replay.run

        def record(instance, layout, group, *args, **kw):
            if group:
                visited.append((group, len(layout.starts), len(layout.nodes)))
            return replay(instance, layout, group, *args, **kw)

        with mock.patch.object(policy_views.Replay, "run", new=record):
            for path, expected in (([0,1,2,2], 1), ([0,1], 2), ([], 1)):
                visited.clear()
                for seat in (0,1):
                    token = scheduler.request(path, seat, "values", "selected")
                    state = scheduler.wait(token)
                    self.assertEqual(state["status"], "ready", state)
                    self.assertEqual(state["bankProgress"], dict(completed=49, total=49))
                    result = scheduler.result(token)
                    original = policy_views.metric_query(db, reference, path, seat)
                    self.assertEqual(result["node"], original["node"])
                    self.assertEqual(result["rows"], original["rows"])
                    scheduler.release(token)
                self.assertEqual(len(visited), 49)
                self.assertEqual({n for _, n, _ in visited}, {expected})
                self.assertEqual([g for g, _, _ in visited], list(range(1, 50)))
                self.assertEqual(scheduler.metrics.frontiers.completed, 0 if path else 49)
        np.testing.assert_array_equal(scheduler.metrics.frontiers.sums, reference.frontiers.sums)

    def test_foreground_without_deals_and_below_whole_tree_work_limit(self):
        db = self.db
        s = self.scheduler()
        expected = policy_views.PolicyMetrics(db)
        expected.read([], cooperative=True)
        # The fold needs zero deals, the call subtree exactly 49 x 49 x 8 cells.
        bound = 49 * 49 * 8
        with mock.patch.object(policy_views, "MAX_STREAM_VISIT_CELLS", bound):
            root = s.request([], 0, "values", "root")
            self.assertEqual(s.wait(root)["error"], "VALUE_LIMIT_TOTAL_CELLS")
            self.assertIsNone(s.result(root))
            for path in ([0,1,2,2,0], [0,1,2,2]):
                target = s.request(path, 1, "values", "selected")
                state = s.wait(target)
                self.assertEqual(state["status"], "ready", state)
                self.assertEqual(s.result(target)["rows"], policy_views.metric_query(db, expected, path, 1)["rows"])
                self.assertEqual(s.metrics.frontiers.completed, 0)
            again = s.request([], 0, "values", "retry")
            self.assertEqual(s.wait(again)["error"], "VALUE_LIMIT_TOTAL_CELLS")
            self.assertIsNone(s.result(again))
        limited = self.scheduler()
        with mock.patch.object(policy_views, "MAX_STREAM_VISIT_CELLS", bound-1):
            token = limited.request([0,1,2,2], 0, "values", "selected")
            state = limited.wait(token)
            self.assertEqual(state["error"], "VALUE_LIMIT_TOTAL_CELLS")
            self.assertEqual(state["limitDetail"]["required"], bound)
            self.assertIsNone(limited.result(token))

    def test_interrupted_child_never_contaminates_the_root_or_a_sibling(self):
        db = self.db
        baseline = policy_views.PolicyMetrics(db)
        root, _ = baseline.read([], cooperative=True)
        for ceiling, threshold in ((policy_views.MAX_VISIT_CELLS, 1 << 60), (15000, 1 << 60),
                                   (policy_views.MAX_VISIT_CELLS, 0), (15000, 0)):
            with self.subTest(ceiling=ceiling, threshold=threshold), \
                    mock.patch.object(policy_views, "MAX_VISIT_CELLS", ceiling), \
                    mock.patch.object(policy_views, "_MIN_PHYSICAL_CELLS", threshold):
                m = policy_views.PolicyMetrics(db)
                saved = m.frontiers
                seen = []

                def interrupted(path, n):
                    with self.assertRaises(InterruptedError):
                        m.read(path, lambda: bool(seen) and seen[-1] == n,
                               progress=lambda d, t: seen.append(d), cooperative=True, focused=True)
                    self.assertFalse(m.cache)
                    seen.clear()

                interrupted([], 2)
                self.assertEqual(saved.completed, 2)
                interrupted([0,1], 6)
                self.assertEqual(list(saved.through), [2,6,6,6])
                interrupted([0,1,2,2], 11)
                self.assertEqual(list(saved.through), [2,6,6,11])
                before = saved.sums
                with self.assertRaisesRegex(ValueError, "out-of-order"):
                    saved.commit(db, 7, np.zeros((2,8)), None, (1,1))
                with self.assertRaises(InterruptedError):
                    saved.commit(db, 7, np.zeros((1,8)), mock.Mock(side_effect=[False,True]), (1,))
                self.assertIs(before, saved.sums)
                self.assertEqual(list(saved.through), [2,6,6,11])
                target, _ = m.read([0,1,2], cooperative=True, focused=True)
                ref, _ = baseline.read([0,1,2], cooperative=True)
                np.testing.assert_array_equal(target.action, ref.action)
                self.assertEqual(list(saved.through), [2,6,49,49])
                merged, _ = m.read([], cooperative=True, progress=lambda d, n: seen.append(d))
                self.assertEqual(saved.completed, 49)
                self.assertEqual(saved.bank_runs, 49)
                self.assertIsNone(saved.through)
                self.assertEqual(seen, list(range(2,50)))
                np.testing.assert_allclose(saved.sums, baseline.frontiers.sums, rtol=1e-13, atol=1e-11)
                np.testing.assert_array_equal(merged.values, root.values)
                np.testing.assert_array_equal(merged.action, root.action)

    def test_group_boundary_preserves_all_displays_and_ordered_frontiers(self):
        t=self.db._tree
        cells=len(t.group)*sum(self.db._game.widths)+t.units[1]
        expected=policy_views.PolicyMetrics(self.db)
        expected.read([],cooperative=True)
        # At the exact limit no partition is needed. One cell below it
        # separates whole turn branches. At 1,000 even one branch needs
        # river streaming. Each mode must replay the same physical tree.
        for ceiling in (cells,cells-1,1000):
            with self.subTest(ceiling=ceiling),mock.patch("study.policy_views.MAX_VISIT_CELLS",ceiling):
                s=self.scheduler()
                for path in ([],[0]):
                    for seat in (0,1):
                        token=s.request(path,seat,"values",str(seat))
                        state=s.wait(token,timeout=30)
                        self.assertEqual(state["status"],"ready",state)
                        self.assertEqual(state["bankProgress"],{"completed":49,"total":49})
                        actual=s.result(token)
                        want=policy_views.metric_query(self.db,expected,path,seat)
                        self.assertEqual(actual["node"],want["node"])
                        self.assertEqual(actual["rows"],want["rows"])
                        self.assertEqual(actual["evaluation"]["route"],
                                         "bulk-bank" if ceiling==cells else "partitioned-bank")
                        s.release(token)
                self.assertEqual(s.metrics.frontiers.bank_runs,49)
                np.testing.assert_allclose(s.metrics.frontiers.sums,expected.frontiers.sums,rtol=1e-13,atol=1e-11)
                s.close()

    def test_partial_turn_never_committed_and_indivisible_limit_has_numbers(self):
        reference=policy_views.PolicyMetrics(self.db)
        reference.read([],cooperative=True)
        s=self.scheduler()
        # Leave the first bank intact, interrupt the second after at least
        # one complete branch. Resume must not add a partial frontier twice.
        calls=[]
        original=policy_views._eval_local
        def read(db,p,path,*args):
            calls.append(p.group)
            if p.group==2 and calls.count(2)==2:
                raise InterruptedError("interrupt mid-bank")
            return original(db,p,path,*args)
        with mock.patch("study.policy_views.MAX_VISIT_CELLS",15000):
            with mock.patch("study.policy_views._eval_local",new=read),self.assertRaises(InterruptedError):
                s.metrics.read([],cooperative=True)
            self.assertEqual(s.metrics.frontiers.completed,1)
            self.assertEqual(s.metrics.frontiers.bank_runs,1)
            s.metrics.read([0],cooperative=True)
            self.assertEqual(s.metrics.frontiers.bank_runs,49)
            np.testing.assert_allclose(s.metrics.frontiers.sums,reference.frontiers.sums,rtol=1e-13,atol=1e-11)
        with mock.patch("study.policy_views.MAX_VISIT_CELLS",138):
            token=s.request([],0,"values","fg")
            rejected=s.wait(token)
            self.assertEqual(rejected["error"],"VALUE_LIMIT_GROUP_CELLS")
            self.assertEqual(rejected["limitDetail"],dict(stage="flop-trunk",unit="cells",
                required=139,limit=138,nodes=12,widths=[3,5],actionSlots=43,visits=1))
            self.assertIsNone(s.result(token))
            s.release(token)
        token=s.request([],0,"values","fg")
        self.assertEqual(s.wait(token)["status"],"ready")
        self.assertNotIn("limitDetail",s.state(token))
        self.assertEqual(s.metrics.frontiers.bank_runs,49)

    def test_explicit_workspace_and_host_limits_are_independent(self):
        mib=policy_views.MIB
        s=self.scheduler()
        bounded=self.scheduler(work_bytes=256*mib)
        large=self.scheduler(work_bytes=1024*mib)
        for invalid in (True, -1, 0, 1 << 53):
            with self.assertRaises(ValueError):
                self.scheduler(work_bytes=invalid)
            with self.assertRaises(ValueError):
                policy_views.PolicyMetrics(self.db,limit=invalid)
        with mock.patch("study.policy_views._host_room",return_value=4096*mib) as room:
            s.metrics.budget.admit(800*mib)
            large.metrics.budget.admit(800*mib)
            for schedule in (large, bounded):
                limit=schedule.metrics.budget.limit
                schedule.metrics.budget.admit(limit)
                with self.assertRaises(policy_views.ResourceBudgetExceeded) as err:
                    schedule.metrics.budget.admit(limit+1)
                self.assertEqual(err.exception.code,"VALUE_LIMIT_WORKSPACE")
                self.assertEqual(err.exception.detail["limit"],limit)
            room.return_value=600*mib
            for schedule in (large, s):
                with self.assertRaises(policy_views.ResourceBudgetExceeded) as err:
                    schedule.metrics.budget.admit(300*mib)
                self.assertEqual(err.exception.code,"VALUE_LIMIT_HOST")
            room.return_value=4096*mib
            s.metrics.budget.admit(800*mib)

    def test_one_byte_below_full_bank_falls_back_to_exact_turn_partitions(self):
        s=self.scheduler()
        reference,_=s.metrics.read([],cooperative=True)
        self.assertEqual(reference.route,"bulk-bank")
        cap=reference.estimated_bytes+s.metrics.budget.reserved-1
        part=self.scheduler(work_bytes=cap)
        token=part.request([],0,"values","foreground")
        state=part.wait(token)
        self.assertEqual(state["status"],"ready",state)
        got=part.result(token)
        self.assertEqual(got["evaluation"]["route"],"partitioned-bank")
        self.assertLessEqual(got["evaluation"]["estimatedBytes"],cap-part.metrics.budget.reserved)
        self.assertEqual(got["rows"],policy_views.metric_query(self.db,s.metrics,[],0)["rows"])
        self.assertEqual(part.metrics.frontiers.bank_runs,49)

    def test_resource_reasons_stay_distinct_without_partial_results(self):
        def rejected(s,code,status="resource-limit",lane="values"):
            t=s.request([],0,lane,"fg")
            st=s.wait(t)
            self.assertEqual((st["status"],st["error"]),(status,code))
            self.assertIsNone(s.result(t))
            self.assertEqual(set(st["readiness"].values()),{"deferred"})
            s.release(t)
        s=self.scheduler()
        with mock.patch("study.policy_views._host_room",return_value=1):
            rejected(s,"VALUE_LIMIT_HOST")
            rejected(s,"VALUE_LIMIT_HOST",lane="equity")
        with mock.patch("study.policy_views.MAX_STREAM_VISIT_CELLS",1):
            rejected(s,"VALUE_LIMIT_TOTAL_CELLS")
        with mock.patch("study.policy_views.MAX_VISIT_CELLS",138):  # indivisible flop trunk uses 139
            rejected(s,"VALUE_LIMIT_GROUP_CELLS")
        with mock.patch.object(s.metrics.frontiers,"limit",1):
            rejected(s,"VALUE_LIMIT_FRONTIER")
        with mock.patch.object(s.metrics,"read",side_effect=MemoryError("local detail")):
            rejected(s,"VALUE_ALLOCATION_FAILED")
        with mock.patch.object(s.metrics,"read",side_effect=ValueError("invalid archive")):
            rejected(s,"VALUE_READ_FAILED","failed")
        with mock.patch("study.policy_views._host_room",side_effect=policy_views.HostSampleFailed()):
            rejected(s,"VALUE_HOST_SAMPLE_FAILED","failed")
        self.assertEqual(s.metrics.frontiers.completed,0)
        rejected(self.scheduler(result_bytes=1),"VALUE_LIMIT_RESULT",lane="equity")

    def test_host_pressure_between_banks_preserves_verified_prefix(self):
        s=self.scheduler()
        prefix=s.metrics.frontiers
        def available():
            return 1 if prefix.completed else 1024*policy_views.MIB
        with mock.patch("study.policy_views._host_room",side_effect=available):
            t=s.request([],0,"values","root",priority="background")
            st=s.wait(t)
            self.assertEqual((st["status"],st["error"]),("resource-limit","VALUE_LIMIT_HOST"))
            self.assertEqual(st["bankProgress"],{"completed":1,"total":49})
            self.assertIsNone(s.result(t))
            self.assertFalse(s.metrics.cache)
        again=s.request([],0,"values","foreground")
        self.assertEqual(s.wait(again)["status"],"ready")
        self.assertEqual(prefix.bank_runs,49)
        expected=policy_views.metric_query(self.db,policy_views.PolicyMetrics(self.db),[],0)
        self.assertEqual(s.result(again)["rows"],expected["rows"])
        self.assertIsNone(s.result(t))

    def test_native_allocation_failure_does_not_publish_a_partial_bank(self):
        s=self.scheduler()
        for module,entry,path,lane in (
            ("replay","replay_projected_bank",[],"values"),
            ("policy_views","replay_selected_position",[0,0,"2c"],"values"),
            ("policy_equity","reached_equity",[],"equity"),
        ):
            with self.subTest(entry=entry),mock.patch(f"study.{module}._library") as library:
                getattr(library.return_value,entry).return_value=3
                t=s.request(path,0,lane,"ui")
                st=s.wait(t)
                self.assertEqual((st["status"],st["error"]),("resource-limit","VALUE_ALLOCATION_FAILED"))
                self.assertIsNone(s.result(t))
                self.assertEqual(s.metrics.frontiers.completed,0)
                self.assertFalse(s.metrics.cache)
                self.assertFalse(s.equity.cache)

    def test_result_cache_is_bounded_and_eviction_never_fakes_ready(self):
        one=policy_hybrid.PolicyHybrid(self.db)
        try:
            a=one.request([0,0,"2c"],0,"equity","one")
            b=one.request([0,0,"2c",0,0,"3c"],0,"equity","two")
            self.assertEqual(one.wait(a)["status"],"ready")
            self.assertEqual(one.wait(b)["status"],"ready")
            sizes=[sum(map(len,pair)) for pair in one.results.values()]
            limit=max(sizes)+256
            self.assertGreater(sum(sizes),limit)
        finally:
            one.close()
        s=self.scheduler(result_bytes=limit)
        a=s.request([0,0,"2c"],0,"equity","one")
        self.assertEqual(s.wait(a)["status"],"ready")
        b=s.request([0,0,"2c",0,0,"3c"],0,"equity","two")
        self.assertEqual(s.wait(b)["status"],"ready")
        self.assertLessEqual(s.used,limit)
        self.assertEqual(s.state(a)["status"],"evicted")
        self.assertIsNone(s.result(a))
        a2=s.request([0,0,"2c"],0,"equity","one")
        self.assertEqual(s.wait(a2)["status"],"ready")
        self.assertEqual(s.equity.native_calls,2)  # binary cache still has A
        self.assertEqual(s.state(b)["status"],"evicted")

    def test_real_hybrid_jsonl_process_protocol(self):
        import subprocess,sys,time
        repo=Path(__file__).resolve().parents[1]
        script="import sys;sys.path.insert(0,sys.argv.pop(1));from study.policy_view import main;raise SystemExit(main())"
        p=subprocess.Popen([sys.executable,"-I","-B","-c",script,str(repo),str(self.path),
                            self.db._blocks.digest,"hybrid"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            ready=json.loads(p.stdout.readline())
            self.assertEqual(ready,dict(ready=True,profile="fixed-policy-lazy/1",mode="hybrid",protocol="fixed-policy-hybrid/1"))
            def req(op,**data):
                p.stdin.write(json.dumps(dict(op=op,**data)).encode()+b"\n");p.stdin.flush()
                return json.loads(p.stdout.readline())
            self.assertIn("error",req("metric-range",path=[],seat=0))
            self.assertIn("error",req("subscribe",path=[],seat=0,metric="ev",consumer="test",archive="not-allowed"))
            self.assertEqual(req("pause-background"),{"ok":True})
            background=req("background",paths=[[],[0,1]])["subscriptions"]
            self.assertEqual(req("state",subscription=background[0])["status"],"paused")
            req1=dict(path=[0,0,"2c",0,0,"3c"],seat=0,metric="equity",consumer="UI")
            a=req("subscribe",**req1)["subscription"]
            b=req("subscribe",**{**req1,"seat":1,"consumer":"AI"})["subscription"]
            def wait(token):
                until=time.monotonic()+5
                while time.monotonic()<until:
                    state=req("state",subscription=token)
                    if state["status"]=="ready":return state
                    if state["status"] not in ("queued","paused","running"):
                        self.fail(str(state))
                    time.sleep(.01)
                self.fail("public hybrid request did not complete")
            one,two=wait(a),wait(b)
            self.assertEqual(one["jobId"],two["jobId"])
            self.assertEqual(req("result",subscription=a)["result"]["node"]["ev"],[None,None])
            self.assertEqual(req("cancel",subscription=a),{"ok":True})
            self.assertIsNone(req("result",subscription=a)["result"])
            self.assertIsNotNone(req("result",subscription=b)["result"])
            self.assertEqual(req("resume-background"),{"ok":True})
            for token in background:wait(token)
            status=req("background-status",subscriptions=background)
            self.assertTrue(status["complete"])
            self.assertEqual(status["coverage"],"requested-targets-only")
            self.assertEqual(status["targets"][0]["bankProgress"]["completed"],self.db._tree.groups)
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill();p.wait()
            p.stdout.close();p.stderr.close()
        self.assertEqual(p.returncode,0)
