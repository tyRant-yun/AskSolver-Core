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
        self.path=self.folder/"fixed.rls"
        receipt=policy_archive.save_policy(FRAME,src,self.path,{})
        self.db=self.enterContext(policy_archive.open_policy(self.path,receipt["manifestSha256"]))

    def scheduler(self,**kw):
        sched=policy_hybrid.PolicyHybrid(self.db,**kw)
        self.addCleanup(sched.close)
        return sched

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

    def test_only_unset_hybrid_budget_can_borrow_current_headroom(self):
        mib=policy_views.MIB
        s=self.scheduler()
        bounded=self.scheduler(work_bytes=256*mib)
        with self.assertRaises(ValueError):
            self.scheduler(work_bytes=257*mib)
        with self.assertRaises(ValueError):
            policy_views.PolicyMetrics(self.db,limit=257*mib)
        # More than 228 MiB of scratch, plus 28 MiB reserved caches.
        with mock.patch("study.policy_views._host_room",return_value=1024*mib) as room:
            s.metrics.budget.admit(300*mib)
            with self.assertRaises(policy_views.ResourceBudgetExceeded) as err:
                bounded.metrics.budget.admit(300*mib)
            self.assertEqual(err.exception.code,"VALUE_LIMIT_WORKSPACE")
            room.return_value=600*mib
            with self.assertRaises(policy_views.ResourceBudgetExceeded) as err:
                s.metrics.budget.admit(300*mib)
            self.assertEqual(err.exception.code,"VALUE_LIMIT_HOST")
            room.return_value=4096*mib
            with self.assertRaises(policy_views.ResourceBudgetExceeded) as err:
                s.metrics.budget.admit(485*mib)
            self.assertEqual(err.exception.code,"VALUE_LIMIT_WORKSPACE")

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
        with mock.patch("study.policy_views.MAX_VISIT_CELLS",1000):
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
