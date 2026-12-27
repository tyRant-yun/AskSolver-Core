"""Tiny deterministic public policy reference. No GPU training or user archives."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,mock
from hashlib import sha256
import json
from io import BytesIO
import numpy as np

from . import policy_archive,policy_lock,policy_window,policy_window_view,reports
from .test_current_policy import CurrentPolicy
from .test_gpu_frozen import fixture as gpu_fixture
from .gpu_policy_frozen import save_native_policy
from .capacity import directory,publish,Budget
from .solve import solve
from .evaluate import reports as independent_reports

class RiverPolicyLock(TestCase):
    def cpu(self,folder,n):
        c=CurrentPolicy();frame=c.frame(n);g,t,packed,raw,p,sealed=c.fixture(folder,frame)
        archive=folder/"policy.rls";r=policy_archive.save_policy(frame,packed,archive,p,frozen_source=sealed)
        return archive,r["manifestSha256"]

    def q(self,db,root,path,mode):
        node=db.policy_summary(path);seat=node["actor"]
        row=next(r for r in reports._rows(db,path,seat) if r["jointMass"]>0)
        target=dict.fromkeys(node["actions"],0.)
        target[node["actions"][0]]=.25;target[node["actions"][1]]=.75
        return dict(studyId=db._blocks.digest,root=root,path=path,mode=mode,rounds=2,action="preview",
                    rule=dict(kind="manual",rows={row["combo"]:target}))

    def check(self,archive,digest,root,path,folder,mode):
        before=sha256(archive.read_bytes()).hexdigest()
        with policy_archive.open_policy(archive,digest) as db:
            q=self.q(db,root,path,mode)
            preview=policy_lock.handle(db,q,memory_bytes=256<<20)
            self.assertEqual(preview["referencePolicy"],"exact");self.assertEqual(preview["actor"],db.policy_summary(path)["actor"])
            self.assertGreater(preview["affectedMass"],0)
            wrong={**q,"studyId":"0"*64}
            with self.assertRaisesRegex(ValueError,"exact physical strategy reference"):
                policy_lock.handle(db,wrong,memory_bytes=256<<20)
            malformed={**q,"rule":{"kind":"manual","rows":{"2c2d":q["rule"]["rows"][next(iter(q["rule"]["rows"]))]}}}
            with self.assertRaises(ValueError):
                policy_lock.handle(db,malformed,memory_bytes=256<<20)
            output=folder/"locked.rls"
            q["action"]="solve"
            solver_result={}
            def measured(game,reference,requests,**kwargs):
                rows,quality=solve(game,reference,requests,**kwargs)
                solver_result.update(reports={tuple(x["path"]):x for x in independent_reports(game,rows)},quality=quality)
                return rows,quality
            with mock.patch("study.policy_lock.solve",side_effect=measured):
                r=policy_lock.handle(db,q,memory_bytes=256<<20,output=output)
            self.assertEqual(r["quality"],solver_result["quality"])
            self.assertEqual(r["quality"]["mode"],mode)
            self.assertGreaterEqual(r["quality"]["unlocked"]["halfNashConvPctPot"],-1e-10)
            with output.open("rb") as fp:
                self.assertEqual(r["manifestSha256"],policy_window.directory(fp,r["manifestSha256"])[2])
        self.assertEqual(sha256(archive.read_bytes()).hexdigest(),before)
        with output.open("rb") as fp:
            obj,_,_=directory(fp,r["manifestSha256"])
            self.assertEqual(obj["layout"],policy_window.LAYOUT)
            self.assertEqual(set(obj),{"format","storageMode","layout","codec","meta","nodes","blocks"})
            self.assertTrue(all(rec.keys()=={"path","paidCbb","actor","actions","terminal","foldSeat"} for rec in obj["nodes"]))
            self.assertEqual(obj["meta"]["provenance"]["referenceStudyId"],digest)
            self.assertEqual(obj["meta"]["provenance"]["referencePath"],path)
        with policy_window.PolicyWindow(output,r["manifestSha256"]) as win:
            self.assertTrue(win.verify())
            relative=path[len(root):];actor=win.summary(relative)["actor"]
            row=next(x for x in reports._rows(win,relative,actor) if x["combo"] in q["rule"]["rows"])
            self.assertEqual(dict(zip(win.summary(relative)["actions"],row["strategy"])),next(iter(q["rule"]["rows"].values())))
            with mock.patch.object(win,"metric_report",side_effect=AssertionError("strategy requested values")), \
                 mock.patch("study.policy_window.showdown",side_effect=AssertionError("strategy computed payoff")), \
                 mock.patch("study.policy_lock.solve",side_effect=AssertionError("reader trained")):
                self.assertEqual(win.summary(relative)["ev"],[None,None])
                self.assertIsNone(row["ev"])
                self.assertEqual(reports.range_report(win,relative,actor)["node"]["valueStatus"],"deferred")
            # Actual on-demand fixed subtree values correspond to the exact
            # reopened normalized probabilities, not old S1 or fake zero.
            with mock.patch("study.policy_lock.solve",side_effect=AssertionError("reader trained")):
                actual=win.metric_report(relative)
                self.assertTrue(any(x is not None for x in actual["ev"]))
                self.assertEqual(actual["valueStatus"],"ready")
                for key,expected in solver_result["reports"].items():
                    reopened=win.metric_report(key)
                    for field in ("absoluteReach","frequencies","ev","eq"):
                        self.assertTrue(policy_lock._close(reopened[field],expected[field]),(key,field,reopened[field],expected[field]))
                    for rs,es in zip(reopened["rows"],expected["rows"],strict=True):
                        for a,b in zip(rs,es,strict=True):
                            self.assertEqual(a["combo"],b["combo"])
                            for field in ("reach","jointMass","strategy","ev","eq","actionEv"):
                                self.assertTrue(policy_lock._close(a[field],b[field]),(key,field,a[field],b[field]))
                self.assertEqual(actual["rows"][actor][next(i for i,x in enumerate(actual["rows"][actor]) if x["combo"]==row["combo"])]["strategy"],row["strategy"])
                wire=BytesIO();requests=b'{"op":"metric-range","path":'+json.dumps(relative).encode()+b',"seat":'+str(actor).encode()+b'}\n'
                policy_window_view.serve(win,"metrics",BytesIO(requests+requests),wire)
                replies=[json.loads(line) for line in wire.getvalue().splitlines()]
                self.assertFalse(replies[1]["evaluation"]["cacheHit"]);self.assertTrue(replies[2]["evaluation"]["cacheHit"])
        self.assertFalse(list(folder.glob("*.rlp")))
        print("policy-lock",mode,root,path,"nodes",r["nodes"],"bytes",r["archiveBytes"],"unlockedHalfPct",r["quality"]["unlocked"]["halfNashConvPctPot"],flush=True)

    def test_slab_workspace_failures_and_recovery(self):
        from . import policy_views
        folder=Path(self.enterContext(TemporaryDirectory()))
        archive,digest=self.cpu(folder,5)
        output=folder/"window.rls"
        with policy_archive.open_policy(archive,digest) as db:
            plan=self.q(db,[],[],"response")
            plan["action"]="solve"
            result=policy_lock.handle(db,plan,memory_bytes=256<<20,output=output)
        req=b'{"op":"metric-range","path":[],"seat":0}\n'
        with policy_window.PolicyWindow(output,result["manifestSha256"]) as win:
            def first(**options):
                wire=BytesIO()
                policy_window_view.serve(win,"metrics",BytesIO(req),wire,**options)
                return json.loads(wire.getvalue().splitlines()[1])
            low=first(budget=1)
            self.assertEqual(low["reason"],"VALUE_LIMIT_WORKSPACE")
            self.assertEqual(low["limitDetail"]["stage"],"river")
            need=low["limitDetail"]["required"]
            with mock.patch("study.policy_views._host_room",return_value=need-1):
                self.assertEqual(first()["reason"],"VALUE_LIMIT_HOST")
            with mock.patch("study.policy_views._host_room",side_effect=policy_views.HostSampleFailed()):
                self.assertEqual(first()["reason"],"VALUE_HOST_SAMPLE_FAILED")
            with mock.patch("study.policy_window.showdown",side_effect=MemoryError("synthetic")):
                self.assertEqual(first()["reason"],"VALUE_ALLOCATION_FAILED")
            self.assertTrue(all(n.payoff is None for n in win.nodes.values()))
            a=first(budget=need)
            b=first(budget=512<<20)
            self.assertTrue(policy_lock._close(a["node"]["ev"],b["node"]["ev"]))
            self.assertTrue(win.verify())
            self.assertEqual(a["node"]["valueStatus"],"ready")

    def test_current_river_facing_root_and_current_turn_to_river(self):
        for n,mode in ((5,"response"),(4,"equilibrium")):
            with self.subTest(start=n),TemporaryDirectory() as temp:
                folder=Path(temp);archive,digest=self.cpu(folder,n)
                root=[1] if n==5 else [0,0,"4d"]
                path=root if n==5 else root+[0]
                self.check(archive,digest,root,path,folder,mode)

    def test_gpu_native_policy_reference_no_device_training(self):
        with TemporaryDirectory() as temp:
            folder=Path(temp);source,receipt,*_=gpu_fixture(folder)
            output=folder/"gpu_policy.rls"
            r=save_native_policy(source,receipt["manifestSha256"],output,expected=receipt,source_commit="a"*40)
            root=[0,0,"3c",0,0,"4d"]
            with policy_archive.open_policy(output,r["manifestSha256"]) as db:
                node=db.policy_summary(root)
                if len(node["actions"])<2:
                    root=root+[0]
                self.assertGreater(len(db.policy_summary(root)["actions"]),1)
            self.check(output,r["manifestSha256"],root,root,folder,"response")


    def test_aggregate_and_ev_rule_roundtrip_with_failure_boundaries(self):
        with TemporaryDirectory() as temp:
            folder=Path(temp);archive,digest=self.cpu(folder,5)
            with policy_archive.open_policy(archive,digest) as db:
                q=self.q(db,[1],[1],"equilibrium")
                node=db.policy_summary([1]);label=node["actions"][0]
                delta=0.5 if node["frequencies"][0]<.99 else -0.5
                q["action"]="solve"
                for k in ("aggregate","ev"):
                    q["rule"]=dict(kind=k,action=label,deltaPp=delta,**({"temperature":.1} if k=="ev" else {}))
                    output=folder/(k+".rls")
                    r=policy_lock.handle(db,q,memory_bytes=256<<20,output=output)
                    with policy_window.PolicyWindow(output,r["manifestSha256"]) as win:
                        self.assertTrue(win.verify())
                        target=win.meta["nodeLock"]["targets"][0]
                        self.assertAlmostEqual(target["onReference"],target["target"],delta=1e-9)
                        self.assertIsNone(win.summary([])["ev"][0])
                        with self.assertRaisesRegex(ValueError,"resource budget"):
                            win.metric_report([],limit=1)
                    # Valid re-pinned manifest that changes a recorded constraint
                    # identity must still fail. Do not silently accept its rows.
                    tampered=folder/(k+"-tampered.rls")
                    with output.open("rb") as fp:
                        obj,end,_=directory(fp,r["manifestSha256"]);fp.seek(8)
                        obj["meta"]["constraint"]["actor"]=1-obj["meta"]["constraint"]["actor"]
                        with publish(tampered,"compact",output.stat().st_size,Budget()) as sink:
                            sink.write(fp.read(end-8));pin=sink.finish(obj)
                    with self.assertRaisesRegex(ValueError,"constraint provenance mismatch"):
                        policy_window.PolicyWindow(tampered,pin)
                    # Authentic manifest + corrupt body must fail even with
                    # strategy-only reads and no value computation.
                    with output.open("r+b") as fp:
                        fp.seek(8);b=fp.read(1);fp.seek(8);fp.write(bytes([b[0]^1]))
                    with policy_window.PolicyWindow(output,r["manifestSha256"]) as win:
                        with self.assertRaisesRegex(ValueError,"corrupt window policy block"):
                            win.summary([])
                # No output for unsupported non-river or response aggregate.
                q["mode"]="response";q["rule"]=dict(kind="aggregate",action=label,deltaPp=delta)
                with self.assertRaisesRegex(ValueError,"aggregate requires"):
                    policy_lock.handle(db,q,memory_bytes=256<<20,output=folder/"bad.rls")
                self.assertFalse((folder/"bad.rls").exists())
