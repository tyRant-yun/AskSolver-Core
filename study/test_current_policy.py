"""Host-only CPU current-street physical spool parity; no CFR or native training."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest import TestCase,mock
from itertools import chain
import numpy as np

from . import compact, frozen_policy, policy_archive, policy_views, policy_equity, reports
from .capacity import Budget
from .frozen_source import make_frozen_receipt
from .storage_target import POLICY,target_expectation
from .store import open_study
from .test_compact import FRAME
from .test_frozen_policy import packed_fixture
from .test_policy_views import FixedPolicyViews
from research.test_cpu_freeze_census import direct


class CurrentPolicy(TestCase):
    def frame(self,n):
        frame=direct(FRAME,b"Jh,9d,2d,3c"+(b",4d" if n==5 else b""),n)
        lines=frame.splitlines()
        lines[7+n-3]=b"2/3300,7500/5000/@1:20000x/@2:jam"
        return b"\n".join(lines)+b"\n"

    def fixture(self,folder,frame):
        game,tree=compact.geometry(frame)
        slots=tree.turn_cells+tree.river_cells
        packed,raw=folder/"packed",folder/"raw";packed.mkdir();raw.mkdir()
        witness=packed/"topology.tsv"
        with witness.open("wb") as fp:
            for node in chain(tree.trunk,tree.group):
                fields=(["d",node.seat,node.amount,*(k for k,_ in node.edges)] if node.kind=="d" else
                        ["f",node.seat,int(2*node.amount)] if node.kind=="f" else
                        ["c",node.amount] if node.kind=="c" else ["s",int(2*node.amount)])
                fp.write((" ".join(map(str,fields))+"\n").encode("ascii"))
        (raw/"topology.tsv").write_bytes(witness.read_bytes())
        codes=np.random.default_rng(734).integers(0,256,slots,dtype=np.uint16)
        words=packed_fixture(packed,codes,16)
        (raw/"policy.f32").write_bytes(words.tobytes())
        with frozen_policy.PackedPhysicalPolicy(packed,slots,16) as reader:pins=reader.capture()
        provenance=dict(sourceCommit="a"*40,candidateSha256="b"*64,evCbb=[0.,0.],brCbb=[1.,1.],
            trainingEvCbb=[0.,0.],trainingBrCbb=[1.,1.],halfCbb=1.,rounds=100,stop="rounds",
            targetCbb=0.,targetMet=False,solverTargetMet=False,auditRequested=False,scoreSource="training",
            bits=16,policySourceEncoding=frozen_policy.FORMAT,**pins)
        inp=sha256(frame).hexdigest();topology=compact.witness(tree,witness)
        quality={k:provenance[k] for k in ("evCbb","brCbb","trainingEvCbb","trainingBrCbb","halfCbb","rounds",
                                             "stop","targetCbb","targetMet","solverTargetMet","auditRequested","scoreSource")}
        meta=compact.metadata(game,tree,dict(provenance,inputSha256=inp,topologySha256=topology))
        sealed=make_frozen_receipt(backend="cpu",encoding=frozen_policy.FORMAT,input_sha256=inp,
              topology_sha256=topology,game_id=meta["gameId"],source_commit=provenance["sourceCommit"],
              build_sha256=provenance["candidateSha256"],algorithm="compact-dcfr/2",rounds=100,
              public_nodes=tree.nodes,scope="complete-tree",quality_basis="training-source",source_quality=quality,
              artifact_sha256=pins["nativePolicySha256"],artifact_bytes=2*slots,logical_policy_bytes=4*slots,
              policy_sha256=pins["policySha256"],mapping_sha256=pins["nativePolicyDescriptorSha256"],
              precision={"bits":16})
        return game,tree,packed,raw,provenance,sealed

    def test_river_metrics_reject_other_range_with_identical_policy_bytes(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        frame = self.frame(5)
        _, tree, _, raw, *_ = self.fixture(folder, frame)
        # Force check-check. AdKc blocks both Ad hands, beats AcQc/AsQs
        # and loses to 9hTd. Only the losing matchup's weight changes.
        words = np.ones(tree.units[0], dtype="<f4")
        for node in (tree.trunk[0], tree.trunk[tree.trunk[0].edges[0][1]]):
            self.assertEqual(node.edges[0][0], 0)
            width = tree.widths[node.seat]
            words[node.offset+width:node.offset+width*len(node.edges)] = 0
        words.tofile(raw/"policy.f32")

        def opened(name, data):
            path = folder/name
            receipt = policy_archive.save_policy(data, raw, path, {})
            return self.enterContext(policy_archive.open_policy(path, receipt["manifestSha256"]))

        a = opened("a.rls", frame)
        b = opened("b.rls", frame.replace(b"9hTd:1", b"9hTd:0.2"))
        self.assertEqual(a.meta["provenance"]["policySha256"], b.meta["provenance"]["policySha256"])
        for cache_type, query in ((policy_views.PolicyMetrics, policy_views.metric_query),
                                  (policy_equity.PolicyEquity, policy_equity.equity_query)):
            with self.subTest(cache=cache_type.__name__):
                cache = cache_type(a)
                for db, source, weight in ((a, cache, 1), (b, cache_type(b), .2)):
                    report = query(db, source, [], 0)
                    row = next(r for r in report["rows"] if r["combo"] in ("AdKc", "KcAd"))
                    self.assertAlmostEqual(row["opponentMass"], 1.8+weight)
                    self.assertAlmostEqual(row["eq"], 1.8/(1.8+weight), delta=2e-6)
                    if query is policy_views.metric_query:
                        self.assertAlmostEqual(row["ev"], 3.6/(1.8+weight), delta=2e-6)
                with self.assertRaises(ValueError):
                    query(b, cache, [], 0)
                # A wrong cold request must fail before evaluating or caching.
                cold = cache_type(a)
                with self.assertRaises(ValueError):
                    query(b, cold, [], 0)
                self.assertFalse(cold.cache)

    def test_fold_equity_obeys_workspace_limit(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        frame = self.frame(5)
        _, _, _, raw, *_ = self.fixture(folder, frame)
        path = folder/"river.rls"
        receipt = policy_archive.save_policy(frame, raw, path, {})
        with policy_archive.open_policy(path, receipt["manifestSha256"]) as db:
            with self.assertRaises(policy_views.ResourceBudgetExceeded):
                policy_equity.PolicyEquity(db, limit=1).read([1, 0])
            report = policy_equity.equity_query(db, policy_equity.PolicyEquity(db), [1, 0])
            self.assertEqual(report["node"]["eq"], [None, None])

    def test_complete_current_street_native_and_raw_strategy_and_metrics(self):
        for n in (4,5):
            with self.subTest(n=n),TemporaryDirectory() as temp:
                folder=Path(temp);frame=self.frame(n);g,t,packed,raw,p,sealed=self.fixture(folder,frame)
                target=folder/"policy.rls";rawtarget=folder/"raw.rls";valued=folder/"valued.rls"
                tick=perf_counter()
                with mock.patch("study.replay.Replay.run",side_effect=AssertionError("replay during save")), \
                     mock.patch.object(frozen_policy.PackedPhysicalPolicy,"capture",side_effect=AssertionError("duplicate source scan")):
                    a=policy_archive.save_policy(frame,packed,target,p,frozen_source=sealed)
                    b=policy_archive.save_policy(frame,raw,rawtarget,dict(scoreSource="training",rounds=100))
                policy_seconds=perf_counter()-tick
                self.assertFalse((packed/"policy.f32").exists())
                self.assertEqual(a["provenance"]["policySha256"],b["provenance"]["policySha256"])
                paths=[[],[0],[1]]
                if n==4:paths += [[0,0],[0,0,"4d"],[0,0,"4d",0],[0,0,"Ad"]]
                ref=compact.save_shared(frame,raw,valued,dict(scoreSource="training",rounds=100),
                                        mode="full",budget=Budget(),audit=False)
                with policy_archive.open_policy(target,a["manifestSha256"]) as x, \
                     policy_archive.open_policy(rawtarget,b["manifestSha256"]) as y,open_study(valued,ref["manifestSha256"]) as z:
                    self.assertTrue(x.verify());self.assertTrue(z.verify())
                    self.assertEqual(x.meta["policyGeometry"],"current-street-physical/1")
                    self.assertEqual(x.meta["gameId"],z.meta["gameId"])
                    for path in paths:
                        for seat in (0,1):
                            q=policy_views.strategy_query(x,"range",path,seat)
                            self.assertEqual(q,policy_views.strategy_query(y,"range",path,seat))
                            wanted=reports.range_report(z,path,seat)
                            self.assertEqual(q["node"]["absoluteReach"],wanted["node"]["absoluteReach"])
                            for row,w in zip(q["rows"],wanted["rows"],strict=True):
                                for key in ("combo","reach","opponentMass","jointMass","strategy"):
                                    self.assertEqual(row[key],w[key],(path,seat,key))
                                self.assertIsNone(row["ev"]);self.assertIsNone(row["eq"])
                    # Independent EQ uses exactly reached ranges, not future
                    # policy replay, including current-street physical geometry.
                    eq=policy_equity.PolicyEquity(x)
                    for path in ([[],[0,0,"4d"]] if n==4 else [[]]):
                        for seat in (0,1):
                            with mock.patch("study.policy_views._local",side_effect=AssertionError("EQ must not replay")), \
                                 mock.patch("study.policy_views._flop",side_effect=AssertionError("EQ must not replay")):
                                got=policy_equity.equity_query(x,eq,path,seat)
                            wanted=reports.range_report(z,path,seat)
                            self.assertEqual(got["node"]["valueStatus"],"equity-ready")
                            self.assertEqual(got["node"]["ev"],[None,None])
                            for arow,w in zip(got["rows"],wanted["rows"],strict=True):
                                self.assertIsNone(arow["ev"]);self.assertIsNone(arow["actionEv"])
                                if w["eq"] is None:self.assertIsNone(arow["eq"])
                                else:self.assertAlmostEqual(arow["eq"],w["eq"],delta=2e-6)
                    if n==4:
                        self.assertEqual(policy_views.strategy_query(x,"chance-menu",[0,0],0),reports.chance_menu(z,[0,0]))
                FixedPolicyViews.compare(self,(target,a["manifestSha256"]),(valued,ref["manifestSha256"]),paths)
                print(f"current-policy host proof start={n} nodes={t.nodes} bytes={target.stat().st_size}/{valued.stat().st_size} raw+packed save {policy_seconds:.4f}s",flush=True)
                self.assertEqual(target_expectation(POLICY,"cpu","turn" if n==4 else "river")["layout"],POLICY)
