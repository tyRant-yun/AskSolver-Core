"""Research gates for the explicit lossless policy archive; no solver or EV replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import chain, accumulate
from hashlib import sha256
from threading import Event
from unittest import TestCase, mock
import numpy as np

from . import compact, rlp
from .capacity import Budget, directory, publish, MIB
from .policy_archive import save_policy, save_rlp_policy, open_policy
from .store import open_study
from .test_compact import FRAME
from .test_stream_eval import fixture
from .test_evaluate import spot


class PolicyPrototype(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.guard = self.enterContext(mock.patch("study.stream_eval._library", side_effect=AssertionError("evaluation forbidden")))
        self.enterContext(mock.patch("study.codec._library", side_effect=AssertionError("native policy codec forbidden")))
        self.enterContext(mock.patch("study.replay.Replay.run", side_effect=AssertionError("replay forbidden")))

    def cpu_spool(self):
        g,t = compact.geometry(FRAME)
        t.layouts(g.masks,g.cards)
        spool = self.folder/"native"
        spool.mkdir()
        with (spool/"topology.tsv").open("w",encoding="ascii",newline="\n") as fp:
            for n in chain(t.trunk,t.group):
                fields = (["d",n.seat,n.amount,*(k for k,_ in n.edges)] if n.kind == "d" else
                          ["f",n.seat,int(2*n.amount)] if n.kind == "f" else
                          ["c",n.amount] if n.kind == "c" else ["s",int(2*n.amount)])
                fp.write(" ".join(map(str,fields))+"\n")
        rng = np.random.default_rng(1322)
        with (spool/"policy.f32").open("wb") as fp:
            for count in [t.units[0],*(i[0] for i in t.infos)]:
                x = rng.integers(0,5,count).astype("<f4")
                x[::16] = 2**-90
                fp.write(x.tobytes())
        return g,t,spool

    def test_cpu_physical_strategy_reopens_without_any_evaluation_and_preserves_support(self):
        g,t,src=self.cpu_spool()
        pin=sha256((src/"policy.f32").read_bytes()).hexdigest()
        dest=self.folder/"cpu.rls"
        receipt=save_policy(FRAME,src,dest,{"policySha256":pin,"scoreSource":"training","targetMet":False,"rounds":5})
        self.assertEqual(receipt["provenance"]["policySha256"],pin)
        self.assertEqual(receipt["sourceQuality"]["targetMet"],False)
        self.assertEqual(receipt["qualityBasis"],"training-source")
        with self.assertRaisesRegex(ValueError,"unknown S3 layout"):
            open_study(dest,receipt["manifestSha256"])
        with open_policy(dest,receipt["manifestSha256"]) as db:
            self.assertTrue(db.verify())
            reader=rlp._reader(None);bases=list(accumulate([t.units[0],*(x[0] for x in t.infos)],initial=0))
            with (src/"policy.f32").open("rb") as fp:
                for path in ([],[0,0,"2c",0,0,"3c"]):
                    p=db._position(tuple(path));n=db._node(p.index);oracle=reader.strategy(fp,t,bases,p.group,p.index,n)
                    page=db.policy_page(path,n.seat)
                    self.assertEqual([x["strategy"] for x in page["rows"]],oracle)
                    self.assertEqual(page["ev"],[None,None]);self.assertEqual(page["metricsState"],"not-materialized")
                    self.assertTrue(all(x["actionEv"] is None for x in page["rows"]))
            with self.assertRaisesRegex(ValueError,"not materialized"):
                db._blocks.read(0,"values",0,1)
        # Modify compressed first chunk while preserving manifest/footer.
        with dest.open("r+b") as fp:
            fp.seek(8);x=fp.read(1);fp.seek(8);fp.write(bytes([x[0]^1]))
        with open_policy(dest,receipt["manifestSha256"]) as db:
            with self.assertRaisesRegex(ValueError,"corrupt policy chunk"):
                db.policy_page([],0)

    def test_gpu_rlp_banks_authenticate_during_single_write_and_rows_match_existing_query(self):
        spec=spot("jam")
        spec["ranges"]=[{"AcAd":1,"QcQd":.3,"AcKh":.01},{"AcAd":1,"KcKd":.25,"8h8s":2**-90}]
        src=self.folder/"gpu.rlp";digest=fixture(src,spec)
        dest=self.folder/"gpu.rls";receipt=save_rlp_policy(src,digest,dest)
        self.assertEqual(receipt["provenance"]["sourceManifestSha256"],digest)
        self.assertEqual(receipt["qualityBasis"],"gpu-checkpoint-not-evaluated")
        self.assertEqual(receipt["sourceQuality"]["quality"],"not-evaluated")
        reader=rlp._reader(None)
        with open_policy(dest,receipt["manifestSha256"]) as db, reader.open_session_archive(src) as fp:
            g,t,summary=reader.metadata(fp,digest)
            self.assertTrue(db.verify())
            for path in ([],[0,0,"2d",0,0,"2h"]):
                qpath=[{"kind":"action","index":s} if type(s) is int else {"kind":"deal","card":s} for s in path]
                old=reader.query(fp,g,t,qpath,0);page=db.policy_page(path,old["actor"])
                self.assertEqual([x["strategy"] for x in page["rows"]],[x["strategy"] for x in old["rows"]])
                self.assertAlmostEqual(page["absoluteReach"],old["absoluteReach"],delta=1e-12)
        # A valid envelope must not authorize a changed original bank. Corrupt
        # one finite accumulator at its lowest bit without updating RLP hash.
        with src.open("r+b") as fp:
            x=fp.read(1);fp.seek(0);fp.write(bytes([x[0]^1]))
        bad=self.folder/"changed.rls"
        with self.assertRaisesRegex(ValueError,"RLP bank checksum mismatch"):
            save_rlp_policy(src,digest,bad)
        self.assertFalse(bad.exists())
        self.assertFalse((self.folder/".study-save.lock").exists())

    def test_cancel_wrong_producer_pin_and_mislabeled_quality_fail_closed(self):
        _,_,src=self.cpu_spool()
        stopped=self.folder/"stopped.rls";cancel=Event()
        with self.assertRaises(InterruptedError):
            save_policy(FRAME,src,stopped,{},cancel=cancel.is_set,progress=lambda *_:cancel.set())
        with self.assertRaisesRegex(ValueError,"frozen source identity mismatch"):
            save_policy(FRAME,src,stopped,{"policySha256":"0"*64})
        self.assertFalse(stopped.exists()); self.assertFalse(list(self.folder.glob("*.partial")))
        archive=self.folder/"good.rls";result=save_policy(FRAME,src,archive,{})
        # Even a producer-generated manifest cannot label GPU claims as CPU source quality.
        bad=self.folder/"wrong-label.rls"
        with archive.open("rb") as fp:
            obj,end,_=directory(fp,result["manifestSha256"]);fp.seek(8)
            obj["meta"]["sourceKind"]="resident-policy/1"
            with publish(bad,"compact",archive.stat().st_size,Budget()) as sink:
                sink.write(fp.read(end-8));wrong=sink.finish(obj)
        with self.assertRaisesRegex(ValueError,"source quality mislabeled"):
            open_policy(bad,wrong)
        self.assertFalse((self.folder/".study-save.lock").exists())
