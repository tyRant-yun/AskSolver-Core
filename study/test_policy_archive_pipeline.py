"""Bounded lossless chunk writer and two explicit verification levels."""
from hashlib import sha256
from itertools import chain,combinations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, mock
import numpy as np

from cuda.worker.game import DECK
from . import codec,compact
from .capacity import Budget, directory, publish, MIB
from .policy_archive import save_policy,save_rlp_policy,open_policy,_encode_one,_ChunkAbort
from .test_compact import FRAME


def public_spool(folder,widths=(16,24)):
    """Deterministic public physical policy, no native solve."""
    folder.mkdir()
    lines=FRAME.decode().splitlines()
    combos=list(combinations((c for c in DECK if c not in ("Jh","9d","2d")),2))
    rng=Random(1225)
    lines[5]=",".join("".join(h)+":1" for h in rng.sample(combos,widths[0]))
    lines[6]=",".join("".join(h)+":1" for h in rng.sample(combos,widths[1]))
    frame=("\n".join(lines)+"\n").encode()
    g,t=compact.geometry(frame)
    t.layouts(g.masks,g.cards)
    with (folder/"topology.tsv").open("w",encoding="ascii",newline="\n") as fp:
        for n in chain(t.trunk,t.group):
            fields=(["d",n.seat,n.amount,*(k for k,_ in n.edges)] if n.kind=="d" else
                    ["f",n.seat,int(2*n.amount)] if n.kind=="f" else
                    ["c",n.amount] if n.kind=="c" else ["s",int(2*n.amount)])
            fp.write(" ".join(map(str,fields))+"\n")
    rng=np.random.default_rng(1225)
    with (folder/"policy.f32").open("wb") as fp:
        for count in [t.units[0],*(x[0] for x in t.infos)]:
            # Mixture of positive random float accumulators, exact zeros,
            # signed zero and rare tiny positive support. Not a trained policy.
            data=rng.random(count,dtype=np.float32)*np.float32(5)
            data[::3]=0
            data[1::71]=np.float32(2**-90)
            data[2::113]=np.float32(-0.)
            fp.write(data.astype("<f4",copy=False).tobytes())
    return frame


class Pipeline(TestCase):
    def setUp(self):
        self.folder=Path(self.enterContext(TemporaryDirectory()))
        self.src=self.folder/"spool"
        self.frame=public_spool(self.src)
        self.pin=sha256((self.src/"policy.f32").read_bytes()).hexdigest()

    def save(self,name,**options):
        dest=self.folder/name
        r=save_policy(self.frame,self.src,dest,{"policySha256":self.pin},**options)
        return dest,r

    def test_shuffle_and_frame_bytes_match_legacy(self):
        raw=np.asarray([0.,-0.,1.,2**-90,4.7],dtype="<f4").tobytes()
        for level in (1,5):
            old=codec.pack(codec.shuffle(np.frombuffer(raw,"<f4")),level=level)
            result=_encode_one(raw,level,True,_ChunkAbort())
            self.assertEqual(result[0],old)
            self.assertEqual(result[1],sha256(old).hexdigest())

    def test_parallel_writer_and_full_verifier_are_byte_exact(self):
        serial,a=self.save("serial.rls")
        parallel,b=self.save("parallel.rls",workers=4,verify_chunks=True)
        self.assertEqual(serial.read_bytes(),parallel.read_bytes())
        self.assertEqual(a["manifestSha256"],b["manifestSha256"])
        self.assertFalse(a["writerVerification"]["inlineRoundtripVerified"])
        self.assertTrue(b["writerVerification"]["inlineRoundtripVerified"])
        self.assertEqual(b["provenance"]["policySha256"],self.pin)
        self.assertGreaterEqual(b["saveTimings"]["maximum_pending_chunks"],2)
        self.assertLessEqual(b["saveTimings"]["maximum_pending_chunks"],4)
        with open_policy(parallel,b["manifestSha256"]) as db:
            before=db._blocks.loads
            verified=db._blocks.verify_compressed()
            self.assertTrue(verified["compressedShaVerified"])
            self.assertFalse(verified["decodedPolicyVerified"])
            self.assertEqual(db._blocks.loads,before)
            stats={}
            self.assertTrue(db._blocks.verify(workers=4,timings=stats))
            self.assertGreaterEqual(stats["verify_maximum_pending_chunks"],2)
            self.assertLessEqual(stats["verify_maximum_pending_chunks"],4)
            self.assertEqual(db._blocks.loads-before,verified["verifiedChunks"])
            self.assertEqual(db.page([],0)["ev"],[None,None])
            self.assertGreater(stats["verify_zstd_decode_task_s"],0)
            self.assertGreater(stats["verify_unshuffle_task_s"],0)
        self.assertGreater(b["saveTimings"]["shuffle_task_s"],0)
        self.assertGreater(b["saveTimings"]["zstd_compress_task_s"],0)

    def test_compressed_integrity_is_not_decoded_source_verification(self):
        good,r=self.save("good.rls")
        bad=self.folder/"wrong-source.rls"
        with good.open("rb") as fp:
            obj,end,_=directory(fp,r["manifestSha256"])
            obj["meta"]["provenance"]["policySha256"]="0"*64
            fp.seek(8)
            with publish(bad,"compact",good.stat().st_size,Budget()) as sink:
                sink.write(fp.read(end-8));pin=sink.finish(obj)
        with open_policy(bad,pin) as db:
            self.assertTrue(db._blocks.verify_compressed()["compressedShaVerified"])
            with self.assertRaisesRegex(ValueError,"policy source hash mismatch"):
                db._blocks.verify(workers=2)
        with good.open("r+b") as fp:
            fp.seek(8);raw=fp.read(1);fp.seek(8);fp.write(bytes([raw[0]^1]))
        with open_policy(good,r["manifestSha256"]) as db:
            with self.assertRaisesRegex(ValueError,"corrupt policy chunk"):
                db._blocks.verify_compressed()
            with self.assertRaisesRegex(ValueError,"corrupt policy chunk"):
                db._blocks.verify(workers=2)

    def test_inline_roundtrip_fault_queue_limit_and_cancel_leave_no_archive(self):
        real_pack=codec.pack
        def corrupt(data,*,level):
            return real_pack(b"\0"*len(data),level=level)
        bad=self.folder/"bad.rls"
        with mock.patch("study.policy_archive.codec.pack",side_effect=corrupt):
            with self.assertRaisesRegex(ValueError,"roundtrip mismatch"):
                self.save("bad.rls",workers=2,verify_chunks=True)
        self.assertFalse(bad.exists())
        with self.assertRaisesRegex(ValueError,"chunk encoder queue budget"):
            self.save("bad.rls",workers=4,queue_bytes=MIB)
        cancel=Event()
        with self.assertRaises(InterruptedError):
            self.save("bad.rls",workers=4,cancel=cancel.is_set,progress=lambda *_:cancel.set())
        self.assertFalse(bad.exists())
        self.assertFalse(list(self.folder.glob("*.partial")))
        self.assertFalse((self.folder/".study-save.lock").exists())

    def test_actual_checksum_verification_cancel(self):
        dest,r=self.save("good.rls")
        count=0
        def cancel():
            nonlocal count
            count+=1
            if count>1:raise InterruptedError("controlled verification stop")
        with open_policy(dest,r["manifestSha256"]) as db:
            with self.assertRaises(InterruptedError):
                db._blocks.verify(cancel,workers=4)
            self.assertTrue(db._blocks.verify())

    def test_parallel_rlp_authenticates_source_banks_and_matches_serial(self):
        from .test_stream_eval import fixture
        from .test_evaluate import spot
        spec=spot("jam")
        spec["streetMenus"]["flop"][0]["bet"]="jam"
        rng=Random(1225)
        combos=list(combinations((c for c in DECK if c not in spec["board"]),2))
        spec["ranges"]=[{"".join(h):1 for h in rng.sample(combos,w)} for w in (32,48)]
        source=self.folder/"source.rlp";pin=fixture(source,spec)
        a=self.folder/"rlp-serial.rls";b=self.folder/"rlp-parallel.rls"
        original=save_rlp_policy(source,pin,a)
        parallel=save_rlp_policy(source,pin,b,workers=4,verify_chunks=True)
        self.assertEqual(a.read_bytes(),b.read_bytes())
        self.assertEqual(original["manifestSha256"],parallel["manifestSha256"])
        self.assertTrue(parallel["writerVerification"]["sourceBankShaAuthenticated"])
        with open_policy(b,parallel["manifestSha256"]) as db:
            self.assertTrue(db.verify(workers=4))
        with source.open("r+b") as fp:
            byte=fp.read(1);fp.seek(0);fp.write(bytes([byte[0]^1]))
        failure=self.folder/"bad-bank.rls"
        with self.assertRaisesRegex(ValueError,"RLP bank checksum mismatch"):
            save_rlp_policy(source,pin,failure,workers=4,verify_chunks=True)
        self.assertFalse(failure.exists())
        self.assertFalse(list(self.folder.glob("*.partial")))
