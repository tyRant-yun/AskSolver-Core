"""The quality path must read physical policy, never bypass integrity or change EV."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from study import decoded, parallel_full
from study.store import open_study
from study.test_evaluate import spot
from study.test_stream_eval import fixture

class FullPolicyRead(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.dst = root/"saved.rls"
        src = root/"frozen.rlp"
        s = spot("jam")
        s["ranges"] = [{"AcAd": 1, "QcQd": .5, "9sAs": .1},
                       {"KcKd": 1, "AcKh": .4}]
        self.digest = parallel_full.save(src, fixture(src, s), self.dst,
                                         workers=1)["manifestSha256"]

    def test_exact_root_metrics_without_replaying_for_unused_planes(self):
        with open_study(self.dst, self.digest) as db:
            old = lambda g, r, layout: db._blocks._block(g, r)[0]
            with patch.object(db._blocks, "policy_for_quality", side_effect=old):
                baseline = decoded.quality(db)
        with open_study(self.dst, self.digest) as db:
            original = db._blocks._decode
            def decode(g, r, **kw):
                self.assertEqual(r, 0, "quality requested a discarded river display")
                return original(g, r, **kw)
            with patch.object(db._blocks, "_decode", side_effect=decode):
                self.assertEqual(decoded.quality(db), baseline)
            self.assertTrue(db.verify_semantic())  # the independent gate still replays all planes

    def test_corrupt_river_does_not_produce_quality(self):
        with open_study(self.dst, self.digest) as db:
            pos, _, _ = db._blocks.index[1, 1]
        with self.dst.open("r+b") as f:
            f.seek(pos)
            byte = f.read(1)
            f.seek(pos)
            f.write(bytes([byte[0] ^ 1]))
        with open_study(self.dst, self.digest) as db:
            with self.assertRaisesRegex(ValueError, "corrupt S3 block"):
                decoded.quality(db)

    def test_cancel_before_quality_pass(self):
        with open_study(self.dst, self.digest) as db:
            with self.assertRaises(InterruptedError):
                decoded.quality(db, cancel=lambda: True)
