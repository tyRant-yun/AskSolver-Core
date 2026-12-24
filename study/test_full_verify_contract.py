"""Full verification tests through the actual RLP -> native S3 producer."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from study.parallel_full import save
from study.test_evaluate import spot
from study.test_stream_eval import fixture
from study.store import open_study
from study import parallel_full

class FullVerifier(unittest.TestCase):
    def test_wrong_turn_equity_is_not_semantically_verified(self):
        with TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"raw.rlp", Path(tmp)/"full.rls"
            spec=spot("jam")
            digest=fixture(src,spec)
            original=parallel_full._front
            seen=0
            def invalid_front(strategy, values, actions):
                nonlocal seen
                seen += 1
                # Model a producer-side value-plane bug on a non-root board.
                if seen == 1:
                    values = values.copy()
                    values[0,1,0] = 1.5
                return original(strategy, values, actions)
            with patch.object(parallel_full, "_front", side_effect=invalid_front):
                receipt=save(src,digest,dst,workers=1)
            with open_study(dst,receipt["manifestSha256"]) as db:
                self.assertTrue(db.verify())
                self.assertIsNotNone(db.summary([])["eq"][0])
                with self.assertRaisesRegex(ValueError, "equity outside"):
                    db.verify_semantic()

    def test_exact_equity_boundaries_are_legal(self):
        with TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"raw.rlp", Path(tmp)/"full.rls"
            digest=fixture(src,spot("jam"),uniform=True)
            original=parallel_full._front
            def legal_front(strategy, values, actions):
                values=values.copy()
                values[0,1,0]=0.
                values[0,1,-1]=1.
                return original(strategy,values,actions)
            with patch.object(parallel_full,"_front",side_effect=legal_front):
                receipt=save(src,digest,dst,workers=1)
            with open_study(dst, receipt["manifestSha256"]) as db:
                self.assertTrue(db.verify_semantic())

    def test_semantic_walk_does_not_redecode_oversize_parent_for_each_river(self):
        with TemporaryDirectory() as tmp:
            src,dst=Path(tmp)/"raw.rlp",Path(tmp)/"full.rls"
            digest=fixture(src,spot("jam"))
            receipt=save(src,digest,dst,workers=1)
            with open_study(dst,receipt["manifestSha256"]) as db:
                blocks=db._blocks
                original=blocks._raw
                seen=Counter()
                def read(key):
                    seen[key]+=1
                    return original(key)
                # Exercise the same oversized-uncacheable path without
                # allocating 32MiB for every synthetic fixture block.
                with patch("study.physical.MIB",0),patch.object(blocks,"_raw",side_effect=read):
                    self.assertTrue(db.verify_semantic())
                self.assertEqual(len(seen),2402)
                self.assertEqual(seen.most_common(1)[0][1],1)
