"""Only JSON/CSV reads and arithmetic. No engine imports or subprocesses."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import menu_receipt as m


class MenuReceiptTests(unittest.TestCase):
    def test_each_sealed_anchor_and_no_promotion(self):
        for board, pair in {
            "8h7d2c": (127, 363),
            "Ks9s4h": (117, 177),
            "QsJhTd": (211, 352),
        }.items():
            with self.subTest(board=board):
                r = m.receipt(board)
                self.assertEqual(r["historical_anchor_cbb"], pair)
                self.assertIsNone(r["production_recommendation"])
                self.assertLess(r["restricted_delta_bb_vs"]["fixed"][0], 0)
                self.assertGreater(r["restricted_delta_bb_vs"]["fixed"][1], 0)
                self.assertEqual(
                    set(r["common_tree_gpu_status"].values()), {"gpu-out-of-memory"}
                )
                self.assertTrue(r["untested_local_pairs_cbb"])

    def test_unknown_scope(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            m.receipt("AsKsQs")

    def test_signal_is_disjunctive_inclusive_and_not_a_delete_decision(self):
        for f, u, expected in [
            (0.1, 0, "protect-for-probe"),
            (0.05, 0.01, "protect-for-probe"),
            (0.09, 0.009, "test-removal-not-pruned"),
            (None, None, "evidence-missing"),
        ]:
            self.assertEqual(m.screen(f, u, 0.1, 0.01), expected)
        self.assertTrue(
            all(
                a["signal"] == "evidence-missing"
                for a in m.receipt("QsJhTd")["action_signals"]
            )
        )

    def test_only_one_axis_can_move_and_no_duplicates(self):
        self.assertEqual(m.offsets((100, 160), {(100, 170)}, 10), [])
        r = m.receipt("8h7d2c", 10)
        pair = r["historical_anchor_cbb"]
        for p in r["untested_local_pairs_cbb"]:
            self.assertEqual(sorted(abs(x - y) for x, y in zip(p, pair)), [0, 10])
            self.assertTrue(m.LOW <= p[0] <= p[1] - m.GAP and p[1] <= m.HIGH)
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                m.offsets((100, 160), set(), bad)

    def test_bad_threshold_and_non_integral_price(self):
        with self.assertRaises(ValueError):
            m.receipt("8h7d2c", floor_bb=float("nan"))
        with self.assertRaises(ValueError):
            m.amount_pair("33.33%+75%")

    def test_tamper_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            (here / "results").mkdir()
            (here / "results" / "corrupt.csv").write_bytes(b"one\ntwo\n")
            (here / "results-index.json").write_text('{"corrupt.csv":"wrong"}')
            with (
                patch.object(m, "HERE", here),
                self.assertRaisesRegex(ValueError, "sealed bytes"),
            ):
                m.read_table("corrupt.csv")


if __name__ == "__main__":
    unittest.main()
