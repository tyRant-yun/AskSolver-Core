"""Synthetic coverage of the W4 comparison and failure handling."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import w4_pairs as w4


def sample(board, label, seconds, rounds, passed=True):
    key = ("hardware", board, "kernel")
    return key, dict(status="passed" if passed else "quality_miss", passed=passed,
                     tts_s=seconds, rounds=rounds,
                     meets_goal=passed and seconds <= 90 and rounds <= 384)


class Pairing(unittest.TestCase):
    def test_launcher_defaults_match_independent_review(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent / "w4"))
        from paired import ORDER, one
        from framework.experiment_config import load, w4_checkpoints
        from framework.tts_run import synthetic_input
        from menus import build_input

        config = load()
        self.assertEqual(tuple(config["boards"]), w4.BOARDS)
        self.assertEqual(tuple(ORDER), w4.LABELS)
        self.assertEqual(tuple(ORDER.values()), (2, 3, 3, 2))
        self.assertEqual(w4_checkpoints(config), w4.POINTS)
        self.assertEqual(config["comparison_target_pct"], w4.TARGET)
        for name, cards in config["boards"].items():
            with self.subTest(name=name):
                self.assertEqual(build_input(*synthetic_input(cards)), w4.spec(name))
        with patch("paired.tts.run") as run:
            one(Path("trial"), "8h7d2c-B1", config)
        run.assert_called_once_with(Path("trial/8h7d2c-B1"), w4.TARGET, 3,
                                    config=config, board_name="8h7d2c", points=w4.POINTS)

    def test_pairs_and_miss(self):
        board = "Qs9s4h"
        runs = dict(A1=sample(board, "A1", 100, 448)[1],
                    B1=sample(board, "B1", 89, 384)[1],
                    B2=sample(board, "B2", 85, 384, False)[1],
                    A2=sample(board, "A2", 95, 416)[1])
        result = w4.compare(runs)
        p, q = result["pairs"]
        self.assertAlmostEqual(p["reduction_pct"], 11)
        self.assertEqual(p["rounds_saved"], 64)
        self.assertTrue(p["b_meets_goal"])
        self.assertFalse(q["comparable"])
        self.assertIsNone(result["mean"])

    def test_failure_and_unequal_hardware(self):
        root = Path("fixtures")
        board = "Qs9s4h"

        def inspect(path, b, label):
            if label == "B2":
                raise FileNotFoundError
            if label == "A2":
                return sample("different", label, 100, 448)
            return sample(b, label, 100, 448)

        with patch.object(w4, "inspect", side_effect=inspect):
            output = w4.report(root)
        data = output["boards"][board]
        self.assertEqual(data["runs"]["B2"]["status"], "missing")
        self.assertEqual(data["runs"]["A2"]["status"], "invalid")
        self.assertTrue(data["pairs"][0]["comparable"])
        self.assertFalse(data["pairs"][1]["comparable"])


class Records(unittest.TestCase):

    def test_tampered_plan_blocks_pair_claims(self):
        scratch = Path(__file__).resolve().parents[2] / "target/W4-BENCH"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as temp:
            root = Path(temp)
            (root / "plan.json").write_text('{"budget_s":30}', encoding="utf8")
            with patch.object(w4, "inspect", side_effect=lambda p, b, l: sample(b, l, 89, 384)):
                result = w4.report(root)
        self.assertFalse(result["plan_valid"])
        self.assertFalse(result["boards"]["Qs9s4h"]["pairs"][0]["comparable"])

    def test_first_hit_tampering(self):
        def row(n, br):
            return dict(rounds=n, bb_ev=0, sb_ev=0, bb_br=br, sb_br=0,
                        half_pct=br * 5000 / 2000)
        curve = [row(64, 0.08), row(96, 0.02)]
        self.assertEqual(w4.first_hit(curve, "gpu-checkpoint-target"), 96)
        for tampered in ([dict(curve[0], half_pct=0.05), curve[1]],
                         [row(64, 0.02), curve[1]],
                         [curve[0], dict(curve[1], rounds=128)]):
            with self.subTest(tampered=tampered), self.assertRaises(ValueError):
                w4.first_hit(tampered, "gpu-checkpoint-target")

    def test_present_but_incomplete_preserved(self):
        scratch = Path(__file__).resolve().parents[2] / "target/W4-BENCH"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as temp:
            root = Path(temp)
            folder = root / "Qs9s4h-A1"
            folder.mkdir()
            (folder / "status.json").write_text('{"ok":false}', encoding="utf8")
            result = w4.report(root)
        self.assertEqual(result["boards"]["Qs9s4h"]["runs"]["A1"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
