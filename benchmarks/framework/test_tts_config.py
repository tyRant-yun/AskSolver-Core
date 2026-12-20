"""CPU-only checks of launch configuration and the shared cold-run boundary."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework import tts_run
from framework.experiment_config import DEFAULT, load, refined
from game import DCFR
from menus import build_input
from verify_tts import POINTS, TARGETS, expected_input


class ConfigTests(unittest.TestCase):
    def test_default_matches_independent_w3_input(self):
        config = load()
        cards = config["boards"][config["primary_board"]]
        spot, profile = tts_run.synthetic_input(cards)
        self.assertEqual(json.dumps(build_input(spot, profile), indent=2) + "\n",
                         expected_input().decode())
        self.assertEqual(config["base_checkpoints"], POINTS)
        self.assertEqual(config["targets_pct"], list(TARGETS))
        self.assertEqual(refined(config), sorted(POINTS + [464, 480, 496]))

    def test_rejects_malformed_inputs(self):
        original = load()
        examples = [
            {"schema": "riverline-tts-experiment/2"},
            {"bogus": True},
            {"boards": {"QsQs4h": ["Qs", "Qs", "4h"]}},
            {"boards": {"Xs9s4h": ["Xs", "9s", "4h"]}},
            {"primary_board": []},
            {"base_checkpoints": [64, 64, 768]},
            {"extra_checkpoints": [448]},
            {"extra_checkpoints": [800]},
            {"fixed_checkpoints": [True, 32]},
            {"comparison_target_pct": float("nan")},
            {"targets_pct": [0.1, 0.1]},
            {"budget_rounds": 0},
            {"timeout_s": 0},
        ]
        with TemporaryDirectory() as root:
            path = Path(root) / "config.json"
            for replacement in examples:
                with self.subTest(replacement=replacement):
                    path.write_text(json.dumps(dict(original, **replacement)), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "config.json"):
                        load(path)
            path.write_text('{"schema": 1, "schema": 2}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                load(path)

    def test_custom_job_and_worker_isolation(self):
        config = deepcopy(load(DEFAULT))
        config["timeout_s"] = 20
        cards = config["boards"]["8h7d2c"]
        script = Path("alt/worker.py")
        status = {"manifestSha256": "manifest"}
        with (
            TemporaryDirectory() as root,
            patch.dict(os.environ, {"W2_MODE": "outside"}),
            patch.object(tts_run, "disk_usage") as disk_usage,
            patch.object(tts_run, "snapshot", return_value="device"),
            patch.object(tts_run, "perf_counter", side_effect=[11, 14, 15]),
            patch.object(tts_run, "read", side_effect=[{"receipt": 1}, {"timeline": 2}]),
            patch.object(tts_run.runner, "solve", return_value=({}, [], status)) as solve,
            patch.object(tts_run.runner, "worker", return_value={"page": []}) as worker,
            patch.object(tts_run.runner, "validate") as validate,
            patch("seal.record", return_value={"strategySha256": "strategy"}),
        ):
            disk_usage.return_value.free = 10 << 30
            checked = []
            out = Path(root) / "run"
            job = tts_run.run_job(out, config, cards, [32, 64], .03, script, {"W2_MODE": "new"},
                                  DCFR, check_root=lambda *args: checked.append(args))
            self.assertEqual(solve.call_args.args[1]["board"], cards)
            self.assertEqual(solve.call_args.args[3],
                             ["--dcfr", "--rounds", "64", "--checkpoints", "32",
                              "--target-half-pct", "0.03"])
            self.assertEqual(solve.call_args.kwargs["timeout"], 20)
            self.assertEqual(worker.call_args.kwargs["script"], script)
            self.assertEqual(worker.call_args.kwargs["process_env"]["W2_MODE"], "new")
            self.assertEqual(os.environ["W2_MODE"], "outside")
            self.assertEqual(checked, [({"page": []}, "manifest")])
            validate.assert_called_once()
            self.assertEqual((job.query_s, job.tts_s), (1, 4))

    def test_variant_reader_does_not_reconfigure_baseline(self):
        import reader
        from w3_discount import ALGORITHM

        variant = tts_run.archive_reader(ALGORITHM)
        self.assertIsNot(variant, reader.metadata)
        self.assertEqual(variant.__globals__["DCFR"], ALGORITHM)
        self.assertEqual(reader.DCFR, DCFR)


if __name__ == "__main__":
    unittest.main()
