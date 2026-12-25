"""A tiny actual native river witness; no product launch or large solver run."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unittest


FRAME = b"""riverline-flop-capacity/1
Jh,9d,2d,3c,4d
200
900
1
AdKc:0.5,AdKs:0.5,7h7d:0.7
AdKc:0.3,AdKs:0.3,AcQc:0.9,AsQs:0.9,9hTd:1
-
-
2/3300,7500/5000/@1:20000x/@2:jam
"""
FIELDS = re.compile(r"(\w+)=(\[[^\]]*\]|\S+)")


@unittest.skipUnless(os.environ.get("COMPACT_STUDY_EXE"), "requires native binary")
class NativeCadence(unittest.TestCase):
    def setUp(self):
        self.exe = Path(os.environ["COMPACT_STUDY_EXE"]).resolve()
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.runs = 0

    def run_native(self, rounds, target, interval, profile=(), time_ms=0):
        self.runs += 1
        dest = self.folder / str(self.runs)
        dest.mkdir()
        stdout = subprocess.check_output(
            [self.exe, "study-v2", "16", "1", str(rounds), "256", "full",
             str(time_ms), str(target), str(interval), "0", *profile],
            cwd=dest, input=FRAME, stderr=subprocess.STDOUT, timeout=20,
        ).decode("ascii")
        stats, checks = {}, []
        for line in stdout.splitlines():
            fields = dict(FIELDS.findall(line))
            stats.update(fields)
            if "checked" in fields:
                checks.append(int(fields["checked"]))
        self.assertEqual(int(stats["final_checked_round"]), int(stats["rounds"]))
        self.assertEqual(int(stats["quality_checks"]),
                         len(checks) + (stats["final_quality_reused"] == "false"))
        return stats, checks, hashlib.sha256((dest / "policy.f32").read_bytes()).hexdigest()

    def test_same_rounds_same_frozen_bytes_and_final_quality(self):
        baseline, b_checks, digest = self.run_native(30, 0, 10)
        fixed, f_checks, d_fixed = self.run_native(30, 1e-9, 1)
        adaptive, a_checks, d_adaptive = self.run_native(30, 1e-9, 3,
                                                       ("adaptive-v1", "10"))
        self.assertEqual(b_checks, [])
        self.assertEqual(baseline["quality_checks"], "1")
        self.assertEqual(f_checks, list(range(1, 31)))
        self.assertEqual(a_checks[0], 1)
        self.assertEqual(a_checks[-1], 30)
        self.assertLess(len(a_checks), len(f_checks))
        self.assertLessEqual(max(b-a for a,b in zip(a_checks, a_checks[1:])), 10)
        for receipt in (baseline, fixed, adaptive):
            self.assertEqual(receipt["rounds"], "30")
            self.assertEqual(receipt["stop"], "rounds")
            self.assertEqual(receipt["target_met"], "false")
            self.assertEqual(receipt["ev"], baseline["ev"])
            self.assertEqual(receipt["br"], baseline["br"])
            self.assertEqual(receipt["half_cbb"], baseline["half_cbb"])
        self.assertGreater(float(adaptive["half_cbb"]), 1e-9)
        self.assertEqual(digest, d_fixed)
        self.assertEqual(digest, d_adaptive)
        print(f"fixed-round fingerprint={digest} final_ev={baseline['ev']} "
              f"final_br={baseline['br']} half={baseline['half_cbb']} "
              f"no_target_checks={baseline['quality_checks']} "
              f"fixed_checks={len(f_checks)} adaptive_checks={a_checks}")
        # A permissive real target is actually satisfied after the initial evaluation.
        early, e_checks, d_early = self.run_native(30, 1000000, 3,
                                                  ("adaptive-v1", "10"))
        one, _, d_one = self.run_native(1, 0, 10)
        self.assertEqual(e_checks, [1])
        self.assertEqual((early["stop"], early["target_met"]), ("target", "true"))
        self.assertEqual((early["ev"], early["br"]), (one["ev"], one["br"]))
        self.assertEqual(d_early, d_one)
        print(f"target-stop round={early['rounds']} actual_half={early['half_cbb']}")

    def test_time_budget_final_state_is_evaluated(self):
        budgeted, checks, digest = self.run_native(1000, 1e-9, 10,
                                                   ("adaptive-v1", "50"), time_ms=1)
        done = int(budgeted["rounds"])
        self.assertGreaterEqual(done, 1)
        self.assertLessEqual(done, 1000)
        if done < 1000:
            self.assertEqual(budgeted["stop"], "time")
            self.assertGreaterEqual(float(budgeted["train_s"]), 0.000999)
        else:
            # A sufficiently fast host could finish the cap first.
            self.assertIn(budgeted["stop"], ("time", "rounds"))
        plain, _, d_plain = self.run_native(done, 0, 10)
        self.assertEqual(digest, d_plain)
        self.assertEqual((budgeted["ev"], budgeted["br"]), (plain["ev"], plain["br"]))
        self.assertEqual(budgeted["target_met"], "false")
        print(f"budget=1ms stop={budgeted['stop']} rounds={done} "
              f"train_s={budgeted['train_s']} checked={checks} "
              f"final_checked_round={budgeted['final_checked_round']}")

    def test_profile_is_explicit_and_bounds_fail_closed(self):
        probe = subprocess.check_output([self.exe, "--describe-cadence"]).decode("ascii")
        self.assertIn("adaptive-v1", probe)
        for target, profile in [(0, ("adaptive-v1", "50")), (1, ("adaptive-v1", "9")),
                                (1, ("unknown", "50"))]:
            result = subprocess.run(
                [self.exe, "study-v2", "16", "1", "0", "256", "full",
                 "0", str(target), "10", "0", *profile],
                input=FRAME, cwd=self.folder, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=10,
            )
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertFalse((self.folder / "topology.tsv").exists())


if __name__ == "__main__":
    unittest.main()
