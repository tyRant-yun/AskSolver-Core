"""One portable end-to-end contract check, including the isolated consumer."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


class Delivery(unittest.TestCase):
    def test_export_solve_and_compare_offline(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder)
            viewer = dest / "viewer.pyz"
            subprocess.run([sys.executable, "-B", "tools/study/pack.py", viewer],
                           cwd=ROOT, check=True, stdout=subprocess.PIPE)

            def build(name, *extras):
                path = dest / name
                raw = subprocess.check_output([
                    sys.executable, "-B", "-m", "study.build", path,
                    "--spec", "study/examples/river.json",
                    "--prefix", '[0,0,"9s",0,0,"4c"]', "--train", "100", *extras
                ], cwd=ROOT)
                receipt = json.loads(raw)
                return (path, receipt["manifestSha256"]), receipt["quality"]

            def read(archive, *args):
                return json.loads(subprocess.check_output([
                    sys.executable, "-I", "-S", "-B", viewer, *archive, *args
                ], cwd=dest))

            ref, _ = build("base.rls")
            adjusted, info = build("response.rls", "--mode", "response", "--rounds", "1",
                                   "--locks", "study/examples/overfold.json")
            self.assertTrue(read(adjusted, "verify")["verified"])
            diff = read(ref, "compare", "--path", "[1]", "--other", *adjusted)
            target = info["solution"]["targets"][0]
            self.assertAlmostEqual(target["onReference"], diff["before"]["frequencies"][0] + .10)
            self.assertAlmostEqual(target["achieved"], diff["after"]["frequencies"][0])
            self.assertAlmostEqual(info["solution"]["responseComparison"]["afterBb"] + 10,
                                   read(adjusted, "node")["ev"][0])
            weighted = read(ref, "aggregate", "--path", "[1]", "--weight", "2",
                            "--sample", *adjusted, "[1]", "1")
            a, b = diff["before"], diff["after"]
            wa, wb = 2 * a["absoluteReach"], b["absoluteReach"]
            expected = (wa * a["ev"][0] + wb * b["ev"][0]) / (wa + wb)
            self.assertAlmostEqual(weighted["ev"][0], expected)


if __name__ == "__main__":
    unittest.main()
