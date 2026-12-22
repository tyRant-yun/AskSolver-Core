"""Synthetic shared fixture. Set COMPACT_STUDY_EXE to exercise the Windows worker."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from . import candidate as cli, compact
from .inspection import inspect
from .store import open_study

# Forced first check, two distinct raise depths including an all-in, symmetry,
# an overlapping combo and zero reach on some physical boards.
FRAME = b"""riverline-flop-capacity/1
Jh,9d,2d
200
900
1
AdKc:0.5,AdKs:0.5,7h7d:0.7
AdKc:0.3,AdKs:0.3,AcQc:0.9,AsQs:0.9,9hTd:1
2/-/5000/@1:20000x/@2:jam
0/3300/-/-/-
0/-/5000/-/-
"""


class Contract(unittest.TestCase):
    def test_no_auto_jam_or_depth_loss(self):
        _, tree = compact.geometry(FRAME)
        node = tree.trunk[0]
        for actions, follow in [([0], 0), ([0, 100], 1), ([-2, -1, 200], 2),
                                ([-2, -1, 900], 2), ([-2, -1], 1)]:
            self.assertEqual([k for k, _ in node.edges], actions)
            node = tree.trunk[node.edges[follow][1]]
        self.assertEqual(node.kind, "c")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad"
            path.write_bytes(b"d 0 200 1\n")
            with self.assertRaisesRegex(ValueError, "topology"):
                compact.witness(tree, path)

    def test_equal_short_and_depletion(self):
        _, tree = compact.geometry(FRAME)
        n = dict(banks=1, workspace=100, replay=100, budget=10**10, bound="ram")
        checks = cli.capacity(tree, n, 10**10, 10**10)["checks"]
        m, d, a = [checks[k]["required"] for k in ("memory", "disk", "archive")]
        for mem, disk, cap, ok in [(m,d,a,True), (m-1,d,a,False),
                                   (m,d-1,a,False), (m,d,a-1,False)]:
            plan = cli.capacity(tree, dict(n, budget=mem), disk, cap)
            self.assertEqual(plan["canComplete"], ok)
        cli.recheck(plan, m, d, "train")
        for mem, disk in [(m-1,d), (m,d-1)]:
            with self.assertRaises(cli.Failure):
                cli.recheck(plan, mem, disk, "train")
        with self.assertRaises(cli.Failure):
            cli.recheck(plan, 0, d, "save")


@unittest.skipUnless(os.environ.get("COMPACT_STUDY_EXE"), "requires pinned Windows build")
class Delivery(unittest.TestCase):
    def test_export_reopen_abort_and_pin(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pinfile = folder / "pin.json"
            output = folder / "test.rls"
            cancel = folder / "cancel"
            cmd = [sys.executable, "-B", "-m", "study.candidate"]

            def args(op):
                return [*cmd, op, os.environ["COMPACT_STUDY_EXE"], pinfile,
                        "--request-id", "test", "--output", output, "--rounds", "6",
                        "--cancel-file", cancel]

            pin = json.loads(subprocess.check_output(args("seal")))["pin"]

            def run(*extra, interrupt=None):
                cancel.unlink(missing_ok=True)
                with subprocess.Popen([*args("run"), "--pin", pin, *extra],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                    proc.stdin.write(FRAME)
                    proc.stdin.close()
                    for line in proc.stdout:
                        event = json.loads(line)
                        if event["stage"] == interrupt:
                            cancel.touch()
                    proc.wait()
                self.assertEqual(event["stage"] == "saved", proc.returncode == 0)
                self.assertTrue(set(folder.iterdir()) <= {output, cancel, pinfile})
                return event

            self.assertEqual(run("--archive-bytes", "1")["code"], "archive")
            self.assertEqual(run("--pin", "0"*64)["code"], "manifest-pin")
            for stage in ("iteration", "write"):
                self.assertEqual(run(interrupt=stage)["code"], "cancelled")
                self.assertFalse(output.exists())
            for bits, flags, reason in [
                    ("8", ["--target", "10000", "--interval", "1"], "target"),
                    ("32", ["--time-ms", "1", "--symmetry", "full"], "time"),
                    ("16", [], "rounds")]:
                event = run("--bits", bits, *flags)
                self.assertEqual(event["stage"], "saved", event)
                result = event["result"]
                self.assertEqual(result["provenance"]["stop"], reason)
                self.assertLessEqual(result["maxRootErrorCbb"], .005)
                digest = result["manifestSha256"]
                with open_study(output, digest) as db:
                    self.assertTrue(db.verify())
                    self.assertEqual(inspect(db, [0,1,2,2], 0)["stackBb"], [7., 0.])
                    self.assertEqual(db.summary([0,1,2,2,1,"2c","2s"])["kind"], "terminal")
                    self.assertEqual(inspect(db, [0,0,"Ad"], 0)["rows"][-1]["status"], "blocked")
                    # All live cards in seat zero are blocked or collide here.
                    zero = inspect(db, [0,0,"Ad",0,0,"7h"], 1)
                    self.assertFalse(zero["reachable"])
                    self.assertIsNone(zero["frequencies"])
                    self.assertTrue(all(row["conditionalShare"] is None for row in zero["rows"]))
                    self.assertEqual(inspect(db, [0], 0)["stepProbability"], 1.)
                    with self.assertRaises(ValueError):
                        inspect(db, [0,0,"Ad",0,0,"Ad"])
                if bits != "16":
                    output.unlink()
            self.assertEqual(run()["code"], "already-exists")
            with output.open("r+b") as fp:
                fp.seek(9)
                b = fp.read(1)
                fp.seek(9)
                fp.write(bytes([b[0] ^ 1]))
            with open_study(output, digest) as db:
                with self.assertRaises(ValueError):
                    db.verify()
