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
    def test_current_streets(self):
        from . import analysis, decoded, reports
        folder = Path(self.enterContext(TemporaryDirectory()))
        pinfile, cancel = folder / "pin", folder / "stop"
        cmd = [sys.executable, "-B", "-m", "study.candidate"]
        base = [os.environ["COMPACT_STUDY_EXE"], pinfile, "--request-id", "direct"]
        pin = json.loads(subprocess.check_output([*cmd, "seal", *base]))["pin"]
        for n in (4, 5):
            lines = FRAME.splitlines()
            lines[:2] = [b"riverline-current/2", b"Jh,9d,2d,3c" + (b",4d" if n == 5 else b"")]
            lines[7:] = [b"2/3300,7500/5000/@1:20000x/@2:jam"] + [b"0/-/-/-/-"]*(5-n)
            frozen = set()
            for mode in ("compact", "standard", "full", "cancel", "check"):
                output = folder / f"{n}-{mode}.rls"
                args = [*cmd, "run", *base, "--pin", pin, "--output", output,
                        "--cancel-file", cancel, "--rounds", "10", "--threads", "2"]
                if mode in ("standard", "full"):
                    args.extend(["--mode", mode])
                if mode == "standard":
                    args.append("--audit")
                if mode == "check":
                    lines[7] = b"0/-/-/-/-"
                with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                    proc.stdin.write(b"\n".join(lines)+b"\n")
                    proc.stdin.close()
                    for line in proc.stdout:
                        event = json.loads(line)
                        if event["stage"] == "planning" and mode == "cancel":
                            cancel.touch()
                    proc.wait()
                if mode == "cancel":
                    self.assertEqual(event["stage"], "cancelled")
                    self.assertFalse(output.exists())
                    cancel.unlink()
                    continue
                self.assertEqual(event["stage"], "saved", event)
                receipt = event["result"]
                if mode != "check":
                    frozen.add(receipt["provenance"]["policySha256"])
                with open_study(output, receipt["manifestSha256"]) as db:
                    self.assertTrue(db.verify())
                    actual = decoded.quality(db)["br"]
                    self.assertEqual(receipt["audited"], mode == "standard")
                    if receipt["audited"]:
                        self.assertEqual(actual, receipt["quality"]["source"]["br"])
                    else:
                        self.assertIsNone(receipt["quality"])
                        for host, native in zip(actual, receipt["provenance"]["brCbb"], strict=True):
                            self.assertAlmostEqual(host*100, native, delta=.005)
                    self.assertEqual(len(db.summary([])["board"]), n)
                    self.assertEqual(db.meta["provenance"]["prefix"], [])
                    result = analysis.contributions(db, [], 0, "AdKc")
                    self.assertAlmostEqual(result["nodeEv"], result["totalEv"], delta=.00001)
                    if n == 4:
                        self.assertEqual(len(reports.chance(db, [0, 0])["cards"]), 48)
                        self.assertTrue(any(r["blocked"] for r in
                                            reports.range_report(db, [0, 0, "Ad"], 0)["rows"]))
            self.assertEqual(len(frozen), 1)

    def test_default_and_audit_are_equivalent(self):
        from . import decoded
        folder = Path(self.enterContext(TemporaryDirectory()))
        common = [os.environ["COMPACT_STUDY_EXE"], folder/"pin", "--request-id", "fast"]
        cli_args = [sys.executable, "-B", "-m", "study.candidate"]
        pin = json.loads(subprocess.check_output([*cli_args, "seal", *common]))["pin"]
        for mode in ("full", "compact", "standard"):
            outputs = []
            for audit in (False, True):
                path = folder/f"{mode}-{audit}.rls"
                cmd = [*cli_args, "run", *common, "--pin", pin, "--rounds", "5",
                       "--mode", mode, "--threads", "2", "--output", path]
                if audit:
                    cmd.append("--audit")
                rows = subprocess.check_output(cmd, input=FRAME).splitlines()
                events = list(map(json.loads, rows))
                receipt = events[-1]["result"]
                self.assertEqual(receipt["audited"], audit)
                self.assertEqual(receipt["quality"] is not None, audit)
                self.assertEqual(receipt["maxRootErrorCbb"] is not None, audit)
                self.assertEqual(any("physical_ev" in e.get("data", {}) for e in events), audit)
                for stage in ("verify", "replay"):
                    self.assertEqual(any(e["stage"] == stage for e in events), audit)
                with open_study(path, receipt["manifestSha256"]) as db:
                    self.assertEqual(db.meta["provenance"], receipt["provenance"])
                    self.assertTrue(db.verify())
                    result = decoded.quality(db)
                    if not audit and mode == "full":
                        self.assertEqual(receipt["encodingQuality"]["brBb"], result["br"])
                    outputs.append((receipt["provenance"]["policySha256"], result,
                                    {key: value[2] for key, value in db._blocks.index.items()}))
            self.assertEqual(*outputs)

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
                event = run("--audit", "--bits", bits, *flags)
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
