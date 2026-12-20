"""Offline W2 checks. The optional V01 fixture uses public metadata only."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import verify_wide as wide

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = Path(os.environ.get("RIVERLINE_EVIDENCE_ROOT", ROOT / "target")) / "v01-wide-32"


def put(path, data):
    path.write_bytes((json.dumps(data, indent=2) + "\n").encode())


class Contract(unittest.TestCase):
    def test_frozen_input(self):
        raw = wide.expected_input()
        self.assertEqual(sha256(raw).hexdigest(),
                         "15c2931cb7fdecc143ad19c45ffe5f760b2caaa42e829fe8cccbf7fbff3c7835")
        data = json.loads(raw)
        self.assertEqual(data["board"], ["Qs", "9s", "4h"])
        self.assertEqual(list(map(len, data["ranges"])), [671, 451])

    def test_pair_order_and_slowdown(self):
        result = wide.paired([8, 6, 11, 10])
        self.assertEqual(result["old_s"], 9)
        self.assertEqual(result["new_s"], 8.5)
        self.assertAlmostEqual(result["reduction_pct"], 100 / 18)
        self.assertAlmostEqual(result["pair_pct"][0], 25)
        self.assertAlmostEqual(result["pair_pct"][1], -10)


@unittest.skipUnless((OLD / "summary.json").exists(), "optional local V01 metadata")
class Batch(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "target/W2-QA"
        scratch.mkdir(parents=True, exist_ok=True)
        tmp = TemporaryDirectory(dir=scratch)
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        # Simulate the new metadata layout in a disposable copy. These old EVs
        # and timings are test data only, never measurements of the new board.
        for file in [*OLD.glob("*.json"), *OLD.glob("*/*.json"), *OLD.glob("*/residency.csv.gz")]:
            dest = self.path / file.relative_to(OLD)
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(file, dest)
        plan = self.path / "plan.json"
        data = json.loads(plan.read_bytes())
        data["board"] = ["Qs", "9s", "4h"]
        data["harness"]["compare.py"] = wide.COMPARE
        put(plan, data)
        raw = wide.expected_input()
        for name in ("A1", "B1", "B2", "A2"):
            d = self.path / name
            (d / "input.json").write_bytes(raw)
            p, r, s, banks, a = [
                json.loads((d / (k + ".json")).read_bytes())
                for k in ("preflight", "receipt", "status", "bank-digests", "audit")
            ]
            s["board"] = data["board"]
            for obj in (p, r, s, banks):
                obj["inputSha256"] = sha256(raw).hexdigest()
            # Rebuild a test-only manifest according to the worker ABI.
            summary = r.copy()
            for key in ("ok", "protocol", "totalSeconds", "manifestSha256"):
                del summary[key]
            manifest = dict(format="riverline-resident-policy/1", outcome="complete",
                            input=raw.decode(), banks=banks["banks"], summary=summary)
            blob = json.dumps(manifest, separators=(",", ":")).encode()
            for obj in (r, s, banks):
                obj["manifestSha256"] = sha256(blob).hexdigest()
            banks["bytes"] = s["archiveBytes"] = a["archive_bytes"] = r["fp32TableBytes"] // 2 + len(blob) + 48
            for k, obj in zip(("preflight", "receipt", "status", "bank-digests", "audit"),
                              (p, r, s, banks, a), strict=True):
                put(d / (k + ".json"), obj)

    def test_old_board_rejected(self):
        with self.assertRaisesRegex(ValueError, "board"):
            wide.verify(OLD)

    def test_no_rlp_and_private_identifiers(self):
        self.assertFalse(list(self.path.rglob("*.rlp")))
        result = wide.verify(self.path)
        self.assertEqual(list(result["runs"]), ["A1", "B1", "B2", "A2"])
        self.assertAlmostEqual(result["paired"]["train_s"]["reduction_pct"], 8.01, places=2)
        uuid = json.loads((self.path / "A1/receipt.json").read_bytes())["device"]["uuid"]
        self.assertNotIn(uuid, json.dumps(result))

    def test_corrupt_records(self):
        for file, keys, value in [
            ("plan", ["showdown"], "0" * 64),
            ("A1/input", ["ranges", 0, "7s9d"], 0.5),
            ("B1/timeline", ["graph", "entries", "showdown", 1], 889055),
            ("B1/timeline", ["graph", "nodes_per_round"], 6111),
            ("B2/receipt", ["schedule", "curve", 0, "rounds"], 15),
            ("B2/bank-digests", ["banks", 5], "a" * 64),
            ("A2/audit", ["bb_br"], 32.0),
            ("A2/audit", ["half_pct"], float("nan")),
            ("A2/timeline", ["frames", 1, 3], 0),
            ("A2/status", ["end_to_end_s"], 0.01),
            ("summary", [2, "backend"], "tile"),
        ]:
            with self.subTest(file=file, keys=keys):
                path = self.path / (file + ".json")
                original = path.read_bytes()
                data = target = json.loads(original)
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                put(path, data)
                with self.assertRaises(ValueError):
                    wide.verify(self.path)
                path.write_bytes(original)

    def test_errors_redacted(self):
        path = self.path / "B1/receipt.json"
        data = json.loads(path.read_bytes())
        data["device"]["uuid"] = "DO_NOT_PRINT"
        put(path, data)
        result = subprocess.run([sys.executable, "-B", str(HERE / "verify_wide.py"), str(self.path)],
                                capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(b"DO_NOT_PRINT", result.stderr + result.stdout)


if __name__ == "__main__":
    unittest.main()
