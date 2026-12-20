"""Lightweight tests for the W3 time-to-solution gate."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from verify_tts import (
    ACTIONS, BOARD, POINTS, expected_input, first_hit, quality, query, schedule, timing, verify,
)


def point(rounds, pct):
    # Pick the percentage produced by the worker's actual floating expression.
    br = pct / 2.5
    return dict(rounds=rounds, bb_ev=0, sb_ev=0, bb_br=br, sb_br=0,
                half_pct=br * 5000 / 2000)


def query_fixture():
    manifest = sha256(b"test").hexdigest()
    inputs = json.loads(expected_input())
    rows = []
    for index, hand in enumerate(sorted(inputs["ranges"][0], key=hand_order)[:100]):
        mass = sum(not (set(cards(v)) & set(cards(hand))) for v in inputs["ranges"][1])
        rows.append(dict(index=index, combo=hand, reach=1, compatibleMass=mass,
                         strategy=[0.25, 0.25, 0.5]))
    return manifest, dict(ok=True, protocol="riverline-cuda-worker/1",
                          manifestSha256=manifest,
                          page=dict(path=[], board=BOARD, counts=[671, 451],
                                    absoluteReach=1, kind="decision", actor=0,
                                    actions=deepcopy(ACTIONS), rows=rows))


def cards(combo):
    return combo[:2], combo[2:]


def hand_order(combo):
    def order(card):
        return "23456789TJQKA".index(card[0]), "cdhs".index(card[1])
    return tuple(map(order, cards(combo)))


class Checkpoints(unittest.TestCase):
    def test_hit_and_upper_bound(self):
        self.assertEqual(first_hit([point(64, 0.15), point(96, 0.1)],
                                   0.1, "gpu-checkpoint-target"), 96)
        self.assertIsNone(first_hit([point(n, 0.2) for n in POINTS],
                                    0.1, "iteration-limit"))
        curve = [point(n, 0.2) for n in POINTS]
        curve[-1] = point(768, 0.08)
        self.assertEqual(first_hit(curve, 0.1, "gpu-checkpoint-target"), 768)

    def test_bad_stop_or_forged_hit(self):
        for curve, reason in [
            ([point(64, 0.08), point(96, 0.07)], "gpu-checkpoint-target"),
            ([point(64, 0.12), point(128, 0.08)], "gpu-checkpoint-target"),
            ([point(64, 0.12)], "iteration-limit"),
            ([dict(point(64, 0.12), half_pct=0.08)], "gpu-checkpoint-target"),
            ([point(64, float("inf"))], "gpu-checkpoint-target"),
        ]:
            with self.subTest(curve=curve), self.assertRaises(ValueError):
                first_hit(curve, 0.1, reason)

    def test_independent_fp64_miss(self):
        gpu, fp64 = point(64, 0.0999), point(64, 0.1001)
        delta = abs(fp64["bb_br"] - gpu["bb_br"])
        fp64.update(threads=4, zero_sum=0, gpu_max_delta=delta)
        self.assertGreater(quality(fp64, gpu), 0.1)


class FirstQuery(unittest.TestCase):
    def test_real_response_schema_and_tampering(self):
        manifest, root = query_fixture()
        self.assertEqual(query(root, manifest, expected_input()), 100)
        for key, row_key, value in [
            ("manifestSha256", None, "bad"),
            ("ok", None, False),
            ("rows", "strategy", [0.8, 0.3, 0.2]),
            ("rows", "compatibleMass", 1),
            ("rows", "combo", "AsAd"),
        ]:
            fake = deepcopy(root)
            if row_key is None:
                fake[key] = value
            else:
                fake["page"][key][1][row_key] = value
            with self.subTest(key=key, row_key=row_key), self.assertRaises(ValueError):
                query(fake, manifest, expected_input())


class Timing(unittest.TestCase):
    def test_outer_wall(self):
        tts = dict(solve_s=22.0, query_s=0.4, tts_s=22.5)
        status = dict(end_to_end_s=22.0, worker_s=16.0, preflight_s=0.6)
        audit = dict(audit_s=5)
        self.assertEqual(timing(tts, status, audit), 22.5)
        for edit in (dict(tts_s=22.3), dict(query_s=0), dict(solve_s=20),
                     dict(tts_s=float("nan"))):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                timing(tts | edit, status, audit)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(os.environ.get("RIVERLINE_EVIDENCE_ROOT", ROOT / "target")) / "w2-board/A1"


@unittest.skipUnless((FIXTURE / "residency.csv.gz").exists(), "optional W2 metadata")
class EndToEnd(unittest.TestCase):
    def test_sealed_metadata_and_misreported_pass(self):
        scratch = ROOT / "target/W3-QA"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as directory:
            folder = Path(directory)
            keys = ("preflight", "receipt", "status", "audit", "bank-digests",
                    "timeline")
            p, r, s, a, banks, t = [
                json.loads((FIXTURE / (k + ".json")).read_bytes()) for k in keys
            ]
            raw = expected_input()
            (folder / "input.json").write_bytes(raw)
            shutil.copyfile(FIXTURE / "residency.csv.gz", folder / "residency.csv.gz")

            # Exercise the complete verifier with simulated 64-round metadata.
            # W2 measurements and bank hashes serve only as format fixtures.
            r["gpu"].update(point(64, 0.08))
            r.update(stopReason="gpu-checkpoint-target", schedule=dict(
                delay=0, targetHalfPct=0.1, limit=768, checkpoints=POINTS,
                curve=[r["gpu"]],
            ))
            s.update(iterations=64, stop=r["stopReason"], schedule=schedule(768, POINTS[:-1], 0.1),
                     sameTreeHalfPct=r["gpu"]["half_pct"])
            a.update(point(64, 0.08))
            del a["rounds"]
            a.update(zero_sum=0.0, gpu_max_delta=0.0)
            t["frames"] = [[i, 2, 0.001, 0.0009, 0, 0] for i in range(32)]
            t["evaluation"] = [[32, 64]]
            t["calls"].update(wait=32, evaluation=1, submit=64)
            t["graph"]["graph_launches"] = 64
            summary = {k: v for k, v in r.items() if k not in
                       ("protocol", "ok", "manifestSha256", "totalSeconds")}
            manifest = json.dumps(dict(format="riverline-resident-policy/1",
                                       outcome="complete", input=raw.decode(),
                                       banks=banks["banks"], summary=summary),
                                  separators=(",", ":")).encode()
            anchor = sha256(manifest).hexdigest()
            r["manifestSha256"] = s["manifestSha256"] = banks["manifestSha256"] = anchor
            s["archiveBytes"] = a["archive_bytes"] = banks["bytes"] = (
                r["fp32TableBytes"] // 2 + len(manifest) + 48
            )
            _, root = query_fixture()
            root["manifestSha256"] = anchor
            tts = dict(target_pct=0.1, solve_s=s["end_to_end_s"], query_s=0.1,
                       tts_s=s["end_to_end_s"] + 0.2, passed=True)
            for name, record in zip([*keys, "root", "tts"], [p, r, s, a, banks, t, root, tts]):
                (folder / (name + ".json")).write_text(json.dumps(record), encoding="utf8")
            result = verify(folder)
            self.assertTrue(result["passed"])
            self.assertEqual(result["first_hit"], 64)
            self.assertNotIn(r["device"]["uuid"], json.dumps(result))
            tts["passed"] = False
            (folder / "tts.json").write_text(json.dumps(tts), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "reported acceptance"):
                verify(folder)


if __name__ == "__main__":
    unittest.main()
