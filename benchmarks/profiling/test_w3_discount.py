"""CPU-only evidence for the two gamma=3 PTX edits and a synthetic archive fixture."""

from hashlib import sha256
from io import BytesIO
from struct import pack, unpack
from unittest.mock import patch
import json
import math
import unittest

import w3_discount as variant
import discount
import game
from audit import bank_sizes


KERNELS = game.HERE / "kernels"
RATIO = b"div.rn.f32 %f14,%f14,%f0;"
SQUARE = b"mul.rn.f32 %f14,%f14,%f14;"
EXTRA = b"\n mov.f32 %f16,%f14;"
CUBE = b"\n mul.rn.f32 %f14,%f14,%f16;"


def f32(x):
    return unpack("f", pack("f", x))[0]


def average(code, values):
    """Evaluate the FP32 instructions touching the average factor on CPU."""
    block = code.split(b"sub.rn.f32 %f14,%f0,0f3f800000;", 1)[1].split(b".reg .pred %nonneg;", 1)[0]
    avg = 0.0
    mul = {SQUARE.strip(): "f14", CUBE.strip(): "f16"}
    for t, term in enumerate(values, 1):
        regs = {"f14": f32(t - 1)}
        for instruction in block.splitlines():
            instruction = instruction.strip()
            if not instruction:
                continue
            if instruction == RATIO:
                regs["f14"] = f32(regs["f14"] / t)
            elif instruction == EXTRA.strip():
                regs["f16"] = regs["f14"]
            else:
                regs["f14"] = f32(regs["f14"] * regs[mul[instruction]])
        avg = f32(f32(avg * regs["f14"]) + term)
    return avg


def archive(label, rounds=600, delay=0):
    state = dict(
        format=game.VERSION, board=["Qs", "9s", "4h"], pot=2000, stack=100,
        minBet=100, ranges=[{"2c3c": 1.0}, {"5c6c": 1.0}],
        streetMenus={s: [{"bet": "jam", "raise": "jam"}] * 2 for s in game.STREETS},
    )
    g = game.Game(state)
    tree = game.Tree(g)
    tree.layouts(g.masks, g.cards)
    banks = [bytes(4*n) for n in bank_sizes(tree)]
    spec = json.dumps(state)
    summary = dict(
        algorithm=label, schedule=dict(delay=delay), inputSha256=sha256(spec.encode()).hexdigest(),
        gpu=dict(nodes=tree.nodes, rounds=rounds), publicNodes=tree.nodes,
        handCounts=g.widths, fp32TableBytes=tree.state, memory=dict(resident_samples=1),
        policyValidated=True, quality="not-evaluated", contextVerified=True,
    )
    manifest = json.dumps(dict(format=game.FORMAT, outcome="complete", input=spec,
                               banks=[sha256(b).hexdigest() for b in banks],
                               summary=summary)).encode()
    digest = sha256(manifest)
    raw = b"".join(banks) + manifest + digest.digest() + pack("<Q", len(manifest)) + game.MAGIC
    return BytesIO(raw), digest.hexdigest()


class Discount(unittest.TestCase):
    def test_two_edits_and_numeric_reference(self):
        changed = []
        for p in sorted(KERNELS.glob("*.ptx")):
            with self.subTest(module=p.name):
                baseline = discount.image(p)
                got = variant.image(p)
                self.assertEqual(variant.image(p), got)
                if baseline == got:
                    continue
                changed.append(p.stem)
                self.assertEqual(got.count(EXTRA), 1)
                self.assertEqual(got.count(CUBE), 1)
                self.assertEqual(got.replace(EXTRA, b"").replace(CUBE, b""), baseline)
                for terms in ([0.25], [1, 0, 0], [0.5, 1, 0, 0.25] * 8):
                    n = len(terms)
                    for gamma, code in [(2, baseline), (3, got)]:
                        expected = math.fsum(v * (i / n)**gamma for i, v in enumerate(terms, 1))
                        self.assertTrue(math.isclose(average(code, terms), expected, rel_tol=2e-6))
        self.assertEqual(changed, ["packed", "resident-river-cfr-plus"])

    def test_isolated_worker_hook(self):
        p = KERNELS / "packed.ptx"
        expected = variant.image(p)
        with patch.object(discount, "image", variant.image):
            # training.Engine imports this name locally in its DCFR branch.
            from discount import image

            self.assertEqual(image(p), expected)

    def test_rejects_drift_in_eligible_image(self):
        p = KERNELS / "packed.ptx"
        source = discount.image(p)
        for corrupted in (source + b"\n// drift", source + SQUARE, source.replace(RATIO, b"")):
            with self.subTest(), patch.object(variant, "_baseline_image", return_value=corrupted):
                with self.assertRaises(ValueError):
                    variant.image(p)


if __name__ == "__main__":
    unittest.main()
