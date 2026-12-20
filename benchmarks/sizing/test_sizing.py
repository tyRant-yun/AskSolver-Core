"""Offline invariants and optional physical-card, archive and action-mask checks."""

import itertools
import os
from pathlib import Path
import tempfile
import unittest

from menus import (
    ALL,
    B,
    D,
    DEV,
    HOLDOUT,
    INDEX,
    SEATS,
    SOURCE,
    W,
    W0,
    WORKER,
    build_input,
    eligible,
    key,
    profile,
    read,
    real_spot,
    write,
)
from cases import FIXED, G, P, unpack
from selection import COSTS, choose
from values import Bounds, ZERO, advantage, total_loss, value
from game import Game, Tree
from runner import Rejected, env, worker

env()


def tiny():
    x = read(WORKER / "small.json")
    return {k: v for k, v in x.items() if k not in ("format", "streetMenus")}


def synthetic():
    """Known monotone menu costs. Large bets and the last raise have zero value here."""
    rows = []
    for s in SEATS:
        for m in ALL:
            losses = [
                sum((0.005 if k == 75 else 0.001) for k in b if k not in x)
                + (0.009 if 60 not in y else 0.0)
                for (b, _), (x, y) in zip(D, m)
            ]
            d = sum(losses)
            rows.append(
                dict(
                    seat=s,
                    menu=key(m),
                    br_bb=2 - d,
                    frozen_loss_bb=d,
                    **dict(zip(COSTS[1:], losses)),
                )
            )
    return rows


class Rules(unittest.TestCase):
    def test_alphabet(self):
        self.assertEqual((len(INDEX), sum(map(eligible, ALL)), ALL[-1]), (1701, 432, W))
        for pair in FIXED.values():
            self.assertEqual(unpack(profile(*pair)), pair)
        self.assertNotIn(DEV, HOLDOUT)
        self.assertEqual(len(set(HOLDOUT)), 6)

    def test_raw_preflop_input_preserves_weights(self):
        from ranges import CLASSES, cbb, expand

        board = ["As", "7h", "2c"]
        self.assertEqual(len(CLASSES), 169)
        self.assertEqual(cbb("19.75"), 1975)
        for x in ("NaN", "Infinity", "0", "-0.1", "0.009", "not a number"):
            with self.assertRaises(ValueError):
                cbb(x)
        weights, info = expand({"AA": 0.25, "AKs": 0.2, "AKo": 1}, board)
        self.assertEqual(info["positiveBefore"], 22)
        self.assertEqual(info["positiveAfter"], 15)
        self.assertEqual(weights["KdAd"], 0.2)
        self.assertTrue(all("As" not in h for h in weights))
        x, i = expand({"AsKc": 0.1, "KdAc": 0.25}, board)
        self.assertEqual(x, {"KdAc": 0.25})
        self.assertEqual(i["blocked"], 1)
        for bad in (
            {"KAo": 0.5},
            {"AAs": 1},
            {"KdAc": 0.1, "AcKd": 0.2},
            {"AKs": 10},
            {"AA": 1, "AcKd": 0.5},
            {"AsAd": 0.5},
        ):
            with self.assertRaises(ValueError):
                expand(bad, board)

    def test_merged_jams_have_no_second_raise(self):
        old = Game(build_input(tiny(), profile(W0, W0)))
        new = Game(build_input(tiny(), profile(W, W)))
        self.assertEqual(new.targets(0, 0, 2000, 660, 660, False), [2652, 5640])
        self.assertEqual(new.targets(0, 1, 2000, 1500, 1500, False), [4500, 9000])
        for s, st in itertools.product((0, 1), (1, 2)):
            self.assertEqual(old.targets(st, s, 2000, 1500, 1500, False), [4500, 9000])
            self.assertEqual(
                new.targets(st, s, 2000, 1500, 1500, False), [4500, 6500, 9000]
            )
            self.assertEqual(new.targets(st, s, 2000, 9000, 7500, False), [])

    def test_usage_credits_only_distinct_amounts(self):
        from usage import describe, conservation

        game = Game(build_input(tiny(), profile(*G)))
        # Pot 50, stack 75 at the turn after the 75%-call flop.
        # 200% caps at the automatic jam. 75% still adds an ordinary bet.
        context = (1, 0, 5000, 0, 100, False)
        data = {context: {0: 0.25, 3750: 0.1, 7500: 0.05}}
        counts, lines = describe(game, data)
        self.assertAlmostEqual(counts[0]["unique"], 0.4)
        self.assertAlmostEqual(counts[0]["frequencyWhenUnique"], 0.25)
        self.assertEqual(counts[1]["unique"], 0)
        self.assertTrue(lines[0]["actions"][-1]["automatic"])
        with self.assertRaises(ValueError):
            conservation(game, data)

    def test_sparsity_and_damaged_sweep(self):
        rows = synthetic()
        self.assertEqual(choose(rows, 2000)[0], (D, D))
        self.assertEqual(choose(rows, 2000, band=0.0001)[0], (B, B))
        with self.assertRaises(ValueError):
            choose(rows[:-1], 2000)
        rows[0]["br_bb"] += 1.0
        with self.assertRaises(ValueError):
            choose(rows, 2000)
        with self.assertRaises(ValueError):
            choose(synthetic(), 2000, -1.0)

    def test_client_custom_sizes_and_blockers(self):
        chosen = profile(*G)
        chosen["streetMenus"]["flop"][0].update({"bet": "25.5%,70%", "raise": "2.5x"})
        g = Game(build_input(tiny(), chosen))
        self.assertEqual(g.targets(0, 0, 2000, 0, 100, False), [510, 1400])
        self.assertEqual(g.targets(0, 0, 2000, 660, 660, False), [1650])
        spot = tiny()
        spot["ranges"][1]["8hAc"] = 1.0
        with self.assertRaises(ValueError):
            build_input(spot, chosen)
        with self.assertRaises(ValueError):
            build_input(tiny(), {**chosen, "ignored": True})

    def test_exact_interval_cancellation(self):
        # OOP game values for the two unilateral games. IP's perspective is negative.
        a = dict(bb_br=1.1, sb_br=-0.95, bb_ev=1.0, sb_ev=-1.0)
        b = dict(bb_br=1.7, sb_br=-1.4, bb_ev=1.55, sb_ev=-1.55)
        self.assertAlmostEqual(value(b, 1).point, -1.55)
        price = total_loss([a, b])
        self.assertAlmostEqual(price.point, 0.55)
        self.assertAlmostEqual(price.low, 0.3 - 2e-7)
        self.assertAlmostEqual(price.high, 0.75 + 2e-7)
        self.assertEqual(
            Bounds(-0.01, 0, 0.2).intersect(Bounds(0.1, -0.1, 0.12)),
            Bounds(-0.01, 0, 0.12),
        )
        with self.assertRaises(ValueError):
            Bounds(0.5, 0.1, 0.6).intersect(Bounds(0.8, 0.7, 0.9))
        comp = advantage([b, b], [a, b], [False, True])
        self.assertAlmostEqual(comp[0].point, 0.55)
        self.assertEqual(comp[1], ZERO)
        self.assertEqual(Bounds(-0.1, -0.3, 0.2).nonnegative(), Bounds(-0.1, 0, 0.2))

    def test_opponent_adjustment_identity(self):
        from adaptation import effect

        # The learned opponent in the larger game is exploitable after deletion.
        big = dict(bb_ev=2.0, sb_ev=-2.0, bb_br=2.001, sb_br=-1.999)
        small = dict(bb_ev=1.95, sb_ev=-1.95, bb_br=1.951, sb_br=-1.949)
        crossed = dict(bb_ev=1.97, sb_ev=-1.97, bb_br=2.0, sb_br=-1.9)
        split = effect(big, small, crossed, 0)
        self.assertAlmostEqual(split["opponent_adjustment_bb"], 0.05)
        self.assertAlmostEqual(split["fixed_response_loss_bb"], 0.001)
        self.assertAlmostEqual(split["large_game_slack_bb"], 0.001)
        with self.assertRaises(ValueError):
            effect(big, small, {**crossed, "bb_br": 2.01}, 0)

    def test_residency_requires_coverage(self):
        from evaluate import resident

        m = dict(
            resident_samples=23,
            local_floor=101,
            local_peak=120,
            nonlocal_peak=10,
            nonlocal_base=10,
            peak_temp=60,
            peak_increase=130,
            open_free=256,
        )
        row = dict(
            memory=m,
            gpu={"owned": 100},
            contextVerified=True,
            policyValidated=True,
            estimatedGpuBufferBytes=110,
            limitBytes=200,
            reserveBytes=64,
        )
        resident(row)
        for name, bad in [
            ("resident_samples", 0),
            ("local_floor", 99),
            ("nonlocal_peak", 11),
            ("peak_temp", 83),
            ("open_free", 194),
            ("local_peak", 201),
        ]:
            with self.assertRaises(ValueError):
                resident({**row, "memory": {**m, name: bad}})

    @unittest.skipUnless(
        (SOURCE / "open10-mono/open10.frame").exists(), "requires private PR15 inputs"
    )
    def test_exact_roundtrip_and_native_sizes(self):
        g = Game(build_input(real_spot(DEV), profile(W, W)))
        self.assertEqual(g.widths, [671, 451])
        self.assertEqual(
            Game(build_input(real_spot("2c7c8c"), profile(W, W))).widths, [671, 452]
        )
        t = Tree(g)
        self.assertEqual((t.nodes, t.state), (1512858, 5199931440))
        self.assertEqual(
            Tree(Game(build_input(real_spot(DEV), profile(P, P)))).nodes, 1264686
        )
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "fo10-stream-04/open10.frame"
            f.parent.mkdir()
            f.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                real_spot(DEV, Path(d))


@unittest.skipUnless(os.getenv("RUN_CUDA") == "1", "requires an idle NVIDIA GPU")
class Hardware(unittest.TestCase):
    def test_counterfactual_masks_against_separate_legal_trees(self):
        # Independent check of the 1701-column recurrence. Compute ordinary BR in
        # separate asymmetric games against the same, transferred wide opponent.
        from contextlib import ExitStack
        from evaluate import evaluate
        from complete import Overlay, stitch
        from inspect_policy import inspect
        from reader import metadata

        with tempfile.TemporaryDirectory() as d:

            def run(name, pair, scan=False):
                folder = Path(d) / name
                folder.mkdir()
                src = folder / "input.json"
                write(src, build_input(tiny(), profile(*pair)))
                dst = folder / "policy.rlp"
                if scan:
                    with self.assertRaises(Rejected):
                        worker(["solve", src, dst, "--cap", 1], folder / "refused.json")
                    self.assertFalse(dst.exists())
                    self.assertEqual(
                        read(folder / "refused.json")["code"], "gpu-out-of-memory"
                    )
                r = worker(
                    ["solve", src, dst, "--dcfr", "--rounds", 7],
                    folder / "receipt.json",
                )
                manifest = r["manifestSha256"]
                a, rows = evaluate(dst, manifest, scan=scan, workers=2)
                write(folder / "audit.json", a)
                write(folder / "status.json", dict(ok=True, manifestSha256=manifest))
                if scan:
                    b, alt = evaluate(dst, manifest, scan=True, workers=2, direct=True)
                    self.assertLess(
                        max(abs(a[k] - b[k]) for k in ("bb_br", "sb_br", "bb_ev")),
                        1e-10,
                    )
                    self.assertLess(
                        max(abs(x["br_bb"] - y["br_bb"]) for x, y in zip(rows, alt)),
                        1e-10,
                    )
                    with dst.open("rb") as f:
                        with self.assertRaises(ValueError):
                            metadata(f, "0" * 64)
                    q = inspect(folder, "660,c,Qh,x,x,Jc")
                    self.assertEqual(q["board"], ["8h", "7d", "2c", "Qh", "Jc"])
                    self.assertAlmostEqual(
                        sum(x["frequencyPct"] for x in q["actions"]), 100, places=7
                    )
                    with self.assertRaises(ValueError):
                        inspect(folder, "661")
                return folder, rows

            wide, rows = run("wide", (W, W), True)
            choose(rows, 2000)
            seats = []
            custom = (G[0], (((75, 150), (150,)), ((200,), (100,)), ((75,), (60,))))
            for s, m in enumerate(custom):
                folder, _ = run(str(s), (m, W) if not s else (W, m))
                seats.append(folder)
                h = read(folder / "receipt.json")["manifestSha256"]
                with ExitStack() as ctx:
                    # Only the opponent policy enters this best response.
                    overlay = Overlay(ctx, {1 - s: wide}, True)
                    a, _ = evaluate(
                        folder / "policy.rlp", h, workers=2, overlay=overlay
                    )
                    ref = rows[s * len(ALL) + INDEX[m]]
                    self.assertAlmostEqual(
                        a[("bb_br", "sb_br")[s]], ref["br_bb"], places=9
                    )
            compact, _ = run("both", custom)
            pair = stitch(compact, *seats, workers=2)
            self.assertGreaterEqual(pair["robustHalfBB"], 0)
            from usage import usage, verify_usage

            for sources in (None, seats):
                flow = usage(compact, sources, workers=2)
                anchors = [
                    read(source / "status.json")["manifestSha256"]
                    for source in (sources or [compact])
                ]
                verify_usage(Game(read(compact / "input.json")), flow, anchors)
                self.assertLess(flow["maxFlowError"], 1e-9)
                flow["sizes"][0]["picked"] += 0.5
                with self.assertRaises(ValueError):
                    verify_usage(Game(read(compact / "input.json")), flow, anchors)
            from paired_policy import paired
            from inspect_policy import summarize

            with paired(*seats) as view:
                root = summarize(*view)
                self.assertEqual(root, inspect(seats[0]))
                for line in (
                    "x",
                    "x,x,Qh",
                    "x,x,Qh,x",
                    "x,x,Qh,x,x,Jc",
                    "x,x,Qh,x,x,Jc,x",
                ):
                    q = summarize(*view, line)
                    hero = q["actor"]
                    self.assertEqual(q["counts"], inspect(seats[hero], line)["counts"])
                    hand = next(
                        h
                        for h in view[1].hands[hero]
                        if "Qh" not in h and "Jc" not in h
                    )
                    self.assertEqual(
                        summarize(*view, line, hand)["hand"]["strategy"],
                        inspect(seats[hero], line, hand)["hand"]["strategy"],
                    )
                    self.assertAlmostEqual(
                        sum(a["frequencyPct"] for a in q["actions"]), 100, places=7
                    )
                with self.assertRaises(ValueError):
                    summarize(*view, "3000")


if __name__ == "__main__":
    unittest.main(verbosity=2)
