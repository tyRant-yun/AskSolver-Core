"""CPU-only contract tests, including a literal merged-tree FP64 cross-check."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np

from spot import CAP, DEV, HERE, FIXED, check, describe, game, pct, profile, reference
from game import Tree, Game
from menus import build_input
from measure import settings
from search import choose, design, domain, propose, score, TRIALS
from union import evaluate_common, widen
from compile import DLL
from recommend import open_prices
from transfer import verify_spec, TRANSFER
from tables import comparison, diagnostic, horizons, shorter
from fast import protocol as fast_settings, score_short
from query import policy_path
from bounds import Opponent, branch, enumerate_menus, summarize
from evaluate import top_policy
from menus import write


def tiny():
    return dict(
        board=["8h", "7d", "2c"],
        pot=500,
        stack=2750,
        minBet=100,
        ranges=[
            {"KdAc": 0.25, "3d4d": 1},
            {"AhJs": 1, "5c6c": 0.3, "4d3d": 0.1, "ThJh": 0.7, "KsJd": 1},
        ],
    )


class Protocol(unittest.TestCase):
    def test_strict_reproduction_separates_build_and_results(self):
        from repeat import compare

        root = HERE / "results/evidence" / DEV
        with (root / "jobs.jsonl").open(encoding="utf8") as source:
            anchor = json.loads(next(source))
        new = deepcopy(anchor)
        new["result"]["build"] = "different DLL"
        new["result"]["wall_s"] += 1
        self.assertEqual(compare(new, anchor)["matched_banks"], 50)
        for item, key, value in (
            (new["result"], "input", "not the same challenge"),
            (new["banks"]["banks"], 0, "altered"),
            (new["receipt"]["schedule"]["curve"][1], "sb_br", 97),
            (new["result"]["ev"], "bb_ev", 42),
        ):
            previous = item[key]
            item[key] = value
            with self.assertRaises(ValueError):
                compare(new, anchor)
            item[key] = previous

    def test_planning_caps_are_inclusive(self):
        from capacity import budgets
        from game import MIB

        total = len(domain()[0])
        note = dict(
            board=DEV,
            depth=40,
            min_bytes=CAP,
            max_bytes=9216 * MIB + 1,
            all_pairs_cap_MiB=9217,
            pairs=total,
            within_cap=1,
            distinct_limits=3,
            thresholds=[[CAP, 1], [9216 * MIB, 5], [9216 * MIB + 1, total - 6]],
        )
        self.assertEqual(
            [r["estimated_fit"] for r in budgets(note)], [1, 1, 6, total, total]
        )
        with self.assertRaises(ValueError):
            list(budgets(dict(note, all_pairs_cap_MiB=9216)))
        with self.assertRaises(ValueError):
            list(budgets(dict(note, thresholds=note["thresholds"][::-1])))

    def test_matched_response_split(self):
        from response_shift import split

        old = np.array([0.5, 0.5, 0.0])
        new = np.array([0.3, 0.0, 0.7])
        a = np.array([[1.0, 0.5, 0.2], [0.0, 0.5, 0.8]])
        b = np.array([[0.0, 0.3, 0.6], [1.0, 0.7, 0.4]])
        r = split(old, new, a, b)
        self.assertAlmostEqual(r["reach_overlap"], 0.3)
        self.assertAlmostEqual(r["policy_tv_on_overlap"], 1)
        np.testing.assert_allclose(r["shared_change"], [-0.3, 0.3])
        np.testing.assert_allclose(r["residual_change"], [-0.03, 0.03])
        # Changing a policy on hands with zero reach cannot affect either term.
        a[:, 2], b[:, 1] = [0, 1], [1, 0]
        self.assertEqual(split(old, new, a, b), r)
        self.assertEqual(split(old, new, a, a)["policy_tv_on_overlap"], 0)
        with self.assertRaises(ValueError):
            split(old, np.array([0.0, 0.0, 1.0]), a, b)

    def test_finite_summary_roundtrip(self):
        prices = [110, 190, 280]
        opp = Opponent(
            "BB", np.ones(1), 0.0, {a: np.array([a / 1000]) for a in (0, *prices)}, {}
        )
        measured = {(110, 190): dict(lower=0.18, upper=0.19)}
        menus = enumerate_menus([opp], measured, prices)
        report = summarize(menus, measured, prices, dict(arm=(110, 190)), {"BB": 0.28})
        self.assertEqual(report, json.loads(json.dumps(report)))
        self.assertAlmostEqual(report["arms"]["arm"]["keep_at_least"][1], 0.07)
        self.assertAlmostEqual(report["arms"]["arm"]["third_at_most"], 0.1)

    def test_wide_integer_packing(self):
        from wide_worker import pack
        from wide import report

        n, h, v = 1176, 2, 3
        cols = []
        for a, b in ((h, v), (v, h)):
            idx = np.arange(n * (3 * b + 53), dtype="<u4") % b
            seg = np.zeros((n, 53, 2), dtype="<u4")
            q = np.arange(n * 6 * a, dtype="<u4") % (3 * b + 53)
            cols.append([idx.tobytes(), seg.tobytes(), q.tobytes()])
        raw = SimpleNamespace(lookup=cols)
        packed = pack((h, v), raw)
        for pair, stored, a in zip(cols, packed.lookup, (h, v), strict=True):
            iq, check, query = stored
            self.assertEqual(np.frombuffer(iq, "<u2").astype("<u4").tobytes(), pair[0])
            self.assertEqual(check, pair[1])
            dst = np.frombuffer(query, "<u4").reshape(n, 3, a).transpose(0, 2, 1)
            got = np.concatenate((dst & 65535, dst >> 16), axis=2)
            self.assertEqual(got.tobytes(), pair[2])
        with self.assertRaises(ValueError):
            pack((1025, v), raw)
        raw.lookup[0][0] = b"\xff\xff\xff\xff" + cols[0][0][4:]
        with self.assertRaises(ValueError):
            pack((h, v), raw)
        # Never use the mean to override a slower adjacent training pair.
        rows = [
            dict(
                run=k,
                policy="one",
                train_s=t,
                wall_s=t + 1,
                process_MiB=100,
                device_MiB=200,
            )
            for k, t in zip(("A1", "B1", "B2", "A2"), (5, 1, 6, 5))
        ]
        self.assertFalse(report(rows)["short"]["all_training_faster"])
        rows[2]["policy"] = "other"
        with self.assertRaises(ValueError):
            report(rows)

    def test_holdback_cutoffs_require_both_incumbents(self):
        def point(t, u):
            return dict(
                rounds=t,
                sb_br=u,
                bb_br=-0.32,
                sb_ev=0.34,
                bb_ev=-0.34,
                half_pct=0.4,
                train_s=t,
                eval_s=1,
            )

        trial = dict(
            result=dict(input="same", pair=[100, 300], phase="screen", upper=0.4),
            receipt=dict(schedule=dict(curve=[point(128, 0.4)])),
        )
        audit = deepcopy(trial)
        audit["result"].update(
            phase="audit", lower=0.33, upper=0.35, train_s=640, wall_s=654
        )
        audit["receipt"]["schedule"]["curve"] += [
            point(192, 0.380001),
            point(256, 0.37),
            point(640, 0.35),
        ]
        audit["done"] = dict(seconds=660)
        jobs = {
            "locked/probe-01": trial,
            "adaptive/probe-01": trial,
            "audit/100-300": audit,
        }

        def replay(floor):
            rows = dict(horizons=[], audit_cutoffs=[])
            horizons(
                rows,
                DEV,
                jobs,
                dict(locked=dict(lower=0.414), adaptive=dict(lower=floor)),
            )
            self.assertEqual(sum(r["first_inside"] for r in rows["horizons"]), 1)
            return rows["audit_cutoffs"][0]

        # U128 is below only one incumbent. Guard at 192 also blocks a near tie.
        x = replay(0.380002)
        self.assertEqual((x["stop"], x["estimated_saved_s"]), (256, 385))
        self.assertFalse(x["would_hide_better_L"])
        self.assertEqual(replay(0.36)["stop"], 640)
        self.assertEqual(replay(0.41)["estimated_saved_s"], 660)
        jobs["locked/probe-01"] = deepcopy(trial)
        jobs["locked/probe-01"]["result"]["input"] = "different"
        with self.assertRaises(ValueError):
            replay(0.41)

    def test_cbb_ingress_and_cliff(self):
        spot = tiny()
        small = describe(spot, [101, 499])
        big = describe(spot, [101, 500])
        self.assertEqual(small["pct"], ["20.2%", "99.8%"])
        self.assertEqual(small["replies"]["499"], [-2, -1, 1497])
        self.assertEqual(big["replies"]["500"], [-2, -1, 1500, 2750])
        a, b = game(spot, [147, 468])
        self.assertEqual(a.widths, [2, 5])
        self.assertEqual(b.ntrunk, len(b.trunk))
        self.assertEqual(
            [p for _, p, line in b.frontier if line == (0, 147, 147)], [794]
        )
        self.assertEqual(a.cap(794), 2603)
        for v in (0, 93, 165.0, True, 2750):
            with self.assertRaises(ValueError):
                pct(v)
        self.assertLess(small["admissionBytes"], CAP)
        self.assertEqual(profile([165, 375])["streetMenus"]["flop"][0]["bet"], "50%")

    def test_every_price_hits_tree_and_fixed_response_rule(self):
        # 326 pair requests cover every individual cbb crossing both cliffs.
        observed = set()
        for a in range(100, 426):
            b = min(a + 326, 750)
            g = Game(build_input(tiny(), profile([a, b])))
            legal = g.targets(0, 1, 500, 0, 100, False)
            self.assertEqual(legal, [a, b])
            observed.update(legal)
            for k in legal:
                responses = [3 * k] + ([2750] if k >= 500 else [])
                self.assertEqual(g.targets(0, 0, 500, k, k, False), responses)
                self.assertEqual(g.cap(500 + 2 * k), 2750 - k)
                answer = g.targets(0, 1, 500, 3 * k, 2 * k, True)
                self.assertEqual(answer, [2750] if k >= 167 else [])
                pot, cap = 500 + 6 * k, 2750 - 3 * k
                turn = g.targets(1, 0, pot, 0, 100, False)
                self.assertEqual(cap in turn, k >= 167)
                self.assertEqual(turn == [cap], k >= 317)
        self.assertEqual(observed, set(range(100, 751)))

    def test_locked_design_feedback_and_joint_score(self):
        self.assertEqual([list(x) for x in design()], settings()["design"])
        self.assertEqual(len(domain()[0]), 174936)
        tests = []
        for k in (0, 1):
            h = []
            for i in range(TRIALS):
                b, d = propose("adaptive", h)
                if i < 4:
                    self.assertEqual(b, propose("locked", h)[0])
                elif i == 4:
                    self.assertFalse(set(b) & set(sum(design(), ())))
                    tests.append(b)
                h.append(dict(pair=list(b), score=float(i == k)))
            self.assertEqual(choose(h), design()[k])
        self.assertNotEqual(*tests)
        self.assertEqual(
            score([dict(sb_ev=1, rounds=96), dict(sb_ev=2, rounds=128)]), 1.5
        )
        with self.assertRaises(ValueError):
            choose(h[:-1])

    def test_transfer_spec_and_miss_arithmetic(self):
        verify_spec()
        self.assertEqual(open_prices(tiny(), profile(TRANSFER)), TRANSFER)

        def result(pair, ev, low, high):
            return dict(pair=list(pair), ev=dict(sb_ev=ev), lower=low, upper=high)

        p = FIXED
        q = TRANSFER
        x = result(p, 0.40, 0.39, 0.43)
        y = result(q, 0.41, 0.38, 0.45)
        self.assertEqual(comparison(y, x)["order"], "overlap")
        a = diagnostic([x, y], q, {p: x, q: y})
        self.assertEqual(a["proven_better"], 0)
        self.assertEqual(a["measured_floor_rank"], 2)
        self.assertEqual(a["measured_ev_rank"], 1)
        self.assertAlmostEqual(a["regret_min"], 0.0)
        self.assertAlmostEqual(a["regret_max"], 0.05)
        self.assertAlmostEqual(a["measured_floor_loss"], 0.01)
        y = result(q, 0.46, 0.45, 0.48)
        a = diagnostic([x, y], p, {p: x, q: y})
        self.assertEqual(a["proven_better"], 1)
        self.assertAlmostEqual(a["regret_min"], 0.02)
        self.assertAlmostEqual(a["regret_max"], 0.09)
        self.assertEqual(comparison(y, y)["order"], "identical")

    def test_causal_prefix_and_halved_schedule(self):
        _, d = fast_settings()
        points = [
            dict(rounds=t, sb_ev=x)
            for t, x in zip(d["screen"], (-10, 2, 4), strict=True)
        ]
        self.assertEqual(score_short(points), 3)
        with self.assertRaises(ValueError):
            score_short(points[1:])
        c = dict(board=DEV, completed=dict(charges_s=dict(adaptive=120)))
        trials = [
            dict(pair=list(m), score=float(i), wall_s=10, train_s=8, local_peak=100)
            for i, m in enumerate(design())
        ]
        deep = {
            tuple(x["pair"]): dict(
                x,
                wall_s=40,
                ev=dict(sb_ev=x["score"]),
                lower=x["score"] - 1,
                upper=x["score"] + 1,
            )
            for x in trials
        }
        jobs = {"adaptive/final": dict(result=deep[design()[-1]])}
        replay = list(shorter(c, jobs, deep, "adaptive", trials))
        self.assertEqual([x["step"] for x in replay], [5, 6, 7, 8])
        self.assertEqual([x["estimated_saved_s"] for x in replay], [30, 20, 10, 0])
        self.assertEqual([x["security_diff"] for x in replay], [-3, -2, -1, 0])
        c["completed"]["charges_s"]["locked"] = 120
        jobs["locked/final"] = jobs["adaptive/final"]
        for i in range(8):
            curve = [
                dict(rounds=r, sb_ev=v, eval_s=0.25, train_s=r / 16)
                for r, v in zip((64, 96, 128), (-i, 1 - i, i), strict=True)
            ]
            jobs[f"locked/probe-{i + 1:02}"] = dict(
                receipt=dict(schedule=dict(curve=curve))
            )
        both = list(shorter(c, jobs, deep, "locked", trials))
        self.assertEqual([x["step"] for x in both], [1, 1, 5, 6, 7, 8])
        self.assertEqual(
            [x["estimated_saved_s"] for x in both], [36, 18, 30, 20, 10, 0]
        )

    def test_prefix_does_not_see_late_scores(self):
        from prefix import decision, STEPS

        history = []
        for i in range(TRIALS):
            pair, _ = propose("adaptive", history)
            history.append(
                dict(input=i, phase="screen", score=float(i), pair=list(pair))
            )
        requests = []

        def get(i):
            requests.append(i)
            self.assertLessEqual(i, STEPS)
            return history[i - 1]

        result = decision(get)
        self.assertEqual(requests, list(range(1, 7)))
        self.assertEqual((result["step"], result["input"]), (6, 5))
        self.assertNotEqual(result["pair"], history[7]["pair"])
        history[5]["pair"] = history[7]["pair"]
        with self.assertRaises(ValueError):
            decision(get)

    def test_editable_pair(self):
        for pair in (FIXED, (118, 379), (100, 750)):
            self.assertEqual(open_prices(tiny(), profile(pair)), pair)
        changed = profile(FIXED)
        for bet in ("33.01%,75%", "33%,33.2%", "33%,33%", "19%,80%", "33%,151%"):
            changed["streetMenus"]["flop"][1]["bet"] = bet
            with self.assertRaises(ValueError):
                open_prices(tiny(), changed)
        changed = profile(FIXED)
        changed["streetMenus"]["turn"][1]["bet"] = "80%"
        with self.assertRaises(ValueError):
            open_prices(tiny(), changed)
        with self.assertRaises(ValueError):
            open_prices(dict(tiny(), stack=3750), profile(FIXED))

    def test_relocated_policy(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            src = d / "board/audit/100-200"
            dest = d / "other/board/100-200/policy.rlp"
            src.mkdir(parents=True)
            dest.parent.mkdir(parents=True)
            dest.write_bytes(b"test")
            self.assertEqual(policy_path(src), src / "policy.rlp")
            write(
                src / "external.json",
                dict(relative="board/100-200/policy.rlp", bytes=4),
            )
            with self.assertRaises(ValueError):
                policy_path(src)
            self.assertEqual(policy_path(src, d / "other"), dest.resolve())
            dest.write_bytes(b"fail size")
            with self.assertRaises(ValueError):
                policy_path(src, d / "other")

    @unittest.skipUnless(
        (HERE / "results/evidence/8h7d2c/jobs.jsonl").exists(),
        "measured receipts required",
    )
    def test_mutated_receipts_rejected(self):
        from verify_pair import job

        folder = HERE / "results/evidence" / DEV
        with (folder / "jobs.jsonl").open(encoding="utf8") as fp:
            original = json.loads(fp.readline())
        cfg = settings()
        job(folder, original, cfg, DEV)
        for fields, bad in [
            (("result", "shape", "prices", 0), 166),
            (("result", "lower"), 0.5),
            (("receipt", "algorithm"), "other"),
            (("receipt", "memory", "nonlocal_base"), -1),
            (("flow", "flop", 1, "mean_actual"), 1),
            (("result", "score"), -1),
            (("banks", "banks", 31), "a" * 64),
            (("status", "board", 0), "Qh"),
            (("receipt", "schedule", "targetHalfPct"), 0.05),
        ]:
            with self.subTest(fields=fields):
                trial = deepcopy(original)
                cursor = trial
                for key in fields[:-1]:
                    cursor = cursor[key]
                cursor[fields[-1]] = bad
                with self.assertRaises(ValueError):
                    job(folder, trial, cfg, DEV)

    def test_source_must_be_pinned(self):
        with self.assertRaises(ValueError):
            reference(Path(__file__), "8h7d2c")

    def test_empty_row_zero_extension(self):
        src = SimpleNamespace(offset=0, edges=[(0, 1), (165, 2), (375, 3)])
        dst = SimpleNamespace(
            offset=0, edges=[(0, 1), (111, 5), (165, 2), (375, 3), (410, 4)]
        )
        x = np.array([1, 0, 2, 0, 3, 0], dtype=float)
        y = np.ones(10)
        widen(y, x, src, dst, 2)
        self.assertEqual(y.tolist(), [1, 1, 0, 0, 2, 1, 3, 1, 0, 0])

    @unittest.skipUnless(DLL.is_file(), "compile sizing FP64 evaluator first")
    def test_joint_tree_against_independent_narrow_best_responses(self):
        # Random asymmetric policies on every physical hand and legal turn/river.
        # Includes overlapping prices and a 3x/jam boundary. No equilibrium needed.
        spot = tiny()
        pairs = [FIXED, (114, 375), (190, 500)]
        rng = np.random.default_rng(248)
        with TemporaryDirectory() as tmp:
            paths = []
            trees = []
            narrow = []
            for j, pair in enumerate(pairs):
                g, t = game(spot, pair)
                t.layouts(g.masks, g.cards)
                path = Path(tmp) / f"raw{j}"
                data = rng.random(t.state // 8, dtype=np.float32)
                data.tofile(path)
                paths.append(path)
                trees.append(t)
                with path.open("rb") as fp:
                    (own,) = evaluate_common(g, t, [fp], [t], [pair], 2, True)
                narrow.append(own)
            prices = sorted(set(sum(pairs, ())))
            g = Game(build_input(spot, profile(prices)))
            t = Tree(g)
            t.layouts(g.masks, g.cards)
            results = []
            for direct in (True, False):
                with (
                    paths[0].open("rb") as f,
                    paths[1].open("rb") as h,
                    paths[2].open("rb") as m,
                ):
                    results.append(
                        evaluate_common(g, t, [f, h, m], trees, pairs, 2, direct)
                    )
            for ret in results:
                self.assertAlmostEqual(ret[0]["sb_ev"], narrow[0]["sb_ev"], places=10)
                self.assertAlmostEqual(
                    ret[0]["options"]["pair_br"], narrow[0]["sb_br"], places=10
                )
                for r, s in zip(ret, narrow, strict=True):
                    check(r["half_pct"] >= 0, "bad joint BR")
                    self.assertAlmostEqual(r["lower"], s["lower"], places=10)
                    self.assertAlmostEqual(r["upper"], ret[0]["upper"], places=10)
                    self.assertAlmostEqual(
                        sum(x["frequency_pct"] for x in r["options"]["actions"]), 100
                    )
                    self.assertGreaterEqual(r["options"]["missing_bb"], 0)
            # Assemble the same BB policy by replaying each independent
            # donor at the first donor's root, without a merged game.
            reference = None
            for i, (path, tree) in enumerate(zip(paths, trees, strict=True)):
                with path.open("rb") as src:
                    pol = top_policy(tree, np.fromfile(src, "<f4", count=tree.units[0]))
                    if i == 0:
                        reference = Opponent("fixed", pol[0], 0.0, {}, {})
                    native = Game(build_input(spot, profile(pairs[i])))
                    q, cost = branch(native, tree, src, pol, reference.root, 2, True)
                    if i == 0:
                        reference.lead = cost
                    for size, values in q.items():
                        reference.price.setdefault(size, values)
            self.assertAlmostEqual(
                reference.value(prices), results[0][0]["upper"], places=10
            )
            for pair, row in zip(pairs, results[0], strict=True):
                self.assertAlmostEqual(
                    reference.value(pair), row["options"]["pair_br"], places=10
                )
            records = enumerate_menus(
                [reference], dict(zip(pairs, narrow, strict=True)), prices
            )
            for m in pairs:
                self.assertLessEqual(records[m]["floor"], records[m]["upper"] + 1e-10)
                self.assertLessEqual(
                    records[(m[1],)]["upper"], records[m]["upper"] + 1e-10
                )
            for a, b in zip(*results, strict=True):
                for key in ("sb_ev", "sb_br", "bb_ev", "bb_br"):
                    self.assertAlmostEqual(a[key], b[key], places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
