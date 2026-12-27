"""A tiny exact game. Enumerate pure replies by information set, never by deal."""
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from study import policy_archive
from study import test_current_policy
from node_lock import preview, run


def make_study(test, board, menus, stack=100):
    path = Path(test.enterContext(TemporaryDirectory()))
    lines = [b"riverline-flop-capacity/1", board.encode(), b"200", str(stack).encode(), b"100",
             b"QcQd:1,AcAd:0.5", b"KcKd:0.25,KhAc:1"]
    frame = b"\n".join(lines + [s.encode() for s in menus]) + b"\n"
    _, _, _, raw, _, _ = test_current_policy.CurrentPolicy().fixture(path, frame)
    archive = path / "policy.rls"
    receipt = policy_archive.save_policy(frame, raw, archive, {})
    return test.enterContext(policy_archive.open_policy(archive, receipt["manifestSha256"]))


def request(db, path, rows, mode="response", rounds=1):
    s = db.policy_summary(path)
    return dict(studyId=db._blocks.digest, root=[], path=path, mode=mode, rounds=rounds,
                rule=dict(kind="manual", rows=rows), paired=dict(
                    version="node-lock/2", policySha256=db.meta["provenance"]["policySha256"],
                    actor=s["actor"], actions=s["actions"], extra=[], observe=[], targetPctPot=.01))


def river(test):
    return make_study(test, "2c,7d,Jh,9s,Ah", ["-", "-", "0/5000/-/-/-"])


def value(bets, calls):
    # QQ loses to both, AA beats KK, AA x KhAc shares Ac. Net of half the root pot.
    return sum(weight * ((1-bets[i])*win + bets[i]*(1-calls[j]+calls[j]*win*2))
               for i, j, weight, win in [(0, 0, 2, -1), (0, 1, 8, -1), (1, 0, 1, 1)]) / 11


class River(unittest.TestCase):
    def test_two_information_sets_vs_pure_enumeration(self):
        db = river(self)
        hands = db._game.hands
        self.assertEqual(hands, [["QcQd", "AcAd"], ["KcKd", "KhAc"]])
        original = sha256(Path(db._blocks.fp.name).read_bytes()).digest()
        bets = [r["strategy"][1] for r in db.policy_page([], 0)["rows"]]
        calls = [r["strategy"][1] for r in db.policy_page([1], 1)["rows"]]
        pure = list(product((0., 1.), repeat=2))
        before = max(value(x, calls) for x in pure)
        ip = max(-value(bets, y) for y in pure)
        for target in (calls, [0., 0.], [.8, .2], [1., 1.]):
            plan = request(db, [1], {hands[1][0]: {"call": target[0]},
                                     hands[1][1]: {"fold": 1-target[1], "call": target[1]}})
            header = preview(db, plan)
            self.assertEqual(header["actions"], ["fold", "call"])
            self.assertEqual(header["cost"]["nodes"], 6)
            self.assertEqual(header["cost"]["backend"], "cpu-fp64")
            result = run(db, plan)
            self.assertEqual(result["reportSha256"], header["reportSha256"])
            source = value(bets, calls)
            self.assertAlmostEqual(result["source"]["evBb"][0], source, 12)
            self.assertAlmostEqual(result["source"]["halfNashConvBb"], (before+ip)/2, 12)
            self.assertAlmostEqual(result["fixed"]["evBb"][0], value(bets, target), 12)
            after = max(value(x, target) for x in pure)
            self.assertAlmostEqual(result["responseComparison"]["deltaBb"], after-before, 12)
            self.assertAlmostEqual(result["locked"]["evBb"][0], after, 12)
            self.assertAlmostEqual(result["locked"]["restricted"]["halfNashConvBb"], 0., 12)
            self.assertGreaterEqual(result["locked"]["unlocked"]["halfNashConvBb"], -.000000000001)
            point = result["nodes"][1]
            self.assertEqual(point["paidCbb"], [100, 0])
            self.assertEqual(point["callCbb"], 100)
            self.assertEqual(point["locked"]["rows"][1][1]["strategy"], [1-target[1], target[1]])
            if target == [0., 0.]:
                self.assertAlmostEqual(after, 1.)
            if target == calls:
                self.assertAlmostEqual(result["responseComparison"]["deltaBb"], 0., 12)
        self.assertEqual(original, sha256(Path(db._blocks.fp.name).read_bytes()).digest())

    def test_same_budget_constrained_and_unlocked(self):
        db = river(self)
        q = request(db, [1], {"KhAc": {"fold": 1.}, "KcKd": {"fold": 1.}}, "equilibrium", 4096)
        r = run(db, q)
        self.assertTrue(r["bothMet"])
        # KhAc always calls QQ, so bluffing QQ loses even if KK folds.
        # AA can take the checkdown. Value before is -9/11, after +1.
        self.assertLessEqual(r["deltaBoundsBb"][0], 20/11)
        self.assertGreaterEqual(r["deltaBoundsBb"][1], 20/11)
        self.assertAlmostEqual(r["locked"]["evBb"][0], 1., delta=.0004)
        self.assertGreater(r["locked"]["unlocked"]["halfNashConvBb"], .3)
        self.assertLessEqual(r["locked"]["restricted"]["halfNashConvPctPot"], .01)
        self.assertEqual(r["nodes"][1]["locked"]["frequencies"], [1., 0.])
        q["rounds"] = 1
        r = run(db, q)
        self.assertFalse(r["bothMet"])
        self.assertEqual(r["baseline"]["stop"], "round-limit")

    def test_rejections_and_budget(self):
        db = river(self)
        q = request(db, [1], {"KcKd": {"call": 1.}})
        for rule in ({"QcQd": {"call": .5}}, {"KcKd": {"fold": .2, "call": .3}},
                     {"KcKd": {"check": .3}}, {"KcKd": {"call": -.1}},
                     {"KcKd": {"call": True}}, {"KcKd": {"call": float("nan")}}, {}):
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                preview(db, {**q, "rule": dict(kind="manual", rows=rule)})
        for delta in (dict(actions=["call", "fold"]), dict(actor=0), dict(policySha256="1"*64),
                      dict(extra=[dict(path=[1], actor=1, actions=["fold", "call"], rows=q["rule"]["rows"])]),
                      dict(observe=[[1, 0, "Ac"]]), dict(version="unknown")):
            with self.assertRaises(ValueError):
                preview(db, {**q, "paired": {**q["paired"], **delta}})
        for delta in (dict(studyId="1"*64), dict(path=[True]), dict(root=[0]), dict(rounds=4),
                      dict(deadCards=["Ah"]), dict(rake=.1), dict(mode="invalid")):
            with self.assertRaises(ValueError):
                preview(db, {**q, **delta})
        with self.assertRaisesRegex(ValueError, "budget"):
            preview(db, q, memory_bytes=200)
        with self.assertRaises(InterruptedError):
            run(db, q, cancel=lambda: True)

    def test_partial_three_actions_short_raise_against_legacy_solver(self):
        from study import policy_lock, solve
        db = make_study(self, "2c,7d,Jh,9s,Ah", ["-", "-", "1/5000/-/jam/jam"], stack=150)
        q = request(db, [1], {"KcKd": {"fold": .25}})
        self.assertEqual(q["paired"]["actions"], ["fold", "call", "raise-to:150"])
        q["paired"]["observe"] = [[1, 2], [1, 2, 0], [1, 2, 1]]
        r = run(db, q)
        self.assertEqual(r["nodes"][2]["actions"], ["fold", "call"])
        self.assertEqual(r["nodes"][2]["callCbb"], 50)
        self.assertEqual(r["nodes"][3]["paidCbb"], [100, 100])
        self.assertEqual(r["nodes"][4]["paidCbb"], [150, 150])
        game, policy, report, _ = policy_lock.reference_window(
            db, {k: v for k, v in q.items() if k != "paired"}, memory_bytes=64 << 20)
        lock = policy_lock._request(report, q["rule"])[0]
        _, audit = solve.solve(game, policy, [lock], rounds=1, mode="response")
        self.assertAlmostEqual(audit["responseComparison"]["deltaBb"], r["deltaBb"], 12)
        self.assertAlmostEqual(audit["unlocked"]["halfNashConvBb"],
                               r["locked"]["unlocked"]["halfNashConvBb"], 12)
        q["root"] = [1]
        narrower = run(db, q)
        self.assertEqual(narrower["rootPotCbb"], 200)
        self.assertEqual(narrower["nodes"][0]["potCbb"], 300)
        self.assertAlmostEqual(narrower["source"]["evBb"][0], r["nodes"][1]["source"]["evBb"][0], 12)

    def test_ancestor_contradiction(self):
        db = make_study(self, "2c,7d,Jh,9s,Ah", ["-", "-", "1/5000/-/jam/jam"], stack=150)
        q = request(db, [], {"QcQd": {"check": 1.}})
        q["paired"]["extra"] = [dict(path=[1, 2], actor=0, actions=["fold", "call"],
                                      rows={"QcQd": {"call": .8}})]
        for mode in ("response", "equilibrium"):
            with self.assertRaisesRegex(ValueError, "ancestor"):
                preview(db, {**q, "mode": mode})


class Turn(unittest.TestCase):
    def test_allin_against_integer_runout_counts(self):
        db = make_study(self, "2c,7d,Jh,9s", ["-", "0/5000/-/-/-", "0/-/-/-/-"])
        q = request(db, [1], {"KcKd": {"call": .8}, "KhAc": {"fold": .75}})
        q["paired"]["observe"] = [[1, 1], [1, 1, "Qc"], [1, 0]]
        # QQ vs KK, QQ vs AK and AA vs KK win on 2, 38, 42 of 44 rivers.
        def payoff(bets, calls):
            total = 0.
            for i, j, count, wins in ((0, 0, 2, 2), (0, 1, 8, 38), (1, 0, 1, 42)):
                e = (2*wins-44)/44
                total += count*((1-bets[i])*e + bets[i]*(1-calls[j]+calls[j]*2*e))
            return total/11
        bets = [r["strategy"][1] for r in db.policy_page([], 0)["rows"]]
        calls = [r["strategy"][1] for r in db.policy_page([1], 1)["rows"]]
        pure = list(product((0., 1.), repeat=2))
        r = run(db, q)
        self.assertAlmostEqual(r["source"]["evBb"][0], payoff(bets, calls), 12)
        self.assertAlmostEqual(r["source"]["brBb"][1], max(-payoff(bets, y) for y in pure), 12)
        self.assertAlmostEqual(r["locked"]["evBb"][0], max(payoff(x, [.8, .25]) for x in pure), 12)
        chance = r["nodes"][2]
        for label in ("source", "fixed", "baseline", "locked"):
            self.assertEqual(len(chance[label]["deals"]), 48)
            self.assertAlmostEqual(sum(chance[label]["deals"].values()), 1., 12)
            node = r["nodes"][3][label]
            self.assertAlmostEqual(node["reach"], chance[label]["reach"]*chance[label]["deals"]["Qc"], 12)
            self.assertTrue(node["rows"][0][0]["blocked"])
            self.assertIsNone(node["rows"][0][0]["evBb"])
        self.assertEqual(r["nodes"][4]["kind"], "fold")
        self.assertIsNone(r["nodes"][4]["locked"]["deals"])
        self.assertEqual(r["nodes"][4]["paidCbb"], [0, 0])

    def test_multiple_streets_and_blocked_target(self):
        db = make_study(self, "2c,7d,Jh,9s", ["-", "0/5000,7500/-/-/-", "0/5000/-/-/-"], 200)
        q = request(db, [1], {"KcKd": {"call": .2}, "KhAc": {"call": .4}}, "equilibrium", 32)
        q["paired"]["extra"] = [dict(path=[2], actor=1, actions=["fold", "call"], rows={"KcKd": {"call": .7}}),
                                 dict(path=[0, 0, "3d", 1], actor=1, actions=["fold", "call"], rows={"KhAc": {"call": .6}})]
        r = run(db, q)
        self.assertEqual(r["nodes"][3]["locked"]["rows"][1][1]["strategy"], [.4, .6])
        self.assertEqual(r["nodes"][2]["locked"]["rows"][1][0]["strategy"][1], .7)
        q["paired"]["extra"][1]["path"] = [0, 0, "Ac", 1]
        with self.assertRaisesRegex(ValueError, "blocked"):
            preview(db, q)
        q["paired"]["extra"][1]["path"] = [0, 0, "Jh", 1]
        with self.assertRaises(ValueError):
            preview(db, q)


def synthetic_flop(folder):
    """Public two-by-two fixture. Real physical writer, hand-set exact binary probabilities."""
    from itertools import chain
    from cuda.worker.game import DECK
    from study import compact
    import numpy as np

    frame = b"""riverline-flop-capacity/1
Th,Jh,Qh
200
100
100
7d7h:0.75,KcAd:0.5
9hTd:1,QcAd:0.5
0/5000/-/-/-
0/5000/-/-/-
0/5000/-/-/-
"""
    game, tree = compact.geometry(frame)
    with (folder/"topology.tsv").open("w", encoding="ascii", newline="\n") as fp:
        for node in chain(tree.trunk, tree.group):
            fields = (["d", node.seat, node.amount, *(k for k, _ in node.edges)] if node.kind == "d" else
                      ["f", node.seat, int(2*node.amount)] if node.kind == "f" else
                      ["c", node.amount] if node.kind == "c" else ["s", int(2*node.amount)])
            fp.write(" ".join(map(str, fields))+"\n")

    def rows(seat, arity, turn=None, river=None):
        if turn is None:
            rates = [[.25, .75], [.75, .5]]
        elif river is None:
            rates = [[.75 if DECK[turn][1] == "h" else .25, .5], [.5, .25 if DECK[turn][1] == "h" else .75]]
        else:
            rates = [[.5, .25 if DECK[river][1] == "h" else .75], [.75 if DECK[river][1] == "h" else .25, .5]]
        dead = sum(1 << c for c in (turn, river) if c is not None)
        side = [p for hand, p in zip(game.masks[seat], rates[seat]) if not hand & dead]
        return [1.] * len(side) if arity == 1 else [1-p for p in side] + side

    top = [0.] * tree.units[0]
    for node in tree.trunk:
        if node.kind == "d":
            part = rows(node.seat, len(node.edges))
            top[node.offset:node.offset+len(part)] = part
    with (folder/"policy.f32").open("wb") as fp:
        fp.write(np.asarray(top, "<f4").tobytes())
        for card in game.cards:
            following = [None] + [c for c in game.cards if c != card]
            for s, _, ordinal, arity in tree.layout_order():
                fp.write(np.asarray(rows(s, arity, card, following[ordinal]), "<f4").tobytes())
    archive = folder/"flop.rls"
    receipt = policy_archive.save_policy(frame, folder, archive, {})
    return archive, receipt["manifestSha256"]


class Flop(unittest.TestCase):
    def test_three_street_pair_uses_real_traversal_and_grant(self):
        from study import policy_views
        db = make_study(self, "2c,7d,Jh", ["0/5000/5000/-/-"]*3)
        q = request(db, [], {"QcQd": {"check": .25}})
        q["paired"]["observe"] = [[0], [0, 0]]
        hdr = preview(db, q)
        cost = hdr["cost"]
        self.assertEqual(cost["nodes"], 31124)
        self.assertEqual(cost["pairCells"], 31124*4)
        self.assertEqual(cost["traversal"], dict(protocol="physical-window-work/1",
                                                widths=[2, 2], work=31124*1028))
        self.assertEqual(cost["work"], 31124*1028 + 12*(cost["terminalCells"]+sum(cost["actionCells"])))
        for call in (preview, run):
            with self.assertRaises(policy_views.ResourceBudgetExceeded) as denied:
                call(db, q, memory_bytes=cost["estimatedBytes"]-1)
            self.assertEqual(denied.exception.detail["stage"], "window")
            with self.assertRaises(policy_views.ResourceBudgetExceeded) as too_much:
                call(db, dict(q,mode="equilibrium",rounds=4096))
            self.assertEqual(too_much.exception.detail["stage"], "paired-work")
        r = run(db, q, memory_bytes=cost["estimatedBytes"])
        self.assertEqual(r["cost"], cost)
        self.assertEqual(r["reportSha256"], hdr["reportSha256"])
        self.assertEqual(r["locked"]["rounds"], 1)
        self.assertAlmostEqual(sum(r["nodes"][2]["source"]["deals"].values()), 1., 12)
        self.assertAlmostEqual(r["source"]["brBb"][1], r["baseline"]["evBb"][1], 12)
        self.assertEqual(r["nodes"][0]["locked"]["rows"][0][0]["strategy"], [.25,.75])

    def test_all_ordered_cards_and_nested_windows(self):
        path = Path(self.enterContext(TemporaryDirectory()))
        file, key = synthetic_flop(path)
        db = self.enterContext(policy_archive.open_policy(file, key))
        self.assertTrue(db.verify())
        q = request(db, [1], {"9hTd": {"fold": .75}})
        q["paired"]["observe"] = [[0, 0], [0, 0, "Kh"], [0, 0, "Kh", 0, 0],
                                  [0, 0, "Kh", 0, 0, "Ah"], [0, 0, "7d", 0, 0, "Ad"],
                                  [0, 0, "Kh", 0, 0, "2c"], [0, 0, "2c", 0, 0, "Kh"]]
        r = run(db, q)
        self.assertEqual(r["cost"]["nodes"], 19165)
        # Three compatible deals, 45*44 ordered runouts per deal. Independent
        # integer enumeration at quarter frequencies gives this fixed gain.
        self.assertAlmostEqual(r["fixed"]["evBb"][0]-r["source"]["evBb"][0], 73/330, 12)
        self.assertAlmostEqual(r["deltaBb"], .1275058275058275, 12)
        self.assertEqual(r["nodes"][0]["baseline"]["frequencies"], [1., 0.])
        self.assertEqual(r["nodes"][0]["locked"]["frequencies"], [0., 1.])
        self.assertIsNone(r["nodes"][1]["baseline"]["frequencies"])
        self.assertAlmostEqual(r["nodes"][1]["locked"]["onReference"][0], 5/7, 12)
        self.assertAlmostEqual(r["nodes"][1]["locked"]["frequencies"][0], 9/13, 12)
        self.assertAlmostEqual(r["nodes"][2]["source"]["deals"]["Kh"], 1/45, 12)
        self.assertAlmostEqual(r["nodes"][4]["source"]["deals"]["Ah"], 1/44, 12)
        self.assertIsNone(r["nodes"][4]["locked"]["deals"]["Ah"])
        self.assertEqual(r["nodes"][6]["source"]["reach"], 0.)
        self.assertIsNone(r["nodes"][6]["source"]["frequencies"])
        self.assertNotEqual(r["nodes"][7]["source"]["reach"], r["nodes"][8]["source"]["reach"])
        # Reusing the exact incoming weights at a nested root must preserve its source EV.
        for index, root in [(3, [0, 0, "Kh"]), (5, [0, 0, "Kh", 0, 0, "Ah"])]:
            sub = request(db, root + [1], q["rule"]["rows"])
            sub["root"] = root
            child = run(db, sub)
            self.assertAlmostEqual(child["source"]["evBb"][0], r["nodes"][index]["source"]["evBb"][0], 12)
        q.update(mode="equilibrium", rounds=4096)
        with self.assertRaisesRegex(ValueError, "budget"):
            preview(db, q)
