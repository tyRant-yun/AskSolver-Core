"""Small enumerated CPU games for locks and response accounting."""
import json
import unittest

import numpy as np

from . import locks
from .evaluate import reports
from .model import Game, Node
from .solve import solve


BOARD = ("2c", "7d", "Jh", "9s", "4c")


def decision(game, policy, path):
    return next(r for r in reports(game, policy) if tuple(r["path"]) == path)


def bluff():
    # AA and QQ vs KK. Getting called is worth +/-2, checking +/-1.
    check = Node(BOARD, (0, 0), payoff=np.array([[1.], [-1.]]))
    fold = Node(BOARD, (1, 0), payoff=np.ones((2, 1)))
    call = Node(BOARD, (1, 1), payoff=check.payoff * 2)
    facing = Node(BOARD, (1, 0), 1, ("fold", "call"), {0: fold, 1: call})
    root = Node(BOARD, (0, 0), 0, ("check", "bet-to:100"), {0: check, 1: facing})
    game = Game(root, 2., (("AcAd", "QcQd"), ("KcKd",)), (np.ones(2), np.ones(1)))
    return game, {(): np.full((2, 2), .5), (1,): np.full((1, 2), .5)}


def facing(raise_option=False):
    # AcAd blocked by AcAh. AA joint weight 2, QQ joint weight 4.
    hands = (("KcKd", "AcAh"), ("AcAd", "QcQd", "8c8d", "JdJh"))
    weights = (np.array([1., 3.]), np.array([2., 1., 0., 1.]))
    sign = np.array([[-1., 1., 1., 1.], [999., 1., 1., 1.]])
    fold = Node(BOARD, (1, 0), payoff=np.ones((2, 4)))
    call = Node(BOARD, (1, 1), payoff=2 * sign)
    node = Node(BOARD, (1, 0), 1, ("fold", "call"), {0: fold, 1: call})
    mix = [.5, .5]
    if raise_option:
        node.actions += ("raise-to:200",)
        node.children[2] = Node(BOARD, (2, 2), payoff=3 * sign)
        mix = [.5, .375, .125]
    root = Node(BOARD, (0, 0), 0, ("bet-to:100",), {0: node})
    return Game(root, 2., hands, weights), {(): np.ones((2, 1)), (0,): np.tile(mix, (4, 1))}


class LockTest(unittest.TestCase):
    def test_ev_direction_and_weighting(self):
        game, p = facing(True)
        r = decision(game, p, (0,))
        for delta in (10., -10., 50., -50., 0.):
            req = locks.plan(r, action="fold", delta_pp=delta, temperature=.01)
            new, diag = solve(game, p, json.loads(json.dumps([req])), rounds=2, mode="response")
            aa, qq, zero, _ = new[0,]
            self.assertAlmostEqual((aa[0] + 2*qq[0])/3, .5 + delta/100)
            self.assertAlmostEqual(diag["targets"][0]["achieved"], .5 + delta/100)
            if 0 < abs(delta) < 50:
                self.assertGreater(qq[0], aa[0])
            for row in (aa, qq):
                self.assertAlmostEqual(row[1], 3*row[2])
            np.testing.assert_allclose(zero, [.5, .375, .125])
            self.assertNotIn("JdJh", req["rows"])

    def test_exact_response_and_unlocked_gain(self):
        game, p = bluff()
        req = locks.manual(decision(game, p, ()), {
            "AcAd": {"bet-to:100": 1.}, "QcQd": {"bet-to:100": 1.},
        })
        new, d = solve(game, p, [req], rounds=5, mode="response")
        # Facing the bet KK must call both hands, even though AA wins.
        np.testing.assert_array_equal(new[1,], [[0., 1.]])
        self.assertEqual(d["restricted"]["brBb"], [0., 0.])
        self.assertEqual(d["unlocked"]["gainBb"], [.5, 0.])
        self.assertEqual(d["unlocked"]["halfNashConvPctPot"], 12.5)
        self.assertEqual(d["rounds"], 1)
        np.testing.assert_array_equal(p[()], np.full((2, 2), .5))
        json.dumps(d, allow_nan=False)

    def test_response_compares_best_to_best(self):
        game, p = bluff()
        req = locks.manual(decision(game, p, ()), {
            "AcAd": {"check": 1.}, "QcQd": {"bet-to:100": 1.},
        })
        _, d = solve(game, p, [req], rounds=1, mode="response")
        # Baseline KK loses .25 under the supplied mix but breaks even with
        # a best response. After the lock KK gets (-1 + 2)/2 by calling QQ.
        self.assertEqual(d["responseComparison"], dict(
            seat=1, beforeBb=0., afterBb=.5, deltaBb=.5,
        ))

    def test_free_residual_and_zero_reach_lock(self):
        game, p = facing(True)
        req = locks.manual(decision(game, p, (0,)), {
            "AcAd": {"fold": .2}, "8c8d": {"call": 1.},
        })
        new, _ = solve(game, p, [req], rounds=32, mode="equilibrium")
        aa, _, zero, _ = new[0,]
        self.assertAlmostEqual(aa[0], .2)
        self.assertGreater(aa[2], .77)
        np.testing.assert_array_equal(zero, [0., 1., 0.])
        fixed, _ = solve(game, p, [req], rounds=1, mode="response")
        np.testing.assert_allclose(fixed[0,][0], [.2, .6, .2])

    def test_aggregate_best_allocation(self):
        game, p = facing()
        req = locks.aggregate(decision(game, p, (0,)), action=0, delta_pp=0)
        new, d = solve(game, p, [req], rounds=32, mode="equilibrium")
        # Optimum folds 3/4 of QQ and never folds AA. Seat 1 gets
        # (2*2 - 3*1 - 1*2)/6. Without the constraint it gets 0.
        self.assertAlmostEqual(d["restricted"]["brBb"][1], -1/6)
        self.assertAlmostEqual(d["unlocked"]["brBb"][1], 0.)
        self.assertAlmostEqual(d["targets"][0]["onReference"], .5)
        self.assertGreater(new[0,][1, 0], .73)
        self.assertLess(new[0,][0, 0], .04)
        with self.assertRaises(ValueError):
            solve(game, p, [req], rounds=1, mode="response")

    def test_aggregate_ancestor_and_changed_reach(self):
        game, p = facing()
        # A free opponent may stop betting with either hand. Freeze only
        # the same-seat ancestor, leaving the opponent free to adapt.
        game.root.actions += ("check",)
        game.root.children[1] = Node(BOARD, (0, 0), payoff=np.array([
            [-1., 1., 1., 1.], [999., 1., 1., 1.]]))
        game.root = Node(BOARD, (0, 0), 1, ("check", "bet-to:100"), {
            0: game.root, 1: Node(BOARD, (0, 1), payoff=-np.ones((2, 4)))})
        p = {(): np.tile([.9, .1], (4, 1)), (0,): np.full((2, 2), .5), (0, 0): p[0,]}
        req = locks.aggregate(decision(game, p, (0, 0)), action=0, delta_pp=10)
        new, d = solve(game, p, [req], rounds=16, mode="equilibrium")
        np.testing.assert_allclose(new[()], p[()])
        self.assertEqual(d["frozenAncestors"], [[]])
        self.assertAlmostEqual(d["targets"][0]["onReference"], .6)
        self.assertNotAlmostEqual(d["targets"][0]["achieved"], .6)
        conflict = locks.manual(decision(game, p, ()), {"AcAd": {"check": .9}})
        with self.assertRaises(ValueError):
            solve(game, p, [req, conflict], rounds=1, mode="equilibrium")

    def test_reject_invalid_batch_and_stale_report(self):
        game, p = facing()
        r = decision(game, p, (0,))
        for row in ({"AcAd": {"call": .8, "fold": .5}}, {"AcAd": {"call": .2, "fold": .3}},
                    {"JdJh": {"fold": 1}}, {"AcAd": {"raise": 1}}, {"QcQd": {"call": True}}):
            with self.assertRaises(ValueError):
                locks.manual(r, row)
        for pp, t in ((51, .1), (-51, .1), (1, 0), (1, float("nan"))):
            with self.assertRaises(ValueError):
                locks.plan(r, action=0, delta_pp=pp, temperature=t)
        req = locks.manual(r, {"QcQd": {"fold": .3}})
        game.source["prefix"] = [0, 0, "9s"]
        with self.assertRaises(ValueError):
            solve(game, p, [req], rounds=1, mode="response")
        game.source.clear()
        game.weights[0][0] = 2
        with self.assertRaises(ValueError):
            solve(game, p, [req], rounds=1, mode="response")
        game, p = bluff()
        p[()][:] = [1., 0.]
        with self.assertRaises(ValueError):
            locks.plan(decision(game, p, (1,)), action=0, delta_pp=5, temperature=.1)

    def test_equilibrium_bluff(self):
        game, p = bluff()
        new, d = solve(game, p, [], rounds=400, mode="equilibrium")
        # QQ bluffs 1/3, KK calls 2/3 at indifference.
        self.assertAlmostEqual(new[()][1, 1], 1/3, delta=.04)
        self.assertAlmostEqual(new[1,][0, 1], 2/3, delta=.04)
        self.assertLess(d["unlocked"]["halfNashConvBb"], .02)


    def test_chance_excludes_both_players_cards(self):
        turn = BOARD[:4]
        root = Node(turn, (0, 0))
        for rank in "23456789TJQKA":
            for suit in "cdhs":
                card = rank + suit
                if card in turn:
                    continue
                payoff = -1. if rank == "K" else 1.
                root.children[card] = Node(turn + (card,), (0, 0), payoff=np.array([[payoff]]))
        game = Game(root, 2., (("AcAd",), ("KcKd",)), (np.ones(1), np.ones(1)))
        _, d = solve(game, {}, [], rounds=1, mode="equilibrium")
        np.testing.assert_allclose(d["unlocked"]["brBb"], [40/44, -40/44])


    def test_full_row_lock_survives_unreachable_decision(self):
        game, p = bluff()
        stop = locks.manual(decision(game, p, ()), {
            "AcAd": {"check": 1.}, "QcQd": {"check": 1.},
        })
        fold = locks.plan(decision(game, p, (1,)), action=0, delta_pp=10, temperature=.01)
        new, d = solve(game, p, [stop, fold], rounds=17, mode="equilibrium")
        self.assertEqual(new[1,][0, 0], fold["rows"]["KcKd"]["fold"])
        self.assertAlmostEqual(d["targets"][0]["onReference"], .6)
        self.assertIsNone(d["targets"][0]["achieved"])
        self.assertEqual(d["restricted"]["gainBb"], [0., 0.])
