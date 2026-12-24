"""Storage contract and failure modes. Run with python -B -S -m unittest study.test_store."""

from itertools import combinations
from pathlib import Path
import tempfile
import unittest

from .store import Study, write


def fixture():
    board = ["2c", "7d", "Jh", "9s", "4c"]
    deck = [r + s for r in "23456789TJQKA" for s in "cdhs" if r + s not in board]
    hands = ["".join(c) for c in combinations(deck, 2)][:123]

    def row(hand, acting):
        p = .12345678901234568
        live = hand != hands[0]
        return dict(combo=hand, reach=int(live), opponentMass=1, jointMass=int(live),
                    ev=0. if live else None, eq=p if live else None,
                    strategy=[p, 1-p] if acting else None,
                    actionEv=[p, -1.] if acting and live else None)

    def report(path):
        return dict(board=board.copy(), path=path, kind="terminal" if path else "decision",
                    actor=None if path else 0, actions=[] if path else ["check", "bet-to:100"],
                    absoluteReach=.5 if path else 1., frequencies=None if path else [.5, .5],
                    potBb=2., ev=[1., 1.], eq=[.5, .5],
                    rows=[[row(hand, not path) for hand in hands], [row(hands[-1], False)]])
    return [report([]), report([0]), report([1])]


class StorageTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "转牌.rls"

    def test_roundtrip(self):
        nodes = fixture()
        meta = {"provenance": {"说明": "独立查询", "nodes": 3}, "constraints": []}
        board = nodes[0]["board"]
        hands = [[row["combo"] for row in seat] for seat in nodes[0]["rows"]]
        digest = write(self.path, dict(meta, game=dict(
            board=tuple(board), hands=tuple(map(tuple, hands)))), reversed(nodes))
        with Study(self.path, digest) as db:
            self.assertTrue(db.verify())
            self.assertEqual(db.meta, dict(meta, game=dict(board=board, hands=hands)))
            self.assertEqual([child["path"] for child in db.children(())], [[0], [1]])
            for node in nodes:
                path = node["path"]
                summary = {k: v for k, v in node.items() if k != "rows"}
                self.assertEqual(db.summary(path), summary)
                for seat, rows in enumerate(node["rows"]):
                    for start in (0, 1, 99, 100, 122, 123, 150):
                        self.assertEqual(db.page(path, seat, start), dict(
                            summary, seat=seat, start=start, total=len(rows), rows=rows[start:start+100]))
            page = db.page([], 0)
            page["rows"][0]["strategy"][0] = -1
            page["board"].clear()
            self.assertEqual(db.page((), 0)["rows"], nodes[0]["rows"][0][:100])
            self.assertEqual(db.summary([])["board"], nodes[0]["board"])
            for args in (([False], 0), ((), True), ([], 0, -1), ([], 0, .5), ([], 2)):
                with self.assertRaises(ValueError):
                    db.page(*args)
            with self.assertRaises(KeyError):
                db.summary((3,))
        with self.assertRaises(ValueError):
            db.page([], 0)

    def test_rejects_incomplete_and_ambiguous_data(self):
        for mutation in (
            lambda n: n.clear(),
            lambda n: n.append(n[0]),
            lambda n: n.pop(),
            lambda n: n[1].update(path=[False]),
            lambda n: n[1]["board"].reverse(),
            lambda n: n[0].update(kind="chance", actor=None, actions=[], frequencies=None,
                                  board=["2c", "7d", "Jh", "9s"], rows=n[1]["rows"]),
            lambda n: n[2]["rows"].pop(),
            lambda n: n[2]["rows"][0].pop(),
            lambda n: n[1]["rows"][0].reverse(),
            lambda n: n[0]["rows"][0][1].update(ev=float("nan")),
            lambda n: n[0]["rows"][0][1].update(actionEv=[0.]),
            lambda n: n[0]["rows"][0][1].update(strategy=[0., 0.]),
            lambda n: n[0]["rows"][0][1].pop("jointMass"),
        ):
            nodes = fixture()
            mutation(nodes)
            with self.assertRaises(ValueError):
                write(self.path, {}, nodes)
            self.assertEqual(list(self.path.parent.iterdir()), [])
        for meta in (None, {"value": [float("inf")]}, {"alias": {1: "a", "1": "b"}},
                     {"game": {"board": []}}, {"game": {"hands": [[], []]}},
                     {"provenance": {"nodes": 4}}):
            with self.assertRaises(ValueError):
                write(self.path, meta, fixture())

    def test_probability_and_joint_mass_contract(self):
        for index, mutate in enumerate((
            lambda n: n[0]["rows"][0][1].update(eq=1.2),
            lambda n: n[0]["rows"][0][1].update(jointMass=2.),
            lambda n: n[0].update(eq=[-.1, .5]),
            lambda n: n[0].update(absoluteReach=1.1),
        )):
            with self.subTest(mutate=mutate):
                nodes = fixture()
                mutate(nodes)
                with self.assertRaises(ValueError):
                    write(self.path.with_name(f'bad-{index}.rls'), {}, nodes)
        nodes = fixture()
        for node in nodes:
            node["rows"][0][1].update(reach=.5, opponentMass=6., jointMass=3.)
        with Study(self.path, write(self.path, {}, nodes)) as db:
            self.assertTrue(db.verify())

    def test_unreachable_deals_are_required(self):
        turn = ["2c", "7d", "Jh", "9s"]
        row = dict(combo="AcAd", reach=0., opponentMass=0., jointMass=0.,
                   eq=None, ev=None, strategy=None, actionEv=None)
        root = dict(board=turn, path=[], kind="chance", actor=None, actions=[],
                    absoluteReach=0., frequencies=None, potBb=2., ev=[None, None],
                    eq=[None, None], rows=[[row], [dict(row, combo="5s5c")]])
        cards = [r+s for r in "23456789TJQKA" for s in "cdhs" if r+s not in turn]
        nodes = [root] + [dict(root, board=turn+[c], path=[c], kind="terminal") for c in cards]
        with self.assertRaises(ValueError):
            write(self.path, {}, nodes[:-1])
        with Study(self.path, write(self.path, {}, reversed(nodes))) as db:
            self.assertEqual([child["path"][0] for child in db.children([])], cards)
            self.assertIsNone(db.page(["Ac"], 0)["rows"][0]["ev"])

    def test_publication(self):
        def aborted():
            yield fixture()[0]
            raise RuntimeError("producer failed")

        with self.assertRaises(RuntimeError):
            write(self.path, {}, aborted())
        self.assertEqual(list(self.path.parent.iterdir()), [])

        def concurrent():
            yield from fixture()
            self.assertFalse(self.path.exists())
            self.path.write_bytes(b"other writer")

        for reports in (concurrent(), fixture()):
            with self.assertRaises(FileExistsError):
                write(self.path, {}, reports)
            self.assertEqual(self.path.read_bytes(), b"other writer")

    def test_authenticated_index_and_lazy_blocks(self):
        digest = write(self.path, {}, fixture())
        original = self.path.read_bytes()
        for wrong in (None, "", "a" * 64):
            with self.assertRaises(ValueError):
                Study(self.path, wrong)
        for bad in (original[:-1], original[1:], original + b"x",
                    original[:-17] + b"!" + original[-16:]):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                Study(self.path, digest)
        self.path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        with Study(self.path, digest) as db:
            self.assertEqual(db.page((), 0, 100)["total"], 123)
            with self.assertRaises(ValueError):
                db.page((), 0)
            with self.assertRaises(ValueError):
                db.verify()


if __name__ == "__main__":
    unittest.main()
