"""Synthetic receipts only. No worker, DLL, CUDA or historical strategy required."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import live_prices as live
from menus import B, build_input, digest, read, write
from protocol import schedule


EV32 = {29: 3, 47: 2, 75: 1, 108: 0}
EV64 = {29: 2, 47: 1, 75: 0, 108: 3}


def values(ev):
    return dict(bb_ev=ev, sb_ev=-ev, bb_br=ev+1, sb_br=1-ev, half_pct=5)


class LivePrices(unittest.TestCase):
    def test_spot_and_actual_bets(self):
        spot = live.synthetic()
        self.assertEqual(spot["board"], ["Qs", "9s", "4h"])
        self.assertEqual([spot[k] for k in ("pot", "stack", "minBet")], [2000, 9000, 100])
        a, b = map(list, spot["ranges"])
        self.assertEqual((len(a), len(b)), (32, 24))
        self.assertEqual((a[0], a[-1], b[0], b[-1]), ("7s9d", "3sQd", "5sTs", "TcQc"))
        for p in EV32:
            cfg = live.config(p)
            streets = cfg["streetMenus"]
            self.assertEqual(streets["flop"][0]["bet"], f"{p}%,jam")
            streets["flop"][0]["bet"] = "75%,jam"
            self.assertEqual(cfg, live.amounts.spec(B, B))

    def test_only_oop_prefix_no_anchor_leak(self):
        points = {p: dict(rounds=32, bb_ev=v) for p, v in EV32.items()}
        first = live.choose(points)
        self.assertEqual(first["keep32"], [29, 47])
        for point in points.values():
            point.update(sb_ev=float("nan"), train_s=-1, audit=None, future=999)
        self.assertEqual(live.choose(points), first)
        for change in (dict(rounds=64), dict(bb_ev=float("nan"))):
            with self.assertRaises(ValueError):
                live.choose({**points, 29: dict(points[29], **change)})
        del points[75]
        with self.assertRaises(ValueError):
            live.choose(points)

    def setUp(self):
        root = Path(__file__).resolve().parents[2] / "target/W2-LAB"
        root.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(dir=root)
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "batch"
        self.calls = []
        self.fault = None

    def solve(self, folder, spot, cfg, plan, *, exploratory, cancel):
        self.assertTrue(exploratory)
        self.assertEqual(cancel, self.out / "STOP")
        self.assertFalse(folder.exists())
        price = int(cfg["streetMenus"]["flop"][0]["bet"].split("%")[0])
        phase = folder.parent.name
        self.calls.append((phase, price))
        n = 32 if phase == "screen" else 64
        self.assertEqual(plan, schedule(32) if n == 32 else schedule(64, [32]))
        if n == 64:
            frozen = read(self.out / "selection.json")
            self.assertEqual(frozen["keep32"], [29, 47])
        folder.mkdir(parents=True)
        actual = live.config(75) if phase == "control" and self.fault == "game" else cfg
        write(folder / "input.json", build_input(spot, actual))
        curve = [dict(rounds=32, train_s=0.000001, **values(EV32[price]))]
        if n == 64:
            curve.append(dict(rounds=64, train_s=0.000002, **values(EV64[price])))
        audit = values(curve[-1]["bb_ev"])
        if phase == "control" and price == 29:
            if self.fault == "br":
                audit["sb_br"] += 0.01
            if self.fault == "ev":
                curve[-1]["bb_ev"] -= 0.01
        sha = digest(folder / "input.json")
        receipt = dict(inputSha256=sha, device=dict(uuid="same"), buildSha256="worker",
                       publicNodes=100, handCounts=[32, 24], algorithm=live.DCFR,
                       fp32TableBytes=123, stopReason="iteration-limit",
                       schedule=dict(curve=curve), gpu=curve[-1])
        write(folder / "receipt.json", receipt)
        if self.fault == "stop":
            cancel.touch()
        status = dict(inputSha256=sha, iterations=n, stop="iteration-limit",
                      end_to_end_s=0.00001, nodes=100)
        return audit, [], status

    def record(self, folder):
        banks = ["00"*32] * 50
        if folder.parent.name == "control" and self.fault == "bank":
            banks[49] = "01"*32
        return dict(banks=banks, strategySha256=live.seal.strategy_id(banks))

    def execute(self):
        with patch.object(live.runner, "solve", self.solve), \
             patch.object(live.runner, "validate"), patch.object(live.seal, "record", self.record):
            return live.run(self.out)

    def test_cold_order_missed_winner_and_no_reuse(self):
        self.execute()
        self.assertEqual(self.calls, [("screen", p) for p in EV32] +
                         [("promoted", 29), ("promoted", 47)] + [("control", p) for p in EV32])
        report = read(self.out / "summary.json")
        self.assertTrue(report["miss_top2"])
        self.assertEqual(report["order64"][0], 108)
        self.assertEqual(report["loss_bb"], 1)
        for key in ("quick", "full"):
            t = report[key]
            self.assertAlmostEqual(t["train_s"], 0.000008)
            self.assertAlmostEqual(t["wall_s"], t["train_s"] + t["overhead_s"])
        with self.assertRaises(FileExistsError):
            self.execute()
        self.assertEqual(len(self.calls), 10)

    def test_fail_closed(self):
        base = self.out
        for fault in ("stop", "bank", "game", "ev", "br"):
            self.fault = fault
            self.out = base / fault
            self.calls.clear()
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.execute()
            self.assertFalse((self.out / "summary.json").exists())
            if fault == "stop":
                self.assertEqual(len(self.calls), 1)


if __name__ == "__main__":
    unittest.main()
