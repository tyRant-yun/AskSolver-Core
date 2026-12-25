"""Exact navigation-only chance probabilities, independent of values."""

from itertools import combinations
from contextlib import nullcontext
import json
from math import fsum
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cuda.worker import game
from study import reports
from study.stream_reader import StreamStudy, _Position
from study.store import open_study
from study.policy_archive import open_policy
from study.policy_views import strategy_query
from study.replay import Replay


def mask(a, b):
    return (1 << a) | (1 << b)


class ChanceMenu(unittest.TestCase):
    def test_independent_pair_oracle(self):
        board = tuple(game.DECK[j] for j in (0, 1, 2, 3))
        pairs = list(combinations(range(4, 12), 2))
        rng = random.Random(24)
        for case in range(20):
            masks = [[mask(*h) for h in rng.sample(pairs, 9)] for _ in range(2)]
            reach = [[rng.choice((0., 1e-17, 0.01, 0.2, 1.)) for _ in side] for side in masks]
            if case == 0:  # complete clash / zero joint mass
                masks, reach = [[mask(4, 5)], [mask(4, 6)]], [[1.], [1.]]
            elif case == 1:  # almost every compatible pair blocks card 4
                masks = [[mask(4, 5), mask(7, 8)], [mask(9, 10)]]
                reach = [[1., 1e-17], [1.]]
            elif case == 2:  # actual zero probability for required blockers
                masks, reach = [[mask(4, 5)], [mask(7, 8)]], [[1.], [1.]]
            elif case == 3:  # tiny but positive reach, not zero
                masks, reach = [[mask(4, 5)], [mask(7, 8)]], [[1e-12], [1e-12]]
            compatible = [(a|b, x*y) for a,x in zip(masks[0],reach[0])
                          for b,y in zip(masks[1],reach[1]) if not a&b]
            mass = fsum(w for _,w in compatible)
            db = StreamStudy.__new__(StreamStudy)
            db._blocks, db._game = True, SimpleNamespace(masks=masks, board=range(3))
            db._initial, db.meta = 1., {"gameId":"physical"}
            db._node = lambda _: SimpleNamespace(kind="c")
            db._position = lambda _: _Position(1, 1, board, 1<<3, (0,0), reach, None)
            result = db.chance_menu([0,game.DECK[3]])
            self.assertEqual(result["probabilityStatus"],"known" if mass else "unreachable")
            cards = result["cards"]
            self.assertEqual([c["card"] for c in cards],game.DECK[4:])
            for i, c in enumerate(cards,4):
                want = None if not mass else fsum(w for h,w in compatible if not h&(1<<i))/mass/44
                if want is None:
                    self.assertIsNone(c["probability"])
                else:
                    self.assertAlmostEqual(c["probability"],want,delta=max(1e-28,abs(want)*1e-9))
            if mass:
                self.assertAlmostEqual(fsum(c["probability"] for c in cards),1,places=12)

    @unittest.skipUnless(os.environ.get("CHANCE_QA_PROFILES"),"public frozen cube not supplied")
    def test_actual_historical_and_lazy_archives(self):
        root = Path(os.environ["CHANCE_QA_PROFILES"])
        for version in ("base","new"):
            for mode in ("full","standard","compact","policy"):
                with self.subTest(version=version,mode=mode):
                    directory=root/version
                    receipt=json.loads((directory/(mode+".json")).read_text())
                    opener=open_policy if mode=="policy" else open_study
                    full = (lambda db,path: strategy_query(db,"chance",path)) if mode=="policy" else reports.chance
                    paths=[[0,0],[0,0,"2c",0,0]]
                    for path in paths:
                        # 3 fresh readers, no training. Warm OS cache; timings
                        # include only report work, not open/HTTP/UI.
                        times=[[],[],[]]; counts=[]
                        for rep in range(3):
                            with opener(directory/(mode+".rls"),receipt["manifestSha256"]) as db:
                                raw=[]
                                if mode!="policy":
                                    original=db._blocks._raw
                                    def track(key):
                                        raw.append(key)
                                        return original(key)
                                else:
                                    original=db._blocks._raw_chunk
                                    track=lambda *a,**kw: (raw.append(a),original(*a,**kw))[1]
                                name="_raw_chunk" if mode=="policy" else "_raw"
                                decision_guard=nullcontext()
                                if mode=="policy":
                                    read_decision=db._blocks.decision
                                    def decision(group,index,node):
                                        self.assertEqual(node.card,-1,"child policy bank addressed")
                                        return read_decision(group,index,node)
                                    decision_guard=patch.object(db._blocks,"decision",side_effect=decision)
                                # Fail immediately on any child-bank read or replay.
                                with decision_guard,patch.object(db._blocks,name,side_effect=track),patch.object(Replay,"run",side_effect=AssertionError("chance menu replay")):
                                    t=perf_counter();actual=reports.chance_menu(db,path);times[0].append(1000*(perf_counter()-t))
                                    n=len(raw);t=perf_counter();warm=reports.chance_menu(db,path);times[1].append(1000*(perf_counter()-t))
                                    self.assertEqual(actual,warm)
                                    self.assertEqual(len(raw),n)
                                    if mode!="policy":
                                        expected={(0,0)}
                                        if len(path)==5:
                                            expected.add((db._position(tuple(path)).group,0))
                                        self.assertLessEqual(set(raw),expected)
                                    counts.append(n)
                            with opener(directory/(mode+".rls"),receipt["manifestSha256"]) as db:
                                t=perf_counter();old=full(db,path);times[2].append(1000*(perf_counter()-t))
                                self.assertEqual(actual["absoluteReach"],old["node"]["absoluteReach"])
                                self.assertEqual([c["card"] for c in actual["cards"]],[c["card"] for c in old["cards"]])
                                for a,b in zip(actual["cards"],old["cards"]):
                                    if b["probability"] is None:self.assertIsNone(a["probability"])
                                    else:self.assertAlmostEqual(a["probability"],b["probability"],places=12)
                        print(json.dumps(dict(version=version,mode=mode,street=len(path),readCounts=counts,
                                              coldMs=times[0],warmMs=times[1],oldMs=times[2],
                                              medians=list(map(median,times)))))
