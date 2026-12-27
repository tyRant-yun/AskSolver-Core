"""Compile a complete physical continuation of an authenticated Study."""
from dataclasses import dataclass
from math import fsum

import numpy as np

from cuda.worker.game import DECK
from study import cards, policy_views
from .contract import require
from .sequences import Seat


@dataclass
class Point:
    info: dict
    parents: tuple
    live: tuple
    deals: int
    start: int
    end: int = 0
    actions: np.ndarray | None = None


class Window:
    def __init__(self, db, header, targets, locations, cancel, *, discover=None):
        raw = db._game
        root = tuple(header["referenceRoot"])
        initial = db._position(root)
        cost = header["cost"]
        self.hands = raw.hands
        self.pot = header["rootPotCbb"] / 100
        self.weights = [np.array(w, dtype=float) for w in initial.reach]
        self.compatible = np.array([[not (a & b) for b in raw.masks[1]] for a in raw.masks[0]])
        self.base = np.outer(*self.weights) * self.compatible
        self.mass = fsum(self.base.ravel())
        require(self.mass > 0, "no compatible matchup")
        self.base /= self.mass
        self.points = {}
        self.seats = [Seat(n) for n in cost["actionCells"]]
        self.end_ids = [np.empty(cost["terminalCells"], dtype=np.intp) for _ in range(2)]
        self.pairs = [np.empty(cost["terminalCells"], dtype=np.int32) for _ in range(2)]
        self.payoff = np.empty(cost["terminalCells"])
        offset = visited = 0
        hand_index = [{h: i for i, h in enumerate(side)} for side in self.hands]
        masks = [np.asarray(x, dtype=np.uint64) for x in raw.masks]
        ranks = {}

        def walk(key, index, group, board, dead, paid, parents, depths, deals):
            nonlocal offset, visited
            visited += 1
            if visited % 256 == 1:
                policy_views._cancel(cancel)
            n = db._node(index)
            point = None
            if discover is not None and n.kind == "d":
                info = discover(key, n, board, paid)
                if info is not None:
                    locations[key] = info
            if key in locations:
                info = locations[key]
                require(info["board"] == list(board) and info["paidCbb"] == list(paid), "position mismatch")
                live = tuple((mask & dead) == 0 for mask in masks)
                point = self.points[key] = Point(info, parents, live, deals, offset)
            if n.kind == "d":
                s = n.seat
                target = targets.get(key)
                fixed = []
                if target:
                    for h, row in target["rows"].items():
                        for label, p in row.items():
                            fixed.append((hand_index[s][h], target["actions"].index(label), p))
                mix = db._strategy(group, index, dead)
                ids = self.seats[s].add(parents[s], depths[s], mix, len(n.edges), fixed)
                if point:
                    point.actions = ids
                below = list(depths)
                below[s] += 1
                for j, (move, child) in enumerate(n.edges):
                    following = list(parents)
                    following[s] = ids[:, j]
                    payments = list(paid)
                    if move > 0:
                        payments[s] = (n.amount - raw.pot)//2 + move
                        require(max(paid) < payments[s] <= raw.stack, "invalid raise-to")
                    elif move == -1:
                        payments = [max(paid)] * 2
                    elif move == -2:
                        payments = [min(paid)] * 2
                    walk(key+(j,), child, group, board, dead, payments, following, below, deals)
            elif n.kind == "c":
                require(paid[0] == paid[1] and raw.pot + sum(paid) == n.amount,
                        "deal without matched payment")
                deck = [c for c in raw.cards if not dead & (1 << c)]
                require(len(board) in (3, 4) and len(deck) == 52 - len(board) and
                        len(n.edges) == (len(deck) if group else 1), "incomplete physical deal")
                for ordinal, card in enumerate(deck):
                    next_group = group or ordinal + 1
                    child = n.edges[ordinal if group else 0][1]
                    name = DECK[card]
                    walk(key+(name,), child, next_group, board+(name,), dead | 1 << card,
                         paid, parents, depths, deals*(len(deck)-4))
            else:
                require(n.kind in ("f", "s") and paid[0] == paid[1] and
                        2*n.amount == raw.pot + sum(paid), "unmatched terminal payment")
                if n.kind == "f":
                    score = -1 if n.seat == 0 else 1
                else:
                    # Only the rank matrix is independent of *order* of the runout.
                    by_cards = frozenset(board)
                    if by_cards not in ranks:
                        ranks[by_cards] = cards.showdown(board, self.hands)
                    score = ranks[by_cards]
                mass = self.base * (n.amount / (100*deals)) * score
                if dead:
                    mass *= np.outer((masks[0] & dead) == 0, (masks[1] & dead) == 0)
                i, j = np.nonzero(mass)
                end = offset + len(i)
                for seat, hands in enumerate((i, j)):
                    self.end_ids[seat][offset:end] = parents[seat][hands]
                    self.pairs[seat][offset:end] = hands
                self.payoff[offset:end] = mass[i, j]
                offset = end
            if point:
                point.end = offset

        walk(root, initial.index, initial.group, initial.board, initial.dead, initial.paid,
             tuple(np.zeros(w, dtype=np.intp) for w in raw.widths), (0, 0), 1)
        require(visited == cost["nodes"] and self.points.keys() == locations.keys(), "incomplete window")
        if discover is not None:
            # Reuse the physical rank matrices only while compiling hand roles.
            self.ranks = ranks
        self.nodes = [self.points[k] for k in locations]
        self.end_ids = [a[:offset] for a in self.end_ids]
        self.pairs = [a[:offset] for a in self.pairs]
        self.payoff = self.payoff[:offset]
        for table in self.seats:
            table.seal()
        self.reference = [t.reference for t in self.seats]
        self.open = [t.legal(False) for t in self.seats]
        self.constrained = [t.legal(True) for t in self.seats]

    def gradient(self, seat, other):
        weight = self.payoff * other[self.end_ids[1-seat]]
        return np.bincount(self.end_ids[seat], weight if seat == 0 else -weight,
                           minlength=self.seats[seat].size)

    def realize(self, policies):
        return [s.realize(p) for s, p in zip(self.seats, policies)]

    def values(self, reach):
        return self.payoff * reach[0][self.end_ids[0]] * reach[1][self.end_ids[1]]
