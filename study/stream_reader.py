"""Random-access Study reports over the common physical template."""
from __future__ import annotations

from array import array
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from math import fsum, isfinite, isclose
from pathlib import Path

from cuda.worker import game

from .blocks import Blocks
from .public_tree import study_game, study_tree


# Same relative cutoff as the producer's blocker subtraction in measure().
_TINY = 1e-5


@dataclass(slots=True)
class _Position:
    group: int
    index: int  # global worker template index, including trunk
    board: tuple
    dead: int
    paid: tuple  # contributions in cbb since the flop
    reach: list
    mix: list | None


@dataclass(slots=True)
class _Report:
    summary: dict
    position: _Position
    opponents: list
    joint: list
    values: array | None = None
    action_ev: array | None = None


def _opponents(left, right, weights, dead):
    """Exclude board blockers, even for hands with zero strategy reach."""
    masses = game.compatible(left, right, weights)
    # Subtracting both card totals can leave a positive rounding residual
    # when every opponent clashes. Re-sum only cancellation-prone rows.
    threshold = fsum(weights) * _TINY
    live = None
    for i, hand in enumerate(left):
        if hand & dead:
            masses[i] = 0.
        elif threshold and masses[i] <= threshold:
            if live is None:
                live = [(m, w) for m, w in zip(right, weights) if w]
            masses[i] = fsum(w for m, w in live if not m & hand)
    return masses


def _actions(node):
    verb = "raise-to" if node.edges[0][0] == -2 else "bet-to"
    names = {0: "check", -1: "call", -2: "fold"}
    return [names[move] if move <= 0 else f"{verb}:{move}" for move, _ in node.edges]


class StreamStudy:
    """Keep only the templates, selected path prefixes and recent reports."""

    def __init__(self, path, digest, *, backend=None):
        if backend is None and Path(path).is_file():
            with open(path, "rb") as fp:
                if fp.read(8) == b"RLSTUDY3":
                    from .physical import PhysicalBlocks
                    backend = PhysicalBlocks
        self._blocks = (backend or Blocks)(path, digest)
        try:
            self.meta = self._blocks.meta
            if self.meta.get("currency") != "bb" or any(
                    not isinstance(self.meta.get(k), str) or not self.meta[k].strip()
                    for k in ("gameId", "contextId")):
                raise ValueError("invalid study identity or currency")
            try:
                self._game = study_game(deepcopy(self.meta["spec"]))
            except (KeyError, TypeError) as exc:
                raise ValueError("invalid study game") from exc
            self._tree = study_tree(self._game, template_guard=getattr(self._blocks, 'template_guard', None))
            if backend:
                self._blocks.bind(self._game, self._tree)
            masks, weights = self._game.masks, self._game.weights
            self._initial = game.joint(masks, weights)
            if self._initial <= _TINY * fsum(weights[0]) * fsum(weights[1]):
                compatible = _opponents(*masks, weights[1], 0)
                self._initial = fsum(w * m for w, m in zip(weights[0], compatible))
                if not self._initial:
                    raise ValueError("no compatible matchup")
            self._width = sum(self._game.widths)
            self._offsets = []
            for nodes, groups in ((self._tree.trunk, (0,)), (self._tree.group, range(1, self._tree.groups+1))):
                # S2 action planes use template order. Worker node.offset
                # addresses a different (postorder, packed) policy bank.
                offset = 0
                for n in nodes:
                    self._offsets.append(offset)
                    if n.kind == "d":
                        offset += len(n.edges) * self._game.widths[n.seat]
                for group in groups:
                    if (self._blocks.size(group, "values") != len(nodes) * 2 * self._width
                            or self._blocks.size(group, "strategies") != offset
                            or self._blocks.size(group, "action_ev") != offset):
                        raise ValueError("study plane size mismatch")
            self._position = lru_cache(32)(self._locate)
            self._strategy_report = lru_cache(16)(self._describe_strategy)
            self._report = lru_cache(16)(self._describe)
            self._action_ev = lru_cache(8)(self._read_actions)
        except BaseException:
            self._blocks.close()
            raise

    def _node(self, i):
        t = self._tree
        return t.trunk[i] if i < t.ntrunk else t.group[i - t.ntrunk]

    def _read(self, group, name, offset, count):
        data = self._blocks.read(group, name, offset, count)
        if len(data) != count or not all(map(isfinite, data)):
            raise ValueError(f"invalid {name} plane")
        return data

    def _strategy(self, group, i, dead):
        n = self._node(i)
        if n.kind != "d":
            return None
        width = self._game.widths[n.seat]
        k = len(n.edges)
        data = self._read(group, "strategies", self._offsets[i], k * width)
        if min(data) < 0:
            raise ValueError("negative strategy")
        rows = []
        for j, mask in enumerate(self._game.masks[n.seat]):
            if mask & dead:
                rows.append(None)
            else:
                row = data[j::width]
                total = fsum(row)
                rows.append([v / total for v in row] if total else [1 / k] * k)
        return rows

    def _locate(self, path):
        raw = self._game
        if not path:
            return _Position(0, 0, tuple(raw.spec["board"]), 0, (0, 0),
                             raw.weights, self._strategy(0, 0, 0))
        p = self._position(path[:-1])
        n = self._node(p.index)
        step = path[-1]
        group, board, dead, paid = p.group, p.board, p.dead, p.paid
        if n.kind == "c":
            if step not in game.DECK or step in board:
                raise ValueError("expected a legal board card")
            card = game.DECK.index(step)
            ordinal = [c for c in raw.cards if not dead & (1 << c)].index(card)
            if not group:
                group, ordinal = ordinal + 1, 0
            i = n.edges[ordinal][1]
            board += (step,)
            dead |= 1 << card
            reach = [[0. if m & dead else w for m, w in zip(side, ws)]
                     for side, ws in zip(raw.masks, p.reach)]
        else:
            if n.kind != "d" or type(step) is not int or not 0 <= step < len(n.edges):
                raise ValueError("expected a legal action index")
            move, i = n.edges[step]
            reach = p.reach.copy()
            reach[n.seat] = [w * row[step] if row else 0.
                             for w, row in zip(reach[n.seat], p.mix)]
            if move > 0:
                target = (n.amount - raw.pot) // 2 + move
                paid = (target, paid[1]) if n.seat == 0 else (paid[0], target)
            elif move == -1:
                paid = (max(paid),) * 2
            elif move == -2:
                paid = (min(paid),) * 2
        return _Position(group, i, board, dead, paid, reach, self._strategy(group, i, dead))

    def _describe_strategy(self, path):
        p = self._position(path)
        n = self._node(p.index)
        masks = self._game.masks
        opponents = [_opponents(masks[s], masks[1-s], p.reach[1-s], p.dead) for s in (0, 1)]
        joint = [[w * o for w, o in zip(ws, opp)] for ws, opp in zip(p.reach, opponents)]
        mass = fsum(joint[0])
        chance = (1, 45, 1980)[len(p.board)-3] if len(self._game.board) == 3 else (44 if p.group else 1)
        actor = n.seat if n.kind == "d" else None
        actions = _actions(n) if actor is not None else []
        frequencies = None
        if actor is not None and mass:
            weights = joint[actor]
            total = fsum(weights)
            frequencies = [fsum(w * row[a] for w, row in zip(weights, p.mix) if w) / total
                           for a in range(len(actions))]
        summary = dict(gameId=self.meta["gameId"], path=list(path), board=list(p.board),
                       kind={"d": "decision", "c": "chance"}.get(n.kind, "terminal"),
                       actor=actor, actions=actions, potBb=(self._game.pot + sum(p.paid)) / 100,
                       absoluteReach=mass / self._initial / chance if path else 1.,
                       frequencies=frequencies, ev=[None, None], eq=[None, None])
        return _Report(summary, p, opponents, joint)

    def _describe(self, path):
        strategy = self._strategy_report(path)
        p = strategy.position
        n = self._node(p.index)
        local = p.index - (self._tree.ntrunk if p.group else 0)
        size = 2 * self._width
        read_node = getattr(self._blocks, "node_values", None)
        action_ev = None
        if read_node is None:
            values = self._read(p.group, "values", local * size, size)
        else:
            # Physical banks are one decode unit. Extract tiny node value/action
            # slices together, even when a whole bank cannot be retained in LRU.
            count = len(n.edges)*self._game.widths[n.seat] if n.kind == "d" else 0
            values, action_ev = read_node(p.group, local*size, size,
                                           self._offsets[p.index], count)
            if (len(values) != size or not all(map(isfinite, values)) or
                    (count and (action_ev is None or len(action_ev) != count or not all(map(isfinite, action_ev))))):
                raise ValueError("invalid node value plane")

        def means(offset):
            result = []
            for weights in strategy.joint:
                total = fsum(weights)
                result.append(fsum(w * values[offset + j] for j, w in enumerate(weights))
                              / total if total else None)
                offset += len(weights)
            return result

        summary = dict(strategy.summary, ev=means(0),
                       eq=[None, None] if n.kind == "f" else means(self._width))
        return _Report(summary, p, strategy.opponents, strategy.joint, values, action_ev)

    def strategy_summary(self, path):
        r = self._strategy_report(self._key(path))
        return dict(deepcopy(r.summary), valueStatus="stored-deferred")

    def strategy_page(self, path, seat, start=0):
        return self._page(path, seat, start, strategy_only=True)

    def _read_actions(self, group, i):
        n = self._node(i)
        return self._read(group, "action_ev", self._offsets[i],
                          len(n.edges) * self._game.widths[n.seat])

    def _key(self, path):
        # Validate types before cache lookup: False and 0 have equal hashes.
        if self._blocks is None:
            raise ValueError("closed study")
        if (type(path) not in (list, tuple) or len(path) > 24
                or any(type(step) not in (int, str) for step in path)):
            raise ValueError("invalid path")
        return tuple(path)

    def summary(self, path):
        return deepcopy(self._report(self._key(path)).summary)

    def chance_menu(self, path):
        """Physical deal probabilities from parent reach; no child strategy/value reads."""
        key = self._key(path)
        p = self._position(key)
        if self._node(p.index).kind != "c" or len(p.board) not in (3, 4):
            raise ValueError("expected a chance node")
        masks = self._game.masks
        joint = [[w * o for w, o in zip(ws, _opponents(masks[s], masks[1-s],
                  p.reach[1-s], p.dead))]
                 for s, ws in enumerate(p.reach)]
        mass = fsum(joint[0])
        if not isclose(mass, fsum(joint[1]), rel_tol=1e-9):
            raise ValueError("inconsistent compatible mass")
        blocked = [[] for _ in game.DECK]
        for side, weights in zip(masks, joint):
            for hand, weight in zip(side, weights):
                if weight:
                    blocked[(hand & -hand).bit_length() - 1].append(weight)
                    blocked[hand.bit_length() - 1].append(weight)
        deals = 52 - len(p.board) - 4
        cards = []
        for i, card in enumerate(game.DECK):
            if card in p.board:
                continue
            probability = None
            if mass:
                alive = mass - fsum(blocked[i])
                if alive <= mass * _TINY:
                    # Marginal subtraction is unstable when almost all pairs
                    # block this card. Recompute its remaining compatible mass.
                    dead = p.dead | (1 << i)
                    w1 = [0. if h & dead else w for h, w in zip(masks[1], p.reach[1])]
                    opp = _opponents(masks[0], masks[1], w1, dead)
                    alive = fsum(w * o for w, o in zip(p.reach[0], opp))
                probability = (alive / mass) / deals
            cards.append(dict(card=card, probability=probability))
        if mass and not isclose(fsum(c["probability"] for c in cards), 1., rel_tol=1e-9):
            raise ValueError("chance menu does not conserve reach")
        chance = (1, 45, 1980)[len(p.board)-3] if len(self._game.board) == 3 else (44 if p.group else 1)
        absolute = mass / self._initial / chance if key else 1.
        return dict(schema="chance-menu/1", gameId=self.meta["gameId"], path=list(key),
                    board=list(p.board), absoluteReach=absolute,
                    probabilityStatus="known" if mass else "unreachable", cards=cards)

    def children(self, path):
        key = self._key(path)
        p = self._position(key)
        n = self._node(p.index)
        if n.kind == "c":
            steps = [card for card in game.DECK if card not in p.board]
        else:
            steps = range(len(n.edges))
        return [self.summary(key + (step,)) for step in steps]

    def page(self, path, seat, start=0):
        return self._page(path, seat, start, strategy_only=False)

    def _page(self, path, seat, start, *, strategy_only):
        if type(seat) is not int or seat not in (0, 1) or type(start) is not int or start < 0:
            raise ValueError("invalid seat or offset")
        report = (self._strategy_report if strategy_only else self._report)(self._key(path))
        p = report.position
        actor = report.summary["actor"] == seat
        total = self._game.widths[seat]
        offset = self._game.widths[0] if seat else 0
        rows = []
        for j in range(start, min(total, start + 100)):
            mass = report.joint[seat][j]
            row = p.mix[j] if actor else None
            action_ev = None
            if not strategy_only and mass and actor:
                actions = report.action_ev
                if actions is None:
                    actions = self._action_ev(p.group, p.index)
                action_ev = actions[j::total].tolist()
            rows.append(dict(
                combo=self._game.hands[seat][j], reach=p.reach[seat][j],
                opponentMass=report.opponents[seat][j], jointMass=mass,
                ev=report.values[offset + j] if mass and not strategy_only else None,
                eq=report.values[self._width + offset + j]
                if mass and not strategy_only and report.summary["eq"][seat] is not None else None,
                strategy=row.copy() if row else None, actionEv=action_ev))
        result = dict(deepcopy(report.summary), seat=seat, start=start, total=total, rows=rows)
        if strategy_only:
            result["valueStatus"] = "stored-deferred"
        return result

    def verify(self):
        if self._blocks is None:
            raise ValueError("closed study")
        return self._blocks.verify()

    def close(self):
        if self._blocks is not None:
            self._position.cache_clear()
            self._strategy_report.cache_clear()
            self._report.cache_clear()
            self._action_ev.cache_clear()
            self._position = self._strategy_report = self._report = self._action_ev = None
            self._blocks.close()
            self._blocks = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


STORED_VALUE_PROTOCOL = "stored-values/1"


class _StrategyOnly:
    def __init__(self, db):
        self.db, self.meta = db, db.meta

    def summary(self, path):
        return self.db.strategy_summary(path)

    def page(self, path, seat, start=0):
        return self.db.strategy_page(path, seat, start)


def supports_stored_strategy(db):
    return isinstance(db, StreamStudy) and db.meta.get("analysisProfile") != "fixed-policy-lazy/1"


def strategy_query(db, op, path, seat=0):
    """Navigation-only valued stream query; never substitutes uncomputed EV."""
    from . import reports
    if not supports_stored_strategy(db):
        raise ValueError("strategy-only operation requires a valued stream")
    if op not in ("strategy-node", "strategy-range"):
        raise ValueError("unsupported strategy operation")
    session = getattr(db._blocks, "policy_session", nullcontext)
    with session():
        facade = _StrategyOnly(db)
        return (reports.node(facade, path) if op == "strategy-node" else
                reports.range_report(facade, path, seat))
