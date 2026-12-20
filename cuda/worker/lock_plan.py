"""Validate Study locks and compile just the affected physical information sets."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import accumulate
from math import fsum, isfinite
import re

import reader
from game import DECK, HERE, check, compatible, exact, loads

FORMAT = "riverline-gpu-locks/1"
W4 = "alternating-dcfr-1.5-0-3-f32/1"
TOL = 2e-6


def digest(value):
    check(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA-256")
    return value


def read_locks(path, input_sha):
    check(path.stat().st_size <= 16 << 20, "oversize lock file")
    raw = path.read_bytes()
    check(len(raw) <= 16 << 20, "oversize lock file")
    data = loads(raw.decode())
    exact(data, ("format", "inputSha256", "referenceManifestSha256", "requests"))
    check(data["format"] == FORMAT and data["inputSha256"] == input_sha, "lock input mismatch")
    ref = digest(data["referenceManifestSha256"])
    req = data["requests"]
    check(type(req) is list and 1 <= len(req) <= 1024, "expected 1..1024 lock requests")
    return req, dict(format=FORMAT, locksSha256=sha256(raw).hexdigest(),
                     referenceManifestSha256=ref, mode="equilibrium")


def reference(fp, expected, input_sha):
    # Load the historical W4 reader privately, leaving the standard reader alone.
    try:
        game, tree, meta = reader.metadata(fp, expected)
    except ValueError as exc:
        if str(exc) != "inconsistent archive":
            raise
        spec = spec_from_file_location("_w4_lock_reader", HERE / "reader.py")
        w4 = module_from_spec(spec)
        spec.loader.exec_module(w4)
        w4.DCFR = W4
        game, tree, meta = w4.metadata(fp, expected)
        check(meta["algorithm"] == W4, "unsupported reference algorithm")
    check(meta["inputSha256"] == input_sha, "reference input mismatch")
    return game, tree, meta["algorithm"]


def number(x):
    check(type(x) in (float, int) and isfinite(x), "expected finite number")
    return x


def labels(n):
    verb = "raise-to" if n.edges[0][0] == -2 else "bet-to"
    return [{-2: "fold", -1: "call", 0: "check"}[m] if m <= 0 else f"{verb}:{m}"
            for m, _ in n.edges]


@dataclass
class Decision:
    group: int
    index: int
    node: object
    board: list
    reach: list
    mix: list | None

    def weights(self, game):
        s = self.node.seat
        hands, other = game.masks[s], game.masks[1-s]
        weights = self.reach[1-s]
        opp = compatible(hands, other, weights)
        # Resolve cancellation near zero before classifying a hand as free
        # of the aggregate budget. No tiny artificial mass on blocked pairs.
        threshold = fsum(weights) * 1e-12
        for i, h in enumerate(hands):
            if self.reach[s][i] and opp[i] <= threshold:
                opp[i] = fsum(w for m, w in zip(other, weights) if not h & m)
        mass = [x * y for x, y in zip(self.reach[s], opp, strict=True)]
        total = fsum(mass)
        return [x / total for x in mass] if total > 0 else None


def walk(game, tree, path, fp):
    """Yield decisions, including the requested leaf. Apply both blockers on deals."""
    check(type(path) is list and len(path) <= 24, "invalid path")
    bases = list(accumulate(reader.bank_sizes(tree), initial=0)) if fp else None
    group = index = 0
    board = game.spec["board"]
    reach = game.weights.copy()
    cards = game.cards.copy()
    for depth in range(len(path) + 1):
        n = tree.trunk[index] if not group else tree.group[index - tree.ntrunk]
        if n.kind == "d":
            mix = reader.strategy(fp, tree, bases, group, index, n) if fp else None
            yield tuple(path[:depth]), Decision(group, index, n, board, reach.copy(), mix)
            if depth == len(path):
                return
            a = path[depth]
            check(type(a) is int and 0 <= a < len(n.edges), "illegal action")
            if mix:
                reach[n.seat] = [w * row[a] if row else 0.
                                 for w, row in zip(reach[n.seat], mix, strict=True)]
            index = n.edges[a][1]
        else:
            check(n.kind == "c" and depth < len(path), "expected a decision path")
            c = DECK.index(path[depth])
            j = cards.index(c)
            board = board + [DECK[c]]
            cards.remove(c)
            if not group:
                group, j = j + 1, 0
            index = n.edges[j][1]
            reach = [[0. if mask & (1 << c) else w for mask, w in zip(side, ws)]
                     for side, ws in zip(game.masks, reach)]


@dataclass
class Rule:
    decision: Decision
    rows: dict
    target: int = -1
    frequency: float = 0.
    mass: list | None = None

    def addresses(self, tree):
        d = self.decision
        s = d.node.seat
        width = tree.widths[s]
        if not d.group:
            return d.node.offset, width, range(width)
        _, _, maps, inverse = tree.infos[d.group - 1]
        slot = tree.keys[d.index]
        base, packed = maps[s][2 * slot:2 * slot + 2]
        ordinal, pitch = divmod(packed, 65536)
        return base, pitch, inverse[s][ordinal * width:(ordinal + 1) * width]

    def size(self):
        n = len(self.rows)
        k = len(self.decision.node.edges)
        # child offsets, [hand, live] pairs, fixed values, free regrets
        return 4 * (k + 2*n + 2*k*n) + (8 * (4*n + 1) if self.mass else 0)


def compile_rules(game, tree, requests, fp=None):
    rules, frozen = {}, {}
    for r in requests:
        kind = r["kind"]
        check(kind in ("manual", "plan", "aggregate"), "unknown lock type")
        keys = ["path", "kind", "actor", "board", "actions", "reportSha256"]
        if kind != "manual":
            keys.extend(("reference", "target", "deltaPp", "action"))
        if kind != "aggregate":
            keys.append("rows")
        if kind == "plan":
            keys.append("temperature")
            check(number(r["temperature"]) > 0, "invalid temperature")
        exact(r, keys)
        digest(r["reportSha256"])
        *ancestors, (path, d) = walk(game, tree, r["path"], fp)
        s = d.node.seat
        actions = labels(d.node)
        check(type(r["actor"]) is int and s == r["actor"] and d.board == r["board"]
              and actions == r["actions"], "lock decision mismatch")
        check(path not in rules, "duplicate decision")
        legal = {hand: i for i, hand in enumerate(game.hands[s])
                 if hand[:2] not in d.board and hand[2:] not in d.board}
        if kind != "manual":
            check(fp and len(actions) > 1, "frequency locks require --reference and alternatives")
            j = actions.index(r["action"])
            mass = d.weights(game)
            check(mass, "no joint reach")
            ref = fsum(mass[i] * d.mix[i][j] for i in legal.values())
            target = number(r["target"])
            check(0 <= target <= 1 and abs(ref - number(r["reference"])) <= 1e-9
                  and abs(target - ref - number(r["deltaPp"]) / 100) <= 1e-9,
                  "reference or target mismatch")
        if kind == "aggregate":
            for prefix, previous in ancestors:
                if previous.node.seat == s:
                    frozen[prefix] = Rule(previous, {i: row for i, row in enumerate(previous.mix)
                                                     if row is not None})
            rows = {i: [target if a == j else -1. for a in range(len(actions))]
                    for i in legal.values()}
            rules[path] = Rule(d, rows, j, target, mass)
            continue
        check(type(r["rows"]) is dict and r["rows"], "missing lock rows")
        rows = {}
        for combo, fixed in r["rows"].items():
            check(combo in legal, "unknown or blocked combo")
            check(type(fixed) is dict and fixed and fixed.keys() <= set(actions), "invalid action")
            check(all(0 <= number(x) <= 1 for x in fixed.values()), "invalid probability")
            total = fsum(fixed.values())
            full = len(fixed) == len(actions)
            check(total <= 1 + 1e-12 and (not full or abs(total - 1) <= 1e-12)
                  and (kind != "plan" or full), "infeasible row")
            rows[legal[combo]] = [fixed.get(a, -1.) for a in actions]
        if kind == "plan":
            check(len(rows) == len(legal) and
                  abs(fsum(mass[i] * row[j] for i, row in rows.items()) - target) <= 1e-9,
                  "plan does not cover all legal rows or misses target")
        rules[path] = Rule(d, rows)
    check(not rules.keys() & frozen.keys(), "aggregate conflicts with same-seat ancestor")
    return {**rules, **frozen}, [list(path) for path in frozen]


def validate_output(fp, game, tree, rules, requests):
    """Validate persisted policies and distinguish reference from final reach."""
    targets = {tuple(r["path"]): r for r in requests if "target" in r}
    results = []
    for path, rule in rules.items():
        *_, (_, out) = walk(game, tree, list(path), fp)
        if rule.target < 0:
            for hand, row in rule.rows.items():
                for x, p in zip(row, out.mix[hand], strict=True):
                    check(x < 0 or abs(x - p) <= TOL, "saved row violates lock")
        if path in targets:
            r = targets[path]
            j = r["actions"].index(r["action"])

            def frequency(weights):
                if weights is None:
                    return None
                return fsum(w * row[j] for w, row in zip(weights, out.mix) if row)

            actual = frequency(rule.decision.weights(game))
            check(abs(actual - r["target"]) <= TOL, "saved reference frequency drift")
            results.append(dict(path=r["path"], kind=r["kind"], action=r["action"],
                                reference=r["reference"], target=r["target"],
                                onReference=actual, achieved=frequency(out.weights(game))))
    return results
