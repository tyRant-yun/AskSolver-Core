"""Frozen no-rake HU flop game, with explicit resident betting semantics."""

import json
import re
from array import array
from dataclasses import dataclass
from math import fsum
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]
STREETS = ("flop", "turn", "river")
MIB = 1 << 20
LIMIT, RESERVE, RUNTIME = 10240 * MIB, 512 * MIB, 384 * MIB
VERSION = "riverline-resident-flop/1"
CAPPED_VERSION = "riverline-resident-flop/2"
# FP32 only. At 512 rounds the maximum linear sum is 131328, beyond
# binary16 but exactly representable in our full-width accumulator.
MAX_ROUNDS = 512
# Opt-in delayed averaging for research. T(T+1)/2 < 2**24 at T=4096.
MAX_DELAYED = 4096
MAX_CHECKPOINTS = 64
MAX_TIMEOUT_SECONDS = 86_400


def round_limit(delay, dcfr):
    return MAX_DELAYED if delay or dcfr else MAX_ROUNDS


def valid_delay(delay, rounds):
    return type(delay) is int and 0 <= delay <= MAX_ROUNDS and delay < rounds


def check(valid, why):
    if not valid:
        raise ValueError(why)


def exact(obj, keys):
    check(type(obj) is dict and obj.keys() == set(keys), f"expected fields {keys}")


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def loads(data):
    return json.loads(data, object_pairs_hook=unique)


def integer(x, maximum=1_000_000):
    check(type(x) is int and 1 <= x <= maximum, "integer outside supported range")
    return x


def sizes(text, raising):
    check(type(text) is str and len(text) <= 160, "menu length")
    result = []
    for item in text.split(",") if text else []:
        item = item.strip().lower()
        if item in ("jam", "all-in"):
            size = ("jam", 0)
        elif raising and re.fullmatch(r"[0-9]+(?:\.[0-9]{1,4})?x", item):
            size = ("multiple", scaled(item[:-1], 4))
            check(size[1] > 10000, "raise multiple must exceed 1x")
        else:
            check(re.fullmatch(r"[0-9]+(?:\.[0-9]{1,2})?%", item), "unsupported sizing")
            size = ("pot", scaled(item[:-1], 2))
        check(size not in result and len(result) < 8, "duplicate or oversized menu")
        result.append(size)
    return result


def scaled(number, digits):
    whole, _, fraction = number.partition(".")
    return integer(int(whole + fraction.ljust(digits, "0")), 100_000)


class Game:
    def __init__(self, spec):
        fields = ("format", "board", "ranges", "pot", "stack", "minBet", "streetMenus")
        check(type(spec) is dict, "expected game")
        if spec.get("format") == CAPPED_VERSION:
            exact(spec, (*fields, "raiseCaps"))
            caps = spec["raiseCaps"]
            exact(caps, STREETS)
            self.raise_caps = tuple(caps[st] for st in STREETS)
            check(all(type(n) is int and 0 <= n <= 4 for n in self.raise_caps),
                  "invalid ordinary raise cap")
        else:
            exact(spec, fields)
            check(spec["format"] == VERSION, "unknown game version")
            self.raise_caps = (1, 1, 1)
        self.spec = spec
        board = spec["board"]
        check(
            type(board) is list and len(board) == len(set(board)) == 3,
            "distinct flop required",
        )
        self.board = [DECK.index(c) for c in board]
        self.cards = [c for c in range(52) if c not in self.board]
        self.pot, self.stack, self.minimum = map(
            integer, (spec["pot"], spec["stack"], spec["minBet"])
        )
        self.masks, self.weights, self.hands = [], [], []
        check(
            type(spec["ranges"]) is list and len(spec["ranges"]) == 2,
            "two ranges required",
        )
        for side in spec["ranges"]:
            check(
                type(side) is dict and len(side) <= 1176,
                "physical combination map required",
            )
            seen, rows = set(), []
            for hand, w in side.items():
                a, b = sorted((DECK.index(hand[:2]), DECK.index(hand[2:])))
                check(
                    a != b
                    and a in self.cards
                    and b in self.cards
                    and (a, b) not in seen,
                    "duplicate, invalid or blocked combination",
                )
                seen.add((a, b))
                check(type(w) in (int, float) and 0 <= w <= 1, "invalid weight")
                if w:
                    check(array("f", [w])[0] >= 2**-126, "weight outside normal FP32")
                    rows.append((a, b, w))
            check(rows, "empty range")
            rows.sort()
            self.hands.append([DECK[a] + DECK[b] for a, b, _ in rows])
            self.masks.append([(1 << a) | (1 << b) for a, b, _ in rows])
            self.weights.append([w for _, _, w in rows])
        self.widths = list(map(len, self.hands))
        check(joint(self.masks, self.weights) > 0, "no compatible matchup")
        menus = spec["streetMenus"]
        exact(menus, STREETS)
        self.menus = []
        for street in STREETS:
            seats = menus[street]
            check(type(seats) is list and len(seats) == 2, "two seat menus required")
            actions = []
            for seat in seats:
                exact(seat, ("bet", "raise"))
                actions.append((sizes(seat["bet"], False), sizes(seat["raise"], True)))
            self.menus.append(actions)

    def cap(self, pot):
        return self.stack - (pot - self.pot) // 2

    def targets(self, street, seat, pot, high, last, raised):
        cap = self.cap(pot)
        if high >= cap:
            return []
        matched = pot + 2 * high
        targets = {cap} if 2 * (cap - high) <= 3 * matched else set()
        for kind, amt in self.menus[street][seat][int(high > 0)]:
            if kind == "jam":
                to = cap
            elif high and raised >= self.raise_caps[street]:
                continue
            elif kind == "multiple":
                to = (high * amt + 5000) // 10000
            else:
                to = high + (matched * amt + 5000) // 10000
            if to >= cap or to - high >= last:
                targets.add(min(to, cap))
        return sorted(targets)


def compatible(left, right, w):
    card = [0.0] * 52
    total = fsum(w)
    same = dict(zip(right, w, strict=True))
    for h, x in same.items():
        card[(h & -h).bit_length() - 1] += x
        card[h.bit_length() - 1] += x
    return [
        max(
            0.0,
            total
            - card[(h & -h).bit_length() - 1]
            - card[h.bit_length() - 1]
            + same.get(h, 0.0),
        )
        for h in left
    ]


def joint(masks, w):
    return fsum(x * y for x, y in zip(w[0], compatible(*masks, w[1]), strict=True))


@dataclass(slots=True)
class Node:
    kind: str
    seat: int
    depth: int
    card: int
    amount: float
    edges: tuple = ()
    offset: int = 0


class Tree:
    def __init__(self, game, *, template_guard=None):
        widths = game.widths
        self.widths = widths
        self.trunk, self.group, self.frontier = [], [], []
        self.units = [0, 0]

        def add(kind, seat, depth, card, amount, section):
            if template_guard is not None:
                template_guard(len(self.trunk) + len(self.group) + 1)
            check(
                len(self.group) < 250000 and len(self.trunk) < 10000,
                "public template limit",
            )
            node = Node(kind, seat, depth, card, amount)
            i = len(self.trunk) + len(self.group)
            (self.trunk if section == 0 else self.group).append(node)
            return i, node

        def after(st, p, depth, c, line):
            if st == 2:
                return add("s", -1, depth, c, p / 2, 1)[0]
            i, node = add("c", -1, depth, c, p, st)
            if st == 0:
                self.frontier.append((i, p, line))
            else:
                node.edges = tuple(
                    (r, walk(2, p, depth + 1, r, line)) for r in range(48)
                )
            return i

        def walk(
            st, p, depth, c, line, seat=0, own=0, high=0, last=game.minimum, count=0
        ):
            cap = game.cap(p)
            if not cap:
                return after(st, p, depth, c, line)
            i, node = add("d", seat, depth, c, p, st)
            edges = []
            if high:
                edges += [
                    (-2, add("f", seat, depth + 1, c, p / 2 + own, st)[0]),
                    (-1, after(st, p + 2 * high, depth + 1, c, line + (high,))),
                ]
            else:
                j = (
                    after(st, p, depth + 1, c, line + (0,))
                    if seat
                    else walk(st, p, depth + 1, c, line + (0,), 1)
                )
                edges.append((0, j))
            for to in game.targets(st, seat, p, high, last, count):
                ordinary = bool(high and to < cap)
                edges.append(
                    (
                        to,
                        walk(
                            st,
                            p,
                            depth + 1,
                            c,
                            line + (to,),
                            1 - seat,
                            high,
                            to,
                            to - high,
                            count + ordinary,
                        ),
                    )
                )
            node.edges = tuple(edges)
            part = int(st > 0)
            node.offset = self.units[part]
            self.units[part] += widths[seat] * len(edges)
            return i

        walk(0, game.pot, 0, -1, ())
        for i, p, line in self.frontier:
            root = walk(1, p, 0, -1, line)
            self.trunk[i].edges = ((0, root),)
        self.n = len(self.trunk) + len(self.group)
        self.groups = 49
        self.nodes = len(self.trunk) + self.groups * len(self.group)
        self.ntrunk = len(self.trunk)
        # Four trunk lanes of stride M*T, followed by one reused descendant
        # arena. Put the narrow seat last in each pair: the last live word
        # ends at (3*M+m)*T, exactly what the padding below protects.
        self.reach_lanes = (0, 1) if widths[0] >= widths[1] else (1, 0)
        self.pad = (3 * self.ntrunk * max(widths) + min(widths) - 1) // min(widths)
        end = (3 * max(widths) + min(widths)) * self.ntrunk
        check((self.ntrunk + self.pad) * min(widths) >= end, "reach alias")
        self.n += self.pad
        self.slots = [0, 0]
        self.dec = []
        self.keys = {}
        self.turn, self.river = 0, 0
        for i, n in enumerate(self.group):
            if n.kind != "d":
                continue
            slot = self.slots[n.seat]
            self.slots[n.seat] += 1
            self.keys[i + self.ntrunk] = slot
            self.dec.append((n.seat, slot, n.card + 1, len(n.edges), n.offset))
            if n.card < 0:
                self.turn += len(n.edges) * widths[n.seat]
            else:
                self.river += len(n.edges) * widths[n.seat]
        check(
            self.turn + self.river == self.units[1] and self.river % 48 == 0, "sizing"
        )
        self.turn_cells = self.units[0] + 47 * self.turn
        self.river_cells = self.river // 48 * 47 * 46
        self.state = self.turn_cells * 8 + self.river_cells * 8
        # Peak of one reused forward arena plus values. Four prefixes never overlap.
        self.reach_words = self.n * max(widths) + 3 * max(widths) * self.ntrunk
        self.workspace = 4 * (
            self.reach_words
            + self.n * max(widths)
            + 1024 * (3 * max(widths) + 53) * 4
            + 1
        )
        self.static = 4 * 1176 * (9 * sum(widths) + 318) + 28 * sum(widths) + 424
        self.map_bytes = 49 * (24 + 8 * len(self.dec) + 2 * 49 * sum(widths))
        self.descriptors = 0
        for nodes, mult in [(self.trunk, 1), (self.group, 49)]:
            for n in nodes:
                if n.kind == "d":
                    k = len(n.edges)
                    self.descriptors += 2 * (k * 48 + 16) + 16 + 4 * k
                elif n.kind == "c" and mult == 49:
                    self.descriptors += 2 * (200 + 48 * 12 * 49)
                elif n.kind in "fs":
                    self.descriptors += mult * (24 if n.kind == "f" else 12) * 2
        self.descriptors += 2 * len(self.frontier) * 49 * (12 + 200)
        self.estimate = (
            self.workspace
            + self.static
            + self.descriptors
            + self.map_bytes
            + self.state
        )
        check(
            self.n * max(widths) < 2**31 and max(self.units) < 2**31,
            "CUDA offset overflow",
        )

    @staticmethod
    def layout_dead(cards, turn):
        return [1 << turn] + [(1 << turn) | (1 << r) for r in cards if turn != r]

    @staticmethod
    def layout_inverse(masks, dead, lookup=None):
        if lookup is None:
            lookup = array("H")
        n = 0
        for hand in masks:
            lookup.append(65535 if hand & dead else n)
            n += int(not hand & dead)
        return lookup, n

    def layout_order(self):
        # River first, then turn prefix, preserving existing private-bank order.
        for river in (True, False):
            for s, k, ordinal, arity, _ in self.dec:
                if bool(ordinal) == river:
                    yield s, k, ordinal, arity

    def layout_group(self, masks, cards, turn):
        # One physical turn bank, used by both eager and lazy readers.
        dead = self.layout_dead(cards, turn)
        inv, pitches = [], []
        for ms in masks:
            lookup = array("H")
            live = []
            for mask in dead:
                _, pitch = self.layout_inverse(ms, mask, lookup)
                live.append(pitch)
            inv.append(lookup)
            pitches.append(live)
        indices = [array("I", [0]) * (2 * side) for side in self.slots]
        pos = split = 0
        for s, k, ordinal, arity in self.layout_order():
            pitch = pitches[s][ordinal]
            indices[s][2 * k] = pos
            indices[s][2 * k + 1] = (ordinal << 16) | pitch
            pos += arity * pitch
            if ordinal:
                split = pos
        return pos, split, indices, inv

    def layout_counts(self, masks, cards):
        """Exact bank sizes/pitches from card incidence, without inverse maps.

        A legal physical hand has two distinct cards and occurs once per range.
        Removing two public cards excludes each card's incidence and adds back
        exactly their shared combo if present. Use canonical ordinal order.
        """
        counts, hands = [], []
        for side in masks:
            count = {c: 0 for c in cards}
            unique = set(side)
            check(len(unique) == len(side), "duplicate physical hand")
            for hand in side:
                first = hand & -hand
                rest = hand ^ first
                check(bool(first) and bool(rest) and not (rest & (rest-1)), "invalid physical hand")
                a, b = first.bit_length()-1, rest.bit_length()-1
                check(a in count and b in count, "blocked physical hand")
                count[a] += 1
                count[b] += 1
            counts.append(count)
            hands.append(unique)
        arities = [[0] * len(cards) for _ in masks]
        for s, _, ordinal, arity, _ in self.dec:
            arities[s][ordinal] += arity
        result = []
        for c in cards:
            pitches = [[len(ms)-counts[s][c]] + [
                len(ms)-counts[s][c]-counts[s][r]+int(((1 << c) | (1 << r)) in hands[s])
                for r in cards if r != c] for s, ms in enumerate(masks)]
            turn = sum(p[0]*a[0] for p, a in zip(pitches, arities, strict=True))
            river = sum(sum(p[i]*a[i] for i in range(1, len(cards)))
                        for p, a in zip(pitches, arities, strict=True))
            result.append((turn+river, river, pitches))
        check(sum(r[1] for r in result) == self.river_cells
              and sum(r[0]-r[1] for r in result)+self.units[0] == self.turn_cells,
              "live count mismatch")
        return result

    def layouts(self, masks, cards):
        self.infos = [self.layout_group(masks, cards, c) for c in cards]
        check(
            sum(r[1] for r in self.infos) == self.river_cells
            and sum(r[0] - r[1] for r in self.infos) + self.units[0] == self.turn_cells,
            "live count mismatch",
        )


FORMAT = "riverline-resident-policy/1"
MAGIC = b"RLFP32V1"
ALGORITHM = "alternating-cfr-plus-linear-f32/1"
DELAYED = "alternating-cfr-plus-delayed-linear-f32/1"
DCFR = "alternating-dcfr-1.5-0-2-f32/1"


def policy_algorithm(delay, dcfr_algorithm):
    # Research launchers can supply their own DCFR label at the wire boundary.
    if dcfr_algorithm is not None:
        return dcfr_algorithm
    return DELAYED if delay else ALGORITHM
