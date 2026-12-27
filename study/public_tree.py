"""Explicit public betting recipe for Study. No implicit all-ins."""
import re

from cuda.worker import game

DIRECT = "riverline-study-current/1"
VERSION = "riverline-study-streets/1"


def _menu(text, raising, limit):
    if text == "-":
        return []
    result = []
    for item in text.split(","):
        match = re.fullmatch(r"(?:@([1-4]):)?(jam|[0-9]{1,6}x?)", item)
        game.check(match, "bad public sizing")
        depth, token = match.groups()
        depth = int(depth or 0)
        game.check(depth <= limit and (raising or not depth), "invalid depth")
        if token == "jam":
            game.check(raising, "unexpected jam")
            rule = (depth, "jam", 0)
        else:
            multiple = token.endswith("x")
            value = game.integer(int(token.removesuffix("x")), 100000)
            game.check(not multiple or raising and value > 10000, "invalid multiple")
            rule = (depth, "multiple" if multiple else "pot", value)
        game.check(rule not in result and len(result) < 8, "duplicate or oversized menu")
        result.append(rule)
    return result


class Streets(game.Game):
    def __init__(self, spec):
        menus = spec["streetMenus"]
        if spec["format"] == DIRECT:
            self._current(spec)
        else:
            empty = {s: [{"bet": "", "raise": ""} for _ in range(2)] for s in game.STREETS}
            super().__init__(dict(spec, format=game.VERSION, streetMenus=empty))
        streets = game.STREETS[len(self.board)-3:]
        game.exact(menus, streets)
        self.spec = spec
        self.rules = []
        for street in streets:
            line = menus[street]
            game.check(type(line) is str and len(line) <= 4096, "invalid street")
            limit, *sizes = line.split("/")
            game.check(limit in list("01234") and len(sizes) == 4, "invalid recipe")
            self.rules.append((int(limit), [_menu(s, i >= 2, int(limit))
                                            for i, s in enumerate(sizes)]))

    def _current(self, spec):
        game.exact(spec, ("format", "board", "pot", "stack", "minBet", "ranges", "streetMenus"))
        self.board = [game.DECK.index(c) for c in spec["board"]]
        game.check(4 <= len(self.board) == len(set(self.board)) <= 5, "invalid current board")
        self.cards = [i for i in range(52) if i not in self.board]
        self.pot, self.stack, self.minimum = map(game.integer, (spec["pot"], spec["stack"], spec["minBet"]))
        self.masks, self.hands, self.weights = [], [], []
        game.check(type(spec["ranges"]) is list and len(spec["ranges"]) == 2, "two ranges required")
        for side in spec["ranges"]:
            game.check(type(side) is dict and 0 < len(side) <= 1176, "bad range")
            pairs = {}
            for h, w in side.items():
                a, b = sorted((game.DECK.index(h[:2]), game.DECK.index(h[2:])))
                game.check(a != b and a in self.cards and b in self.cards and (a,b) not in pairs,
                           "blocked or repeated hand")
                game.check(type(w) in (int, float) and 2**-126 <= w <= 1, "invalid weight")
                pairs[a,b] = w
            ordered = sorted(pairs)
            self.hands.append([game.DECK[a]+game.DECK[b] for a,b in ordered])
            self.masks.append([(1 << a) | (1 << b) for a,b in ordered])
            self.weights.append([pairs[h] for h in ordered])
        self.widths = list(map(len, self.hands))
        game.check(game.joint(self.masks, self.weights) > 0, "no compatible matchup")

    def targets(self, street, seat, pot, high, last, raised):
        limit, sizes = self.rules[street]
        cap = self.cap(pot)
        if high >= cap or high and raised >= limit:
            return []
        targets = set()
        for depth, kind, value in sizes[seat + (2 if high else 0)]:
            if depth and depth != raised + 1:
                continue
            if kind == "jam":
                to = cap
            elif kind == "multiple":
                to = (high * value + 5000) // 10000
            else:
                to = high + ((pot + 2 * high) * value + 5000) // 10000
            if to > high and (to >= cap or to - high >= last):
                targets.add(min(cap, to))
        return sorted(targets)


def study_game(spec):
    if isinstance(spec, dict) and spec.get("format") in (VERSION, DIRECT):
        return Streets(spec)
    return game.Game(spec)


class Remaining:
    """One current-street tree plus a card-independent continuation template."""
    def __init__(self, g, *, template_guard=None):
        self.widths = g.widths
        self.trunk, self.group, self.frontier = [], [], []
        self.units = [0, 0]
        self.groups = 48 if len(g.board) == 4 else 0

        def add(part, kind, seat, amount):
            seq = self.group if part else self.trunk
            i = len(self.group) + len(self.trunk)
            if template_guard is not None:
                template_guard(i+1)
            game.check(i < 2_500_000, "template resource limit")
            seq.append(game.Node(kind, seat, 0, -1, amount))
            return i, seq[-1]

        def finish(part, pot):
            if part or not self.groups:
                return add(part, "s", -1, pot/2)[0]
            i, _ = add(part, "c", -1, pot)
            self.frontier.append((i, pot, ()))
            return i

        def walk(part, pot, seat=0, own=0, high=0, last=g.minimum, count=0):
            if not g.cap(pot):
                return finish(part, pot)
            i, n = add(part, "d", seat, pot)
            sizes = g.targets(part, seat, pot, high, last, count)
            n.offset = self.units[part]
            self.units[part] += (len(sizes) + 1 + bool(high)) * g.widths[seat]
            if high:
                edges = [(-2, add(part, "f", seat, pot/2+own)[0]),
                         (-1, finish(part, pot+2*high))]
            else:
                edges = [(0, finish(part, pot) if seat else walk(part, pot, 1))]
            for to in sizes:
                edges.append((to, walk(part, pot, 1-seat, high, to, to-high, count+bool(high))))
            n.edges = tuple(edges)
            return i

        walk(0, g.pot)
        self.ntrunk = len(self.trunk)
        for i, pot, _ in self.frontier:
            self.trunk[i].edges = ((0, walk(1, pot)),)
        self.n = self.ntrunk + len(self.group)
        self.nodes = self.ntrunk + self.groups*len(self.group)
        self.turn_cells, self.river_cells = self.units[0], 46*self.units[1]
        self.map_bytes = 0
        game.check(max(self.units) < 2**31, "offset overflow")


def study_tree(g, *, template_guard=None):
    build = game.Tree if len(g.board) == 3 else Remaining
    return build(g) if template_guard is None else build(g, template_guard=template_guard)
