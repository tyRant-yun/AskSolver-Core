"""Explicit public betting recipe for Study. No implicit all-ins."""
import re

from cuda.worker import game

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
        game.exact(menus, game.STREETS)
        empty = {s: [dict(bet="", **{"raise": ""}) for _ in range(2)] for s in game.STREETS}
        super().__init__(dict(spec, format=game.VERSION, streetMenus=empty))
        self.spec = spec
        self.rules = []
        for street in game.STREETS:
            line = menus[street]
            game.check(type(line) is str and len(line) <= 4096, "invalid street")
            limit, *sizes = line.split("/")
            game.check(limit in list("01234") and len(sizes) == 4, "invalid recipe")
            self.rules.append((int(limit), [_menu(s, i >= 2, int(limit))
                                            for i, s in enumerate(sizes)]))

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
    if isinstance(spec, dict) and spec.get("format") == VERSION:
        return Streets(spec)
    return game.Game(spec)
