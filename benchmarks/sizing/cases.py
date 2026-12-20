"""Locked fixed controls and one-edit counterfactuals. No GPU dependencies."""

from menus import ALL, B, D, DEV, HERE, W, check, profile, read

P = (D[0], (W[1][0], (60,)), (W[2][0], (60,)))


def unpack(config):
    """Only study profiles that are literal subsets of the action alphabet."""
    sides = []
    for s in (0, 1):
        options = {
            tuple(
                a[s]["bet"] + "+" + a[s]["raise"]
                for a in profile(m, m)["streetMenus"].values()
            ): m
            for m in ALL
        }
        labels = tuple(
            config["streetMenus"][st][s]["bet"]
            + "+"
            + config["streetMenus"][st][s]["raise"]
            for st in ("flop", "turn", "river")
        )
        check(labels in options, "unexpected profile")
        sides.append(options[labels])
    check(profile(*sides) == config, "profile roundtrip")
    return tuple(sides)


G = unpack(read(HERE / "examples" / f"{DEV}.profile.json"))
FIXED = {"G": G, "B": (B, B), "D": (D, D), "P": (P, P)}


def modify(m, street, bets=None, raises=None):
    b, r = m[street]
    return m[:street] + ((bets or b, raises or r),) + m[street + 1 :]


def edits():
    for s, m in enumerate(G):
        for name, b in [
            ("no33", (75,)),
            ("no75", (33,)),
            ("plus150", (33, 75, 150)),
            ("plus50", (33, 50, 75)),
        ]:
            yield name, s, modify(m, 0, bets=b), W
    for s, m in enumerate(G):
        yield "turn200", s, modify(m, 1, bets=(75,) if s == 0 else (75, 200)), W
        yield "noRiver150", s, modify(m, 2, bets=(75,)), W
        yield "noRiver75", s, modify(m, 2, bets=(150,)), W
        yield "flopRaise150", s, modify(m, 0, raises=(150,)), W
        yield "turnRaise100", s, modify(m, 1, raises=(100,)), W
        yield "riverRaiseSwap", s, modify(m, 2, raises=(60,) if s == 0 else (100,)), W


def challenge():
    # Stronger opponent only: two unilateral games are enough to measure
    # joint restriction loss even if the X x X reference cannot be trained.
    x = modify(W, 0, bets=(33, 50, 75, 150))
    for tag in ("G", "B", "D", "P"):
        for s, m in enumerate(FIXED[tag]):
            yield "X" + tag, s, m, x
