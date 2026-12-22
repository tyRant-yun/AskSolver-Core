"""Generate the public FLOP-PAIR-02 benchmark inputs without private ranges."""
from itertools import combinations
import json

RANKS = "23456789TJQKA"
BOARD = ["Jd", "Td", "9h"]
SPOTS = {
    "srp": (600, 9700, ("2", "A2 K2 Q4 J6 T6 96 85 74 64 53 43", "A2 K6 Q8 J8 T8 98 87"),
            ("2", "A2 K2 Q2 J4 T5 95 85 74 63 53 43", "A2 K5 Q7 J7 T7 97 87 76")),
    "3bet": (1600, 9200, ("8", "AT K9 QT JT T9 98", "AQ KQ"),
             ("6", "A9 K9 Q9 J9 T9 98 87", "AJ KQ")),
}


def classes(pair, suited, offsuit):
    result = [r+r for r in RANKS[RANKS.index(pair):]]
    for suffix, spec in [("s", suited), ("o", offsuit)]:
        for high, low in spec.split():
            for r in RANKS[RANKS.index(low):RANKS.index(high)]:
                result.append(high+r+suffix)
    return result


def physical(names):
    cards = [r+s for r in RANKS for s in "cdhs" if r+s not in BOARD]
    return {a+b: 1 for a, b in combinations(cards, 2)
            if b[0]+a[0]+("" if a[0] == b[0] else "s" if a[1] == b[1] else "o") in names}


def inputs(spot):
    pot, stack, *profiles = SPOTS[spot]
    names = [classes(*p) for p in profiles]
    if spot == "3bet":
        names[0].append("A5s")
    ranges = [physical(side) for side in names]
    menus = {s: [{"bet": b, "raise": r}]*2 for s, b, r in
             [("flop", "25%", ""), ("turn", "50%", ""), ("river", "75%", "jam")]}
    spec = dict(format="riverline-resident-flop/1", board=BOARD, pot=pot, stack=stack,
                minBet=100, ranges=ranges, streetMenus=menus)
    gpu = json.dumps(spec, separators=(",", ":")).encode()
    cpu = ["riverline-flop-capacity/1", ",".join(BOARD), str(pot), str(stack), "100",
           *[",".join(hand+":1" for hand in side) for side in ranges],
           "0/2500/2500/-/-", "0/5000/5000/-/-", "1/7500/7500/jam/jam"]
    return gpu, ("\n".join(cpu)+"\n").encode(), [",".join(side) for side in names]


def texas(spot):
    pot, stack = SPOTS[spot][:2]
    oop, ip = inputs(spot)[2]
    lines = [f"set_pot {pot}", f"set_effective_stack {stack}", "set_board "+",".join(BOARD),
             f"set_range_ip {ip}", f"set_range_oop {oop}"]
    for street, size in (("flop", 25), ("turn", 50), ("river", 75)):
        for side in ("oop", "ip"):
            lines.append(f"set_bet_sizes {side},{street},bet,{size}")
            if street == "river":
                # Oversized raises are capped at the stack. Do not add jam opens.
                lines.append(f"set_bet_sizes {side},river,raise,5000")
        if street != "flop":
            lines.append(f"set_bet_sizes oop,{street},donk,{size}")
    lines += ["set_allin_threshold 2", "build_tree", "set_thread_num 28", "set_accuracy 0.5",
              "set_max_iteration 400", "set_print_interval 10", "set_use_isomorphism 1",
              "start_solve", "set_dump_rounds 1", "dump_result flop.json"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    import sys
    spot, engine = sys.argv[1:]
    gpu, cpu, external = inputs(spot)
    sys.stdout.buffer.write({"cpu": cpu, "gpu": gpu, "texas": texas(spot).encode(),
                             "pfs": ("\n".join(external)+"\n").encode()}[engine])
