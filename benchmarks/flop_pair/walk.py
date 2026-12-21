"""Public example queries only. Raw rows, hands and range weights stay private."""

import argparse
from math import fsum, isclose
from pathlib import Path
from time import perf_counter

from query import summarize, verified
from reader import query
from spot import DEV, HOLDOUT, POT, BEHIND, check
from menus import write

TURN = "Qh"
RIVER = "Jc"


def paths(pair):
    yield ""
    yield "x"
    for bet in pair:
        start = f"x,{bet}"
        yield start
        yield f"{start},{3 * bet}"
        # Follow both the raise-call and the direct call into the next street.
        yield f"{start},{3 * bet},c"
        yield f"{start},{3 * bet},c,{TURN}"
        yield start + ",c"
        turn = f"{start},c,{TURN}"
        yield turn
        yield turn + ",x"
        yield turn + ",x,x"
        river = f"{turn},x,x,{RIVER}"
        yield river
        yield river + ",x"


def snapshot(fp, g, t, line):
    node = summarize(fp, g, t, line)
    entry = dict(kind=node["kind"], reach=node["absoluteReach"])
    if node["kind"] == "decision":
        entry.update(
            actor=node["actor"],
            active=node["liveHands"],
            frequencies={a["token"]: a["frequencyPct"] / 100 for a in node["actions"]},
        )
    else:
        check(node["kind"] == "chance", "unexpected terminal")
        freq = {}
        for card in node["deals"]:
            path = [*node["path"], dict(kind="deal", card=card)]
            page = query(fp, g, t, path, 0)
            freq[card] = page["absoluteReach"] / entry["reach"]
        entry.update(frequencies=freq)
    return entry


def close(x, y):
    check(isclose(x, y, abs_tol=1e-12, rel_tol=1e-8), "inconsistent public reach")


def check_walk(data, final):
    pair, rows = data["pair"], data["nodes"]
    check(pair == final["pair"] and data["manifest"] == final["manifest"], "binding")
    check(list(rows) == list(paths(pair)), "missing example")
    close(rows[""]["reach"], 1)
    for line, node in rows.items():
        probs = node["frequencies"]
        check(
            0 < node["reach"] <= 1 and all(0 <= x <= 1 for x in probs.values()),
            "invalid probability",
        )
        close(fsum(probs.values()), 1)
        if line:
            prior, _, step = line.rpartition(",")
            parent = rows[prior]
            close(node["reach"], parent["reach"] * parent["frequencies"][step])
        if node["kind"] == "decision":
            check(
                0 < node["active"] <= final["shape"]["hands"][node["actor"]],
                "hand count",
            )
        else:
            from game import DECK

            removed = list(data["board"][i : i + 2] for i in (0, 2, 4))
            if TURN in line.split(","):
                removed.append(TURN)
            check(
                node["kind"] == "chance" and set(probs) == set(DECK) - set(removed),
                "incomplete public deals",
            )
    for bet in pair:
        at_raise = rows[f"x,{bet},{3 * bet}"]["frequencies"]
        check(("jam" in at_raise) == (bet >= 167), "IP auto-jam threshold")
        after = rows[f"x,{bet},{3 * bet},c,{TURN}"]["frequencies"]
        check(
            ("jam" in after) == (bet >= 167)
            and (set(after) == {"x", "jam"}) == (bet >= 317),
            "turn cap threshold",
        )
        for h, prefix in ((bet, f"x,{bet},c"), (3 * bet, f"x,{bet},{3 * bet},c")):
            x = data["after_call"][prefix]
            check(x == dict(pot_cbb=POT + 2 * h, behind_cbb=BEHIND - h), "flop price")
            check(rows[f"{prefix},{TURN}"]["actor"] == 0, "turn seat")
        check(rows[f"x,{bet},c,{TURN},x,x,{RIVER}"]["actor"] == 0, "river seat")


def study(source, board, out):
    tic = perf_counter()
    with verified(source / board / "adaptive" / "final") as (fp, g, t, v):
        check(board == "".join(g.spec["board"]), "board mismatch")
        nodes = {line: snapshot(fp, g, t, line) for line in paths(v["pair"])}
        paid = {}
        for bet in v["pair"]:
            for amount, line in (
                (bet, f"x,{bet},c"),
                (3 * bet, f"x,{bet},{3 * bet},c"),
            ):
                path = (0, bet, amount) if amount == bet else (0, bet, amount, amount)
                (pot,) = [p for _, p, history in t.frontier if history == path]
                check(
                    pot == POT + 2 * amount and g.cap(pot) == BEHIND - amount,
                    "pot propagation",
                )
                paid[line] = dict(pot_cbb=pot, behind_cbb=g.cap(pot))
        result = dict(
            board=board,
            pair=v["pair"],
            manifest=v["manifest"],
            nodes=nodes,
            after_call=paid,
            seconds=perf_counter() - tic,
        )
        check_walk(result, v)
        write(out / (board + ".json"), result)
        print(
            board,
            len(nodes),
            "public nodes and every card frequency checked",
            round(result["seconds"], 2),
            "s",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    for b in (DEV, HOLDOUT):
        study(a.home, b, a.out)
