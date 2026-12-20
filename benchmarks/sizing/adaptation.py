"""Decompose a nested one-seat menu change without extrapolating a new action.

Hold the larger game's learned opponent fixed on every shared history.
Best-respond in the smaller game and separate lost responses, the value of
opponent reoptimization, and the larger game's unresolved solution error.
This is an extra offline diagnostic, never an input to the selection rule.
"""

import argparse
from contextlib import ExitStack
from math import fsum
from pathlib import Path

from menus import DEV, SEATS, check, read, subset, write
from cases import G, edits
from runner import env
from values import EPS, Bounds, value


def effect(big, small, mixed, s):
    code = ("bb_br", "sb_br")[s]
    high = value(big, s)
    low = value(small, s)
    b = big[code]
    mid = mixed[code]
    best = Bounds(mid, mid - EPS, mid + EPS)
    direct = b - mid
    adjust = (best - low).nonnegative()
    error = (Bounds(b, b - EPS, b + EPS) - high).nonnegative()
    check(
        direct >= -EPS
        and abs(direct + adjust.point - error.point - (high.point - low.point)) < 1e-9,
        "nested response decomposition",
    )
    return dict(
        fixed_response_loss_bb=direct,
        **adjust.data("opponent_adjustment"),
        **error.data("large_game_slack"),
    )


def opening(job):
    """Flop conditional frequencies and unconditional masses, no private rows."""
    from inspect_policy import opened
    from evaluate import flop_reach, top_policy
    from game import joint
    import numpy as np

    with opened(job) as (fp, g, t):
        fp.seek(0)
        p = top_policy(t, np.fromfile(fp, dtype="<f4", count=t.units[0]))
        reach = flop_reach(t, g.weights, p)
        total = joint(g.masks, g.weights)
        response = []

        def walk(i, path):
            n = t.trunk[i]
            if n.kind != "d":
                return
            prob = joint(g.masks, reach[i]) / total
            moves = []
            for a, j in n.edges:
                mass = joint(g.masks, reach[j]) / total
                moves.append(
                    dict(toCbb=a, mass=mass, p=mass / prob if prob > 0 else None)
                )
            check(abs(fsum(x["mass"] for x in moves) - prob) < 1e-9, "flop reach")
            response.append(
                dict(path=path, seat=SEATS[n.seat], reach=prob, actions=moves)
            )
            for a, j in n.edges:
                walk(j, path + [a])

        walk(0, [])
    return response


def run(home, label, s, big, small, workers):
    from complete import Overlay
    from evaluate import evaluate

    path = home / (label + ".adaptation.json")
    anchors = [read(d / "status.json")["manifestSha256"] for d in (big, small)]
    a, b = [read(d / "audit.json") for d in (big, small)]
    if path.exists():
        note = read(path)
        check(
            note["manifests"] == anchors
            and note["seat"] == SEATS[s]
            and note["metrics"] == effect(a, b, note["cross"], s),
            "unbound adaptation",
        )
        return note
    with ExitStack() as scope:
        # The smaller player's own policy does not enter its BR.
        # The larger opponent is restricted by exact amounts, not action indices.
        mix = Overlay(scope, {1 - s: big}, True)
        c, _ = evaluate(small / "policy.rlp", anchors[1], workers=workers, overlay=mix)
    note = dict(seat=SEATS[s], manifests=anchors, cross=c, metrics=effect(a, b, c, s))
    write(path, note)
    return note


def tests(home, workers, partial):
    base = read(home / "index.json")
    for name, s, m, _ in edits():
        smaller = subset(m, G[s])
        if not smaller and not subset(G[s], m):
            continue
        label = name + str(s)
        phase = "flop" if name in ("no33", "no75", "plus50", "plus150") else "later"
        registry = home / (phase + ".json")
        controls = home / "controls.json"
        if not registry.exists() and controls.exists() and label in read(controls):
            registry = controls
        if not registry.exists() and not partial:
            continue
        variant = read(registry)[label] if registry.exists() else label
        edit = home / variant
        if partial and not (edit / "status.json").exists():
            continue
        check(read(edit / "status.json")["ok"], "failed edit")
        original = home / base["G" + str(s)]
        big, small = (original, edit) if smaller else (edit, original)
        note = run(home, label, s, big, small, workers)
        if phase == "flop":
            for d in (big, small):
                out = d / "flop-policy.json"
                if not out.exists():
                    write(
                        out,
                        dict(
                            manifest=read(d / "status.json")["manifestSha256"],
                            states=opening(d),
                        ),
                    )
        print(
            label,
            round(note["metrics"]["fixed_response_loss_bb"], 7),
            round(note["metrics"]["opponent_adjustment_lo"], 7),
            flush=True,
        )


def verify_opening(job, spot):
    from game import DECK, VERSION, Game, Tree

    cards = [c for c in DECK if c not in spot["board"]]
    gg = Game(
        dict(
            **spot,
            format=VERSION,
            ranges=[{"".join(cards[:2]): 1}, {"".join(cards[2:4]): 1}],
            streetMenus=job["profile"]["streetMenus"],
        )
    )
    tree = Tree(gg)
    note = job["flopPolicy"]
    check(note["manifest"] == job["receipt"]["manifestSha256"], "flop policy anchor")
    states = iter(note["states"])

    def walk(i, path, reach):
        n = tree.trunk[i]
        if n.kind != "d":
            return
        x = next(states)
        check(
            x["seat"] == SEATS[n.seat]
            and x["path"] == path
            and abs(x["reach"] - reach) < 1e-9
            and abs(fsum(y["mass"] for y in x["actions"]) - reach) < 1e-9,
            "flop policy flow",
        )
        for (a, j), row in zip(n.edges, x["actions"], strict=True):
            check(
                a == row["toCbb"]
                and 0 <= row["mass"] <= 1 + 1e-9
                and (
                    abs(row["mass"] / x["reach"] - row["p"]) < 1e-9
                    if x["reach"]
                    else row["p"] is None
                ),
                "invalid public action",
            )
            walk(j, path + [a], row["mass"])

    walk(0, [], 1.0)
    check(next(states, None) is None, "extra flop nodes")


def verify_effects(info, jobs):
    rows = info.get("adaptation", {})
    pending = set(rows)
    for name, s, m, _ in edits():
        label = name + str(s)
        if label not in rows:
            continue
        check(subset(m, G[s]) or subset(G[s], m), "non-nested adaptation")
        phase = "flop" if name in ("no33", "no75", "plus50", "plus150") else "later"
        regs = info["registries"]
        base = jobs[regs["index"]["G" + str(s)]]
        alt = jobs[regs.get(phase, regs.get("controls", {}))[label]]
        big, small = (base, alt) if subset(m, G[s]) else (alt, base)
        note = rows[label]
        mixed = note["cross"]
        for seat in (0, 1):
            value(mixed, seat)
        check(
            note["seat"] == SEATS[s]
            and note["manifests"]
            == [j["receipt"]["manifestSha256"] for j in (big, small)]
            and mixed["archive_bytes"] == small["status"]["archiveBytes"]
            and note["metrics"] == effect(big["audit"], small["audit"], mixed, s),
            "bad adaptation proof",
        )
        pending.remove(label)
    check(not pending, "unrecognized adaptation")


if __name__ == "__main__":
    env()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--partial",
        action="store_true",
        help="provisional diagnostics for completed jobs, ignored until the full phase closes",
    )
    args = p.parse_args()
    tests(args.root / DEV, args.workers, args.partial)
