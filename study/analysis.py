"""Bounded workbench projections over either explicit or physical Study rows."""
from bisect import bisect_right
from collections import defaultdict
from math import fsum, isfinite

from .cards import _strength
from .reports import _rows, hand, range_report


def distribution(db, path, seat, metric, edges, predicate=None):
    """Joint-mass weighted buckets [left, right). Keep tails, omit absent values."""
    if metric not in ("ev", "eq") or any(not isfinite(x) for x in edges) or (
            list(edges) != sorted(set(edges))):
        raise ValueError("expected EV or EQ and increasing finite cuts")
    data = range_report(db, path, seat)
    buckets = [[] for _ in range(len(edges)+1)]
    strengths = defaultdict(list)
    for row in data["rows"]:
        if row[metric] is None or not row["jointMass"] or (predicate and not predicate(row)):
            continue
        pos = bisect_right(edges, row[metric])
        buckets[pos].append(row)
        combo = row["combo"]
        category = _strength([*data["node"]["board"], combo[:2], combo[2:]])[0]
        strengths[category].append(combo)
    total = fsum(row["jointMass"] for bucket in buckets for row in bucket)
    return dict(edges=list(edges), strength=dict(strengths), jointMass=total, buckets=[
        dict(combos=[row["combo"] for row in bucket],
             share=fsum(row["jointMass"] for row in bucket)/total if total else None)
        for bucket in buckets])


def blockers(db, path, combo):
    """Compare actor reach frequencies before and after fixing the nonactor hand."""
    actor = db.summary(path)["actor"]
    if actor is None:
        raise ValueError("expected a decision")
    fixed = hand(db, path, 1-actor, combo)
    if fixed["blocked"]:
        raise ValueError("hand blocked by board")
    cards = {combo[:2], combo[2:]}
    rows = [r for r in _rows(db, path, actor) if r["reach"] and r["strategy"]]
    live = [r for r in rows if not {r["combo"][:2], r["combo"][2:]} & cards]

    def frequencies(group):
        total = fsum(r["reach"] for r in group)
        if not total:
            return None
        return [fsum(r["reach"]*r["strategy"][j] for r in group)/total
                for j in range(len(group[0]["strategy"]))]

    return dict(before=frequencies(rows), after=frequencies(live), excluded=len(rows)-len(live))


def contributions(db, path, seat, combo, *, limit=50000, progress=None, cancel=None):
    """Split a reached hand's EV by fold/showdown and first action.

    Traverse only public edges. Each terminal carries unconditional chance
    and opponent mass. Subtract incremental paid chips in display units.
    """
    root = hand(db, path, seat, combo)
    if not root["jointMass"]:
        raise ValueError("unreachable hand")
    start = tuple(path)
    stack = [(start, None, None)]
    amounts = defaultdict(float)
    weights = defaultdict(float)
    visited = 0
    # A physical Study carries paid commitments in its position object.
    if not hasattr(db, "_position"):
        if not root["actionEv"]:
            raise ValueError("explicit subtree requires a reached actor")
        return dict(actions=[p*x for p, x in zip(root["strategy"], root["actionEv"])],
                    totalEv=fsum(p*x for p, x in zip(root["strategy"], root["actionEv"])))
    initial = db._position(start)
    index = db._game.hands[seat].index(root["combo"])
    while stack:
        if cancel and cancel():
            raise InterruptedError("attribution cancelled")
        visited += 1
        if visited > limit:
            raise ValueError("attribution node budget exceeded")
        here, first, folder = stack.pop()
        if progress:
            progress(visited, len(stack))
        p = db._position(here)
        n = db._node(p.index)
        if not p.reach[seat][index]:
            continue
        if n.kind == "d":
            for i, (move, _) in enumerate(n.edges):
                stack.append((here+(i,), i if first is None else first,
                              n.seat if move == -2 else None))
        elif n.kind == "c":
            from cuda.worker.game import DECK
            for c in DECK:
                if c not in p.board:
                    stack.append((here+(c,), first, None))
        else:
            report = db._report(here)
            chance = (1, 45, 1980)[len(p.board)-3] / (1, 45, 1980)[len(initial.board)-3]
            prob = report.joint[seat][index] / root["jointMass"] / chance
            offset = db._game.widths[0] if seat else 0
            value = report.values[offset+index] - (p.paid[seat]-initial.paid[seat])/100
            label = "showdown" if folder is None else "fold" if folder == seat else "opponentFold"
            amounts[first, label] += value*prob
            weights[first, label] += prob
    if abs(fsum(weights.values())-1) > 1e-7:
        raise ValueError("terminal reach mismatch")
    return dict(visited=visited, totalEv=fsum(amounts.values()), nodeEv=root["ev"],
                parts=[dict(action=a, outcome=k, ev=v, probability=weights[a, k])
                       for (a, k), v in amounts.items()])
