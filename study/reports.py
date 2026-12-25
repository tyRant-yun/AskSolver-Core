"""Read-only, standard-library Study v1 reports. All EV and losses are in bb."""
from __future__ import annotations

from collections import defaultdict
from math import fsum, isclose, isfinite
from sys import float_info
from typing import NamedTuple


def _ratio(numerator, denominator):
    if numerator is None or not denominator:
        return None
    result = numerator / denominator
    if not isfinite(result):
        raise ValueError("report ratio out of range")
    return result


def _eqr(ev, eq, pot):
    return _ratio(ev, eq * pot) if eq is not None else None


def _summary(summary):
    values = [_eqr(ev, eq, summary["potBb"])
              for ev, eq in zip(summary["ev"], summary["eq"])]
    return dict(summary, eqr=values)


def node(db, path):
    """Return both seats in game order, retaining the original node fields."""
    if db.meta.get("currency", "bb") != "bb":
        raise ValueError("expected currency bb")
    summary = db.summary(path)
    if list(path) != summary["path"]:
        raise ValueError("wrong node path")
    return _summary(summary)


def _rows(db, path, seat):
    if type(seat) is not int or seat not in (0, 1):
        raise ValueError("expected seat 0 or 1")
    start = 0
    while True:
        page = db.page(path, seat, start)
        if not page["rows"] and start < page["total"]:
            raise ValueError("incomplete page")
        yield from page["rows"]
        start += len(page["rows"])
        if start >= page["total"]:
            return


def _hand_class(combo):
    ranks = "AKQJT98765432"
    a, b = sorted((combo[0], combo[2]), key=ranks.index)
    return a + b + ("" if a == b else "s" if combo[1] == combo[3] else "o")


def _detail(summary, row):
    combo = row["combo"]
    blocked = combo[:2] in summary["board"] or combo[2:] in summary["board"]
    values = row["actionEv"]
    best = losses = loss = None
    if values and None not in values and row["jointMass"] > 0:
        best = max(values)
        losses = [best - v for v in values]
        if row["ev"] is not None:
            loss = max(0., best - row["ev"])
    return dict(row, handClass=_hand_class(combo), blocked=blocked,
                eqr=_eqr(row["ev"], row["eq"], summary["potBb"]),
                bestEvBb=best, actionLossBb=losses, strategyLossBb=loss)


def hand(db, path, seat, combo):
    """Find a physical hand in either card order. Preserve the stored spelling."""
    if not isinstance(combo, str) or len(combo) != 4:
        raise ValueError("expected two cards")
    summary = node(db, path)
    for row in _rows(db, path, seat):
        if row["combo"] in (combo, combo[2:] + combo[:2]):
            return dict(_detail(summary, row), seat=seat, node=summary)
    raise KeyError(combo)


def _total(values):
    try:
        result = fsum(values)
    except OverflowError as exc:
        raise ValueError("report sum out of range") from exc
    if not isfinite(result):
        raise ValueError("report sum out of range")
    return result


class _Observation(NamedTuple):
    weight: float
    mass: float
    pot: float
    ev: float | None
    eq: float | None
    frequencies: list[float] | None


def _pool(observations, width):
    """Use separate supports for EV, EQ, paired EV/EQ and the action vector."""
    coverage = {}

    def support(key, present):
        known, missing = [], []
        for item in observations:
            if item.mass > 0 and present(item):
                known.append(item)
            else:
                missing.append(item)
        used = _total(x.mass for x in known)
        absent = _total(x.mass for x in missing)
        coverage[key] = dict(knownWeight=_total(x.weight for x in known),
                             missingWeight=_total(x.weight for x in missing),
                             knownReachWeight=used, missingReachWeight=absent,
                             reachCoverage=_ratio(used, used + absent))
        return [(x.mass / used, x) for x in known]

    ev = support("ev", lambda x: x.ev is not None)
    eq = support("eq", lambda x: x.eq is not None)
    result = dict(ev=_total(p * x.ev for p, x in ev) if ev else None,
                  eq=_total(p * x.eq for p, x in eq) if eq else None,
                  frequencies=None)

    # Include a measured EQ of zero in the paired sums, even if its own EQR is null.
    paired = support("eqr", lambda x: x.ev is not None and x.eq is not None)
    result["eqr"] = _ratio(_total(p * x.ev for p, x in paired),
                           _total(p * x.eq * x.pot for p, x in paired))
    if width:
        freq = support("frequencies", lambda x: x.frequencies is not None)
        if freq:
            result["frequencies"] = [_total(p * x.frequencies[j] for p, x in freq)
                                     for j in range(width)]
    return result, coverage


def range_report(db, path, seat):
    """Sparse 169-class view plus all physical rows, including blocked combos."""
    summary = node(db, path)
    rows = [_detail(summary, row) for row in _rows(db, path, seat)]
    total = _total(r["jointMass"] for r in rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["handClass"]].append(row)
    classes = {}
    width = len(summary["actions"]) if seat == summary["actor"] else 0
    for label, group in groups.items():
        mass = _total(r["jointMass"] for r in group)
        observations = [_Observation(r["jointMass"], r["jointMass"], summary["potBb"],
                                     r["ev"], r["eq"], r["strategy"]) for r in group]
        stats, _ = _pool(observations, width)
        classes[label] = dict(stats, combos=[r["combo"] for r in group], jointMass=mass,
                              share=_ratio(mass, total))
    return dict(node=summary, seat=seat, jointMass=total, classes=classes, rows=rows)


def chance(db, path, *, progress=None, cancel=None):
    """Report physical deals conditional on reaching this chance node."""
    parent = node(db, path)
    if parent["kind"] != "chance":
        raise ValueError("expected a chance node")
    reach = parent["absoluteReach"]
    cards = []
    if progress or cancel:
        from cuda.worker.game import DECK
        legal = [card for card in DECK if card not in parent["board"]]
        children = (db.summary([*path, c]) for c in legal)
    else:
        children = db.children(path)
    for i, child in enumerate(children, 1):
        if cancel and cancel():
            raise InterruptedError("board report cancelled")
        if progress:
            progress(i, len(legal))
        card = child["path"][-1]
        cards.append(dict(_summary(child), card=card,
                          probability=_ratio(child["absoluteReach"], reach)))
    if not isclose(_total(c["absoluteReach"] for c in cards), reach, rel_tol=1e-9):
        raise ValueError("chance children do not conserve reach")
    return dict(node=parent, cards=cards)


def chance_menu(db, path):
    """Navigation-only contract, distinct from the full analytical report."""
    fast = getattr(db, "chance_menu", None)
    if fast is not None:
        return fast(path)
    # Indexed historical readers already have child summaries resident.
    # Preserve their authenticated path/ordering/probability semantics.
    full = chance(db, path)
    parent = full["node"]
    return dict(schema="chance-menu/1", gameId=parent.get("gameId", db.meta["gameId"]),
                path=parent["path"], board=parent["board"],
                absoluteReach=parent["absoluteReach"],
                probabilityStatus="known" if parent["absoluteReach"] else "unreachable",
                cards=[dict(card=c["card"], probability=c["probability"]) for c in full["cards"]])


def _identity(db, key):
    value = db.meta.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {key}")
    return value


def _difference(a, b):
    if a is None or b is None:
        return None
    if isinstance(a, list):
        return [_difference(x, y) for x, y in zip(a, b, strict=True)]
    return b - a


def compare(db, other, path):
    """Second policy minus first, each under its own reach distribution."""
    game = _identity(db, "gameId")
    if game != _identity(other, "gameId") or db.meta.get("units") != other.meta.get("units"):
        raise ValueError("different gameId or units")
    before, after = node(db, path), node(other, path)
    for key in ("path", "board", "kind", "actor", "actions", "potBb"):
        if before[key] != after[key]:
            raise ValueError(f"different {key}")
    if _line(db, path) != _line(other, path):
        raise ValueError("different action line")
    delta = {k: _difference(before[k], after[k])
             for k in ("absoluteReach", "ev", "eq", "eqr", "frequencies")}
    freq = delta["frequencies"]
    delta["frequencyPp"] = None if freq is None else [100 * d for d in freq]
    return dict(gameId=game, before=before, after=after, delta=delta)


def _line(db, path):
    # Equal indices can name different bet sizes. Keep the actor and menu at
    # every decision, replacing only physical deal cards with a wildcard.
    line = []
    for i, step in enumerate(path):
        if isinstance(step, str):
            line.append({"deal": True})
        else:
            parent = db.summary(path[:i])
            line.append(dict(actor=parent["actor"], actions=parent["actions"], index=step))
    return line


def aggregate(samples):
    """Aggregate a common action line under external weights times absolute reach."""
    signature = None
    entries, inputs = [], []
    for db, path, weight in samples:
        if type(weight) not in (int, float) or not 0 <= weight <= float_info.max:
            raise ValueError("expected a finite nonnegative sample weight")
        summary = node(db, path)
        current = dict(contextId=_identity(db, "contextId"), currency="bb",
                       boardLength=len(summary["board"]), line=_line(db, summary["path"]),
                       kind=summary["kind"], actor=summary["actor"], actions=summary["actions"])
        if "units" in db.meta:
            current["units"] = db.meta["units"]
        if signature is None:
            signature = current
        elif signature != current:
            raise ValueError("different contextId, units, street, line or actions")
        mass = weight * summary["absoluteReach"]
        entries.append((weight, mass, summary))
        inputs.append(dict(path=summary["path"], board=summary["board"], weight=weight,
                           absoluteReach=summary["absoluteReach"], reachWeight=mass))

    prior = _total(w for w, _, _ in entries)
    if not prior:
        raise ValueError("expected positive total sample weight")
    reached = _total(m for _, m, _ in entries)
    result = dict(signature, samples=inputs, totalWeight=prior, reachWeight=reached,
                  absoluteReach=reached / prior, frequencies=None,
                  unreachableWeight=_total(w for w, _, s in entries if not s["absoluteReach"]))
    coverage = {}
    for seat in (0, 1):
        width = len(signature["actions"]) if signature["actor"] == seat else 0
        observations = [_Observation(w, m, s["potBb"], s["ev"][seat], s["eq"][seat],
                                     s["frequencies"]) for w, m, s in entries]
        stats, covered = _pool(observations, width)
        for key in ("ev", "eq", "eqr"):
            result.setdefault(key, []).append(stats[key])
            coverage.setdefault(key, []).append(covered[key])
        if width:
            result["frequencies"] = stats["frequencies"]
            coverage["frequencies"] = covered["frequencies"]
    return dict(result, coverage=coverage)
