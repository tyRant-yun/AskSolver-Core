"""Build JSON lock requests from complete decision reports."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def _request(report, kind):
    if report["kind"] != "decision":
        raise ValueError("locks require a decision")
    digest = hashlib.sha256(json.dumps(
        report, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()).hexdigest()
    return {**{key: report[key] for key in ("path", "board", "actor", "actions")},
            "kind": kind, "reportSha256": digest}


def manual(report, rows):
    """rows maps actor combos to fixed probabilities by action label."""
    request = _request(report, "manual")
    if not isinstance(rows, dict) or not rows:
        raise ValueError("expected at least one row")
    labels = report["actions"]
    combos = {row["combo"] for row in report["rows"][report["actor"]]}
    board = set(report["board"])
    for combo, fixed in rows.items():
        if combo not in combos or board.intersection((combo[:2], combo[2:])):
            raise ValueError("unknown or blocked combo")
        if not isinstance(fixed, dict) or not fixed or fixed.keys() - set(labels):
            raise ValueError("unknown or empty actions")
        if not all(0 <= number(x) <= 1 for x in fixed.values()):
            raise ValueError("invalid probability")
        total = math.fsum(fixed.values())
        if total > 1 + 1e-12 or (len(fixed) == len(labels) and abs(total - 1) > 1e-12):
            raise ValueError("infeasible row")
    return dict(request, rows=rows)


def aggregate(report, *, action, delta_pp):
    """Set one aggregate equality, leaving allocation to constrained training."""
    request = _request(report, "aggregate")
    labels = report["actions"]
    if type(action) is int and 0 <= action < len(labels):
        action = labels[action]
    if action not in labels or len(labels) < 2:
        raise ValueError("expected a legal action and at least one alternative")
    rows = report["rows"][report["actor"]]
    total = math.fsum(row["jointMass"] for row in rows)
    if total <= 0:
        raise ValueError("no joint reach")
    index = labels.index(action)
    reference = math.fsum(row["jointMass"] * row["strategy"][index]
                          for row in rows if row["jointMass"] > 0) / total
    target = reference + number(delta_pp) / 100
    if not -1e-12 <= target <= 1 + 1e-12:
        raise ValueError("infeasible frequency")
    return dict(request, action=action, deltaPp=delta_pp,
                reference=reference, target=min(1., max(0., target)))


def _allocation(mass, utility, scale, amount):
    """Allocate amount by a common logit shift, weighted by available mass."""
    if amount <= 0:
        return np.zeros_like(mass)
    if amount >= mass.sum():
        return np.ones_like(mass)
    # Center at the weighted quantile to avoid cancellation for cold models.
    order = np.argsort(-utility)
    pivot = np.searchsorted(np.cumsum(mass[order]), amount)
    with np.errstate(over="ignore"):
        scores = (utility - utility[order[min(pivot, len(order)-1)]]) / scale
    low, high = -64., 64.
    for _ in range(64):
        shift = (low + high) / 2
        fraction = 1 / (1 + np.exp(-np.clip(scores + shift, -700, 700)))
        if mass @ fraction < amount:
            low = shift
        else:
            high = shift
    return fraction


def plan(report, *, action, delta_pp, temperature):
    """EV-guided directional adjustment, fixing all legal actor rows."""
    req = aggregate(report, action=action, delta_pp=delta_pp)
    scale = number(temperature) * report["potBb"]
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("temperature times node pot must be finite and positive")
    labels = report["actions"]
    j = labels.index(req["action"])
    board = set(report["board"])
    rows = [row for row in report["rows"][report["actor"]]
            if not board.intersection((row["combo"][:2], row["combo"][2:]))]
    strategy = np.array([row["strategy"] for row in rows], dtype=float)
    weights = np.array([row["jointMass"] for row in rows], dtype=float)
    weights /= weights.sum()
    delta = req["target"] - req["reference"]
    if delta:
        active = weights > 0
        p = strategy[active]
        ev = np.asarray([row["actionEv"] for row in rows if row["jointMass"] > 0])
        others = p.copy()
        others[:, j] = 0
        total = others.sum(axis=1, keepdims=True)
        uniform = (np.arange(len(labels)) != j) / (len(labels) - 1)
        mix = np.divide(others, total, out=np.broadcast_to(uniform, p.shape).copy(),
                        where=total > 0)
        sign = 1 if delta > 0 else -1
        capacity = 1 - p[:, j] if delta > 0 else p[:, j]
        advantage = ev[:, j] - (mix * ev).sum(axis=1)
        fraction = _allocation(weights[active] * capacity, sign * advantage, scale, abs(delta))
        updated = np.clip(p[:, j] + sign * capacity * fraction, 0., 1.)
        strategy[active] = mix * (1 - updated[:, None])
        strategy[active, j] = updated
    if abs(weights @ strategy[:, j] - req["target"]) > 1e-10:
        raise ValueError("frequency allocation lost precision")
    fixed = {row["combo"]: dict(zip(labels, values.tolist()))
             for row, values in zip(rows, strategy)}
    return dict(req, kind="plan", temperature=temperature, rows=fixed)
