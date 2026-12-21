"""A deterministic two-coordinate design and a score-driven search on legal cbb."""

from functools import lru_cache
from math import isfinite
from spot import FIXED
import numpy as np

LOW, HIGH, GAP = 100, 750, 60
TRIALS, PREFIX = 8, 4
LENGTH, NUGGET, EXCLUDE = 0.58, 0.06, 0.085
BONUS = (1.1, 0.8, 0.55, 0.35)


@lru_cache(1)
def domain():
    # Float arrays here approximate the nomination score only. Every worker
    # receives a pair of integer centiblinds. No poker tree is built here.
    i, j = np.triu_indices(HIGH - LOW + 1, k=GAP)
    pairs = np.column_stack((i + LOW, j + LOW))
    return pairs, np.log(pairs)


def squared(z, center):
    d = z - center
    return np.einsum("ij,ij->i", d, d)


def row(a):
    return tuple(map(int, a))


@lru_cache(1)
def design():
    """Cover log-prices equally. Keep the reference as the first center."""
    pairs, z = domain()
    weights = 1.0 / (pairs[:, 0] * pairs[:, 1])
    fixed = int(np.flatnonzero(np.all(pairs == FIXED, axis=1))[0])
    chosen = [fixed]
    distances = squared(z, z[fixed])
    for _ in range(TRIALS - 1):
        i = int(np.argmax(distances))
        chosen.append(i)
        distances = np.minimum(distances, squared(z, z[i]))
    for _ in range(20):
        nearest = np.argmin(np.stack([squared(z, z[k]) for k in chosen]), axis=0)
        new = [fixed]
        for i in range(1, TRIALS):
            match = nearest == i
            center = np.average(z[match], axis=0, weights=weights[match])
            new.append(int(np.argmin(squared(z, center))))
        if chosen == new:
            break
        chosen = new
    # Prefix shared by both arms, spread before any game feedback.
    order = [fixed]
    while len(order) < TRIALS:
        order.append(
            max(
                (i for i in chosen if i not in order),
                key=lambda i: min(float(np.sum((z[i] - z[j]) ** 2)) for j in order),
            )
        )
    return tuple(row(pairs[i]) for i in order)


def kernel(radius):
    x = np.sqrt(3.0) * radius / LENGTH
    return (1 + x) * np.exp(-x)


def move(history):
    """Maximize the fitted pair score plus a diminishing exploration bonus."""
    n = len(history)
    if not PREFIX <= n < TRIALS:
        raise ValueError("feedback outside schedule")
    pairs, z = domain()
    x = np.log([r["pair"] for r in history])
    scores = np.array([r["score"] for r in history], dtype=float)
    if not np.all(np.isfinite(scores)):
        raise ValueError("non-finite feedback")
    scale = max(float(scores.std()), 1e-8)
    y = (scores - scores.mean()) / scale
    gram = kernel(np.stack([np.sqrt(squared(x, u)) for u in x]))
    # Small regularized Gram system. 'novelty' is a design heuristic,
    # never an error bar for game value.
    inv = np.linalg.solve(gram + NUGGET * np.eye(n), np.eye(n))
    radii = np.stack([np.sqrt(squared(z, u)) for u in x])
    k = kernel(radii)
    fit = np.einsum("i,ij->j", inv @ y, k)
    novelty = np.sqrt(np.maximum(0, 1 - np.einsum("ij,ik,jk->k", inv, k, k)))
    acquisition = fit + BONUS[n - PREFIX] * novelty
    ok = radii.min(axis=0) >= EXCLUDE
    if n == PREFIX:
        # Demand a genuine two-coordinate out-of-design evaluation.
        ok &= ~np.isin(pairs, np.array(design()).ravel()).any(axis=1)
    if not np.any(ok):
        raise ValueError("no novel proposal")
    i = int(np.argmax(np.where(ok, np.round(acquisition, 11), -np.inf)))
    return row(pairs[i]), dict(
        rule="feedback",
        bonus=BONUS[n - PREFIX],
        raw_prediction_bb=float(scores.mean() + scale * fit[i]),
        novelty=float(novelty[i]),
        score_mean_bb=float(scores.mean()),
        score_sd_bb=scale,
        closest_log_distance=float(radii[:, i].min()),
        domain_points=len(pairs),
        eligible_points=int(ok.sum()),
    )


def propose(arm, history):
    if arm not in ("locked", "adaptive") or not 0 <= len(history) < TRIALS:
        raise ValueError("bad search state")
    if arm == "locked" or len(history) < PREFIX:
        return design()[len(history)], dict(
            rule="locked" if len(history) >= PREFIX else "shared"
        )
    return move(history)


def score(curve):
    # Both are *root* values over all compatible deals, including BB leads.
    points = {c["rounds"]: c["sb_ev"] for c in curve}
    v = 0.5 * (points[96] + points[128])
    if not isfinite(v):
        raise ValueError("invalid joint score")
    return v


def choose(history):
    if len(history) != TRIALS:
        raise ValueError("incomplete search")
    return tuple(max(history, key=lambda h: h["score"])["pair"])
