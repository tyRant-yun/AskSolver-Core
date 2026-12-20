"""Seven-card hand comparison for the CPU study importer."""
from collections import Counter

import numpy as np


def _straight(ranks):
    values = set(ranks)
    if 14 in values:
        values.add(1)
    run = 0
    for r in range(14, 0, -1):
        run = run + 1 if r in values else 0
        if run == 5:
            return r + 4
    return 0


def _strength(cards):
    ranks = ["23456789TJQKA".index(c[0]) + 2 for c in cards]
    counts = Counter(ranks)
    ordered = sorted(counts, reverse=True)
    suit, size = Counter(c[1] for c in cards).most_common(1)[0]
    if size >= 5:
        flush = sorted((r for r, c in zip(ranks, cards) if c[1] == suit), reverse=True)
        top = _straight(flush)
        # Five suited cards leave too few off-suit cards for quads or a boat.
        return (8, top) if top else (5, *flush[:5])
    for r in ordered:
        if counts[r] == 4:
            return (7, r, next(x for x in ordered if x != r))
    triples = [r for r in ordered if counts[r] == 3]
    pairs = [r for r in ordered if counts[r] >= 2]
    if triples and len(pairs) >= 2:
        return (6, triples[0], next(r for r in pairs if r != triples[0]))
    top = _straight(ordered)
    if top:
        return (4, top)
    if triples:
        return (3, triples[0], *[r for r in ordered if r != triples[0]][:2])
    if len(pairs) >= 2:
        return (2, *pairs[:2], next(r for r in ordered if r not in pairs[:2]))
    if pairs:
        return (1, pairs[0], *[r for r in ordered if r != pairs[0]][:3])
    return (0, *ordered[:5])


def showdown(board, hands):
    """Comparison matrix. The caller masks board and private collisions."""
    scores = [[_strength((*board, h[:2], h[2:])) if h[:2] not in board and h[2:] not in board else ()
               for h in side] for side in hands]
    ordinal = {score: i for i, score in enumerate(sorted(set(scores[0] + scores[1])))}
    a, b = [np.array([ordinal[x] for x in side]) for side in scores]
    return np.sign(a[:, None] - b).astype(np.int8)
