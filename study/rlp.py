"""Import a complete bounded window of a worker game on CPU."""
from __future__ import annotations

from functools import cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import accumulate
import json
from pathlib import Path
import sys

import numpy as np

from .cards import showdown
from .model import Game, Node

_WORKER = Path(__file__).resolve().parents[1] / "cuda" / "worker"
W4 = "alternating-dcfr-1.5-0-3-f32/1"


def _reader(algorithm):
    # The worker uses sibling imports and binds its DCFR identity at module
    # scope. As in benchmarks/framework/tts_run.py, use a private reader.
    for name in ("build", "game", "audit"):
        if name in sys.modules and Path(getattr(sys.modules[name], "__file__", "")).resolve() != _WORKER / f"{name}.py":
            raise ImportError(f"worker module name already in use: {name}")
    spec = spec_from_file_location("_study_reader", _WORKER / "reader.py")
    reader = module_from_spec(spec)
    sys.path.insert(0, str(_WORKER))
    try:
        spec.loader.exec_module(reader)
    finally:
        sys.path.pop(0)
    if algorithm == W4:
        reader.DCFR = W4
    return reader


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load(path, manifest, prefix=(), *, algorithm=None, max_nodes=20000, max_cells=20000000):
    """Pin the complete archive, then read the selected policy in worker order.

    Standard algorithms are recognized by the worker. Gamma 3 requires an
    explicit W4 identifier. No other experimental algorithm is enabled.
    """
    path = Path(path)
    if path.suffix != ".rlp" or not isinstance(manifest, str) or len(manifest) != 64:
        raise ValueError("expected .rlp and pinned manifest SHA-256")
    reader = _reader(algorithm)
    with reader.open_session_archive(path) as fp:
        identity = reader.file_identity(fp)
        raw, tree, summary = reader.metadata(fp, manifest)
        if algorithm is not None and summary["algorithm"] != algorithm:
            raise ValueError("unexpected policy algorithm")
        bases = list(accumulate(reader.bank_sizes(tree), initial=0))

        def strategy(group, i, n):
            rows = reader.strategy(fp, tree, bases, group, i, n)
            # Blocked worker rows have no policy bytes. Use stochastic padding
            # internally, but reports expose null and zero reach for them.
            pad = [1 / len(n.edges)] * len(n.edges)
            return np.array([row if row is not None else pad for row in rows])

        source = dict(manifestSha256=manifest, inputSha256=summary["inputSha256"],
                      algorithm=summary["algorithm"], rounds=summary["gpu"]["rounds"])
        result = _window(reader, raw, tree, strategy, prefix, source, max_nodes, max_cells)
        if reader.file_identity(fp) != identity:
            raise ValueError("archive changed while loading")
        return result


def from_spec(spec, prefix=(), *, max_nodes=20000, max_cells=20000000):
    """Build the same game with uniform play, including along the prefix."""
    reader = _reader(None)
    raw = reader.Game(spec)
    tree = reader.Tree(raw)

    def strategy(group, i, n):
        return np.full((raw.widths[n.seat], len(n.edges)), 1 / len(n.edges))

    source = dict(inputSha256=_digest(spec), algorithm="uniform", rounds=0)
    return _window(reader, raw, tree, strategy, prefix, source, max_nodes, max_cells)


def _window(reader, raw, tree, strategy, prefix, source, max_nodes, max_cells):
    if type(prefix) not in (tuple, list) or len(prefix) > 24:
        raise ValueError("invalid worker prefix")
    if any(type(x) is not int or x <= 0 for x in (max_nodes, max_cells)):
        raise ValueError("expected positive window limits")
    deck = reader.DECK

    def lookup(i):
        return tree.trunk[i] if i < tree.ntrunk else tree.group[i - tree.ntrunk]

    def advance(i, group, board, paid, step):
        n = lookup(i)
        if n.kind == "c":
            if type(step) is not str or step not in deck or step in board:
                raise ValueError("expected a legal board card")
            ordinal = [c for c in deck if c not in board].index(step)
            if group == 0:
                group, ordinal = ordinal + 1, 0
            return n.edges[ordinal][1], group, board + (step,), paid
        if n.kind != "d" or type(step) is not int or not 0 <= step < len(n.edges):
            raise ValueError("expected a legal action index")
        move, child = n.edges[step]
        # Track contributions from the original flop in integer cbb. Targets
        # reset every street; the decision amount is its starting pot.
        if move > 0:
            target = (n.amount - raw.pot) // 2 + move
            paid = (target, paid[1]) if n.seat == 0 else (paid[0], target)
        elif move == -1:
            paid = (max(paid),) * 2
        elif move == -2:
            paid = (min(paid),) * 2
        return child, group, board, paid

    i = group = 0
    board = tuple(raw.spec["board"])
    paid = (0, 0)
    weights = [np.array(w, dtype=float) for w in raw.weights]
    for step in prefix:
        n = lookup(i)
        state = advance(i, group, board, paid, step)
        if n.kind == "d":
            weights[n.seat] *= strategy(group, i, n)[:, step]
        else:
            bit = 1 << deck.index(step)
            for w, side in zip(weights, raw.masks):
                w *= [not (mask & bit) for mask in side]
        i, group, board, paid = state

    def count(index):
        n = lookup(index)
        # One shared turn template represents all 49 physical turn cards.
        copies = 49 if n.kind == "c" and index < tree.ntrunk else 1
        return 1 + copies * sum(count(j) for _, j in n.edges)

    nodes = count(i)
    cells = nodes * raw.widths[0] * raw.widths[1]
    if nodes > max_nodes or cells > max_cells:
        raise ValueError(f"complete window requires {nodes} nodes and {cells} pair cells "
                         f"(limits {max_nodes}, {max_cells})")

    offset = min(paid)
    hands = tuple(tuple(side) for side in raw.hands)
    policy = {}

    @cache
    def comparison(runout):
        return showdown(runout, hands)

    def expand(i, group, board, paid, path):
        n = lookup(i)
        node = Node(board, tuple((p - offset) / 100 for p in paid))
        if n.kind == "f":
            reward = n.amount / 100 * (-1 if n.seat == 0 else 1)
            node.payoff = np.full(raw.widths, reward)
            return node
        if n.kind == "s":
            node.payoff = comparison(tuple(sorted(board))) * (n.amount / 100)
            return node
        if n.kind == "c":
            steps = [c for c in deck if c not in board]
        else:
            node.actor = n.seat
            verb = "raise-to" if n.edges[0][0] == -2 else "bet-to"
            node.actions = tuple(
                {0: "check", -1: "call", -2: "fold"}[move] if move <= 0 else f"{verb}:{move}"
                for move, _ in n.edges)
            policy[path] = strategy(group, i, n)
            steps = range(len(n.edges))
        for step in steps:
            state = advance(i, group, board, paid, step)
            node.children[step] = expand(*state, path + (step,))
        return node

    root = expand(i, group, board, paid, ())
    comparison.cache_clear()
    reach = reader.joint(raw.masks, weights) / reader.joint(raw.masks, raw.weights)
    source.update(prefix=list(prefix), nodes=nodes, sourceBoard=list(raw.spec["board"]),
                  contextId=_digest({k: v for k, v in raw.spec.items() if k != "board"}),
                  absoluteReach=reach / (1, 45, 1980)[len(board) - 3])
    if lookup(i).kind == "f":
        source["terminal"] = "fold"
    return Game(root, (raw.pot + 2 * offset) / 100, hands, tuple(weights), source), policy
