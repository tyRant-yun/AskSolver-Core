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


class _TerminalProjection:
    """One non-reusable pair of FP64 planes, shared only by exact subpartitions."""
    def __init__(self, db, pos, start, seat, extra, limit):
        import numpy as np
        self.db, self.pos, self.start, self.seat = db, pos, start, seat
        self.width = db._game.widths[seat]
        self.count = len(db._node(pos.index).edges)
        self.buckets = np.zeros((2, self.width, 6), dtype="<f8")
        self.parts = np.zeros((2, self.width, self.count, 3), dtype="<f8")
        self.extra, self.limit = extra, limit
        self.visited = self.units = 0

    def charge(self, nodes, units):
        from . import policy_views as views
        self.visited += nodes
        self.units += units
        if self.limit is not None and self.visited > self.limit:
            raise views.ResourceBudgetExceeded("attribution node budget exceeded", "VALUE_LIMIT_ATTRIBUTION_NODES",
                                               stage="attribution", unit="nodes", required=self.limit+1,
                                               limit=self.limit, partial=True)
        widths = self.db._game.widths
        if self.visited*sum(widths)+self.units > views.MAX_STREAM_VISIT_CELLS:
            raise views._cell_limit(self.visited, self.units, widths, 1, "attribution", partial=True)

    def after(self, tag, actor, edge, move):
        first, bucket, acted = tag
        if actor == self.seat:
            if move > 0:
                bucket = 5
            elif move == -1:
                bucket = max(bucket, 4)
        return (edge if first is None else first, bucket, acted or (move != -2 and actor != self.seat))

    def initial(self, prefix):
        # For a river partition, replay only public action identities before
        # its deal. The actual card can never change which earlier action led here.
        tag = (None, 3, False)
        index = self.pos.index
        for edge in prefix[len(self.start):]:
            n = self.db._node(index)
            move, index = n.edges[edge]
            tag = self.after(tag, n.seat, edge, move)
        return tag

    def label(self, node, tag):
        first, bucket, acted = tag
        if node.kind == "f":
            bucket = 0 if node.seat == self.seat else 2 if acted else 1
        if first is None:
            raise ValueError("terminal without first decision")
        return 6*first+bucket

    def arguments(self):
        initial = self.db._game.pot/2+self.pos.paid[self.seat]
        return (self.seat, self.count, len(self.pos.board), initial, self.buckets.ctypes.data,
                self.parts.ctypes.data)


def policy_attribution(db, cache, path, seat, cancel=None, *, limit=None):
    """One bounded terminal walk per reached actor, covering all hands.

    The public tree is physical. Reach excludes the public deal probability.
    A turn that ends by a fold must never divide by 44. On a dealt river
    all four private cards are dead, even for a single-hand projection.
    """
    from .policy_views import _cancel, _check_projection_source, metric_query
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("invalid attribution limit")

    _cancel(cancel)
    _check_projection_source(db, cache)
    start = db._key(path)
    pos = db._position(start)
    node, g = db._node(pos.index), db._game
    if (type(seat) is not int or seat not in (0, 1) or len(pos.board) not in (4, 5)
            or node.kind != "d" or node.seat != seat):
        raise ValueError("expected a turn or river decision for the actor")
    width, count = g.widths[seat], len(node.edges)
    # Bound the result graph and scratch *before* allocating per-hand parts.
    # These accumulators are live during the selected native projection.
    extra = (4096 + 2048 * count) * width
    cache.budget.admit(extra, stage="attribution")
    trace = _TerminalProjection(db, pos, start, seat, extra, limit)
    root = metric_query(db, cache, start, seat, cancel, attribution=trace)
    rows = root["rows"]
    total = fsum(row["jointMass"] for row in rows)
    if total <= 0 or [r["combo"] for r in rows] != list(g.hands[seat]):
        raise ValueError("unreachable decision or mismatched physical rows")
    buckets, parts = trace.buckets, trace.parts
    result = []
    for i, row in enumerate(rows):
        _cancel(cancel)
        base = row["jointMass"]
        weight = fsum(buckets[0, i])
        if abs(weight-base) > 1e-7*base:
            raise ValueError("terminal reach mismatch")
        if not base:
            continue
        probabilities, contributions = (buckets[:, i]/weight).tolist()
        value = fsum(contributions)
        if not isfinite(value) or abs(value-row["ev"]) > .001 + 1e-5*abs(row["ev"]):
            raise ValueError("attribution value mismatch")
        outcomes = []
        for action, frequency in enumerate(row["strategy"]):
            action_mass, action_evs = (parts[:, i, action]/weight).tolist()
            if abs(fsum(action_mass)-frequency) > 1e-7:
                raise ValueError("first action reach mismatch")
            ref = frequency*row["actionEv"][action]
            if abs(fsum(action_evs)-ref) > .001*frequency + 1e-5*abs(ref):
                raise ValueError("first action value mismatch")
            for label, prob, ev in zip(("fold","opponentFold","showdown"), action_mass, action_evs):
                if prob:
                    outcomes.append(dict(action=action, outcome=label, probability=prob, ev=ev))
        result.append(dict(combo=row["combo"], reach=base/total, probabilities=probabilities,
                           contributions=contributions, totalEv=value, nodeEv=row["ev"], parts=outcomes))
    _check_projection_source(db, cache)
    return dict(node=root["node"], seat=seat, rows=result, visitedNodes=trace.visited,
                evaluation=dict(method="fixed-policy-attribution/1", archiveSha256=cache.source,
                                evaluatorSha256=cache.evaluator))
