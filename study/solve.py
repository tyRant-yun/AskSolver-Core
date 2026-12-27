"""CPU reference solver for bounded, explicit heads-up public trees."""
from __future__ import annotations

import numpy as np

from . import locks
from .evaluate import reports
from .model import at


class _Rows:
    """Each row is a fixed vector plus a scaled simplex on its free actions."""

    def __init__(self, shape):
        self.fixed = np.zeros(shape)
        self.free = np.ones(shape, dtype=bool)

    def set(self, i, j, probability):
        if not self.free[i, j].all():
            raise ValueError("overlapping locks")
        self.fixed[i, j] = probability
        self.free[i, j] = False

    def mix(self, preference):
        mass = np.where(self.free, preference, 0.)
        empty = mass.sum(axis=1) == 0
        mass[empty] = self.free[empty]
        residual = np.maximum(0., 1 - self.fixed.sum(axis=1, keepdims=True))
        total = mass.sum(axis=1, keepdims=True)
        return self.fixed + residual * (mass / np.where(total > 0, total, 1.))

    def best(self, values):
        choice = np.argmax(np.where(self.free, values, -np.inf), axis=1)
        return self.mix(_pure(choice, values.shape))


def _pure(choice, shape):
    result = np.zeros(shape)
    result[np.arange(len(choice)), choice] = 1
    return result


def _simplex(y):
    """Euclidean projection onto one probability simplex per row."""
    ordered = np.sort(y, axis=1)[:, ::-1]
    offset = (ordered.cumsum(axis=1) - 1) / np.arange(1, y.shape[1] + 1)
    return np.maximum(0., y - offset.max(axis=1, keepdims=True))


class _Aggregate:
    """One equality across actor hands with fixed upstream own reach."""

    def __init__(self, report, request):
        rows = report["rows"][report["actor"]]
        self.mass = np.array([row["jointMass"] for row in rows], dtype=float)
        self.mass /= self.mass.sum()
        self.reach = np.array([row["reach"] for row in rows], dtype=float)
        self.action = report["actions"].index(request["action"])
        self.target = request["target"]
        self.energy = 0.

    def project(self, y):
        # The equality's Lagrange multiplier shifts just the target column.
        j = self.action
        if self.target in (0., 1.):
            y = y.copy()
            y[self.mass > 0, j] = (4 if self.target else -4) * (abs(y).max() + 1)
            return _simplex(y)
        shifted = y.copy()
        limit = 2 * abs(y).max() + 2
        bound = limit / max(self.mass[self.mass > 0].min(), 1e-15 / len(y))
        low, high = -bound, bound
        for _ in range(128):
            middle = (low + high) / 2
            shifted[:, j] = y[:, j] + np.clip(middle * self.mass, -limit, limit)
            p = _simplex(shifted)
            error = self.mass @ p[:, j] - self.target
            if abs(error) < 1e-13:
                return p
            if error > 0:
                high = middle
            else:
                low = middle
        raise ValueError("aggregate projection lost precision")

    def step(self, strategy, values):
        # AdaGrad scalar steps on linear counterfactual payoffs, projected
        # before every play. Constant per-row shifts do not affect actions.
        gradient = self.reach[:, None] * (values - values.mean(axis=1, keepdims=True))
        self.energy += np.square(gradient).sum()
        if self.energy == 0:
            return strategy
        return self.project(strategy + gradient * np.sqrt(len(strategy) / self.energy))

    def best(self, values):
        # Fractional knapsack. Zero reference mass hands stay unconstrained.
        j = self.action
        alternatives = values.copy()
        alternatives[:, j] = -np.inf
        best = np.argmax(alternatives, axis=1)
        gain = (values[:, j] - alternatives.max(axis=1)) * self.reach
        indices = np.flatnonzero(self.mass > 0)
        order = indices[np.argsort(-gain[indices] / self.mass[indices])]
        take = (gain > 0).astype(float)
        capacity = self.mass[order]
        before = np.r_[0., capacity.cumsum()[:-1]]
        take[order] = np.clip((self.target - before) / capacity, 0., 1.)
        result = _pure(best, values.shape) * (1 - take[:, None])
        result[:, j] = take
        return result


def _validate(report, request):
    kind = request["kind"]
    if kind == "manual":
        expected = locks.manual(report, request["rows"])
    elif kind == "plan":
        expected = locks.plan(report, action=request["action"], delta_pp=request["deltaPp"],
                              temperature=request["temperature"])
    elif kind == "aggregate":
        expected = locks.aggregate(report, action=request["action"], delta_pp=request["deltaPp"])
    else:
        raise ValueError("unknown lock type")
    if request != expected or type(request["actor"]) is not int:
        raise ValueError("lock does not match reference decision")


def _compile(game, policy, requests, mode):
    paths = set()
    for request in requests:
        path = tuple(request["path"])
        if any(type(step) not in (int, str) for step in path):
            raise ValueError("invalid lock path")
        if path in paths:
            raise ValueError("combine all locks at a decision in one request")
        paths.add(path)
    # Consume the complete iterator for the producer's input validation.
    selected = {tuple(r["path"]): r for r in reports(game, policy) if tuple(r["path"]) in paths}
    constraints = {path: _Rows(p.shape) for path, p in policy.items()}
    frozen = set()
    seats = set()
    for request in requests:
        path = tuple(request["path"])
        report = selected[path]
        _validate(report, request)
        actor = report["actor"]
        seats.add(actor)
        if request["kind"] == "aggregate":
            constraints[path] = _Aggregate(report, request)
            for i in range(len(path)):
                prefix = path[:i]
                if at(game, prefix).actor == actor:
                    if prefix in paths:
                        raise ValueError("aggregate requires unlocked same-seat ancestors")
                    frozen.add(prefix)
        else:
            for combo, row in request["rows"].items():
                i = game.hands[actor].index(combo)
                for label, probability in row.items():
                    constraints[path].set(i, report["actions"].index(label), probability)

    for prefix in frozen:
        constraints[prefix].set(slice(None), slice(None), policy[prefix])
    responder = None
    if mode == "response":
        if len(seats) != 1 or any(req["kind"] == "aggregate" for req in requests):
            raise ValueError("response needs row locks for exactly one fixed seat")
        fixed = seats.pop()
        responder = 1 - fixed
        for path, p in policy.items():
            if at(game, path).actor == fixed:
                projected = constraints[path].mix(p)
                rows = constraints[path] = _Rows(p.shape)
                rows.set(slice(None), slice(None), projected)
    return constraints, selected, frozen, responder


class _Tree:
    def __init__(self, game):
        self.game = game
        self.weights = tuple(np.asarray(w, dtype=float) for w in game.weights)
        self.holes = [[{hand[:2], hand[2:]} for hand in hands] for hands in game.hands]
        self.compatible = np.array([[not a & b for b in self.holes[1]] for a in self.holes[0]])
        self.mask = {}
        for seat in (0, 1):
            for card in {card for hand in self.holes[seat] for card in hand}:
                self.mask[seat, card] = np.array([card not in hand for hand in self.holes[seat]])
        self.weights = tuple(w * np.array([not h.intersection(game.root.board) for h in hands])
                             for w, hands in zip(self.weights, self.holes))
        self.mass = self.weights[0] @ self.compatible @ self.weights[1]
        if not np.isfinite(self.mass) or self.mass <= 0:
            raise ValueError("no compatible root deal")
        # The private-deal mask never changes between iterations. Reuse the
        # filtered matrices on wide river windows without retaining thousands
        # of tiny allocations or exceeding the cache budget on deeper trees.
        self._terminal = {}
        self._remaining = 96 * 1024 * 1024

    def payoff(self, node):
        key = id(node)
        if key in self._terminal:
            return self._terminal[key]
        matrix = np.where(self.compatible, node.payoff, 0.)
        if 4096 <= matrix.nbytes <= self._remaining:
            self._terminal[key] = matrix
            self._remaining -= matrix.nbytes
        return matrix

    def value(self, policy, seat, choose=None):
        """A vector per hero hand passed up the tree, summing opponent reach.

        Own reach is used only for averaging. No per-deal maximization.
        """
        other = 1 - seat

        def visit(node, path, own, opponent):
            if node.kind == "terminal":
                payoff = self.payoff(node)
                return payoff @ opponent if seat == 0 else -(opponent @ payoff)
            if node.kind == "chance":
                result = np.zeros_like(own)
                for card, child in node.children.items():
                    valid = self.mask.get((seat, card), 1)
                    legal = self.mask.get((other, card), 1)
                    result += valid * visit(child, path + (card,), own * valid, opponent * legal)
                return result / (52 - len(node.board) - 4)
            p = policy[path]
            if node.actor == other:
                result = np.zeros_like(own)
                for a, child in node.children.items():
                    result += visit(child, path + (a,), own, opponent * p[:, a])
                return result
            values = np.column_stack([
                visit(node.children[a], path + (a,), own * p[:, a], opponent)
                for a in range(len(node.actions))
            ])
            strategy = choose(path, values, own) if choose is not None else p
            return (values * strategy).sum(axis=1)

        cf = visit(self.game.root, (), self.weights[seat], self.weights[other])
        return float(self.weights[seat] @ cf / self.mass)


def _equilibrium(tree, initial, constraints, rounds, cancel=None):
    current = {path: c.project(initial[path]) if isinstance(c, _Aggregate)
               else c.mix(initial[path]) for path, c in constraints.items()}
    regrets = {path: np.zeros_like(p) for path, p in current.items()}
    average = {path: np.zeros_like(p) for path, p in current.items()}

    def update(path, values, own):
        c = constraints[path]
        p = current[path]
        average[path] += own[:, None] * p
        if isinstance(c, _Aggregate):
            following[path] = c.step(p, values)
        else:
            # Action j corresponds to placing all *residual* mass on j.
            # Divide the regrets by the constant residual for this row.
            free = np.where(c.free, p, 0.)
            mass = free.sum(axis=1, keepdims=True)
            mean = (free * values).sum(axis=1, keepdims=True) / np.where(mass > 0, mass, 1.)
            regrets[path] = np.where(c.free, np.maximum(0., regrets[path] + values - mean), 0.)
            following[path] = c.mix(regrets[path])
        return p

    for _ in range(rounds):
        if cancel is not None and cancel():
            raise InterruptedError("constrained solve cancelled")
        following = {}
        for seat in (0, 1):
            tree.value(current, seat, update)
        current = following
    for path, total in average.items():
        # Reinsert fixed probabilities verbatim after floating-point averaging.
        # If a hand never played, retain a legal current strategy.
        mass = total.sum(axis=1, keepdims=True)
        mean = np.divide(total, mass, out=current[path].copy(), where=mass > 0)
        c = constraints[path]
        average[path] = c.mix(mean) if isinstance(c, _Rows) else mean
    return average


def _unlocked(_path, values, _own):
    return _pure(np.argmax(values, axis=1), values.shape)


def _audit(tree, policy, constraints, ev):
    def restricted(path, values, _own):
        return constraints[path].best(values)

    choose = restricted if constraints is not None else _unlocked
    br = [tree.value(policy, s, choose) for s in (0, 1)]
    gain = [b - e for b, e in zip(br, ev)]
    half = sum(gain) / 2
    return dict(evBb=ev, brBb=br, gainBb=gain, halfNashConvBb=half,
                halfNashConvPctPot=100 * half / tree.game.pot)


def _targets(game, result, requests, selected):
    targets = {tuple(req["path"]): req for req in requests if "target" in req}
    if not targets:
        return []
    summaries = []
    for report in reports(game, result):
        path = tuple(report["path"])
        if path not in targets:
            continue
        req = targets[path]
        j = report["actions"].index(req["action"])
        actor = report["actor"]
        mass = np.array([row["jointMass"] for row in selected[path]["rows"][actor]])
        frequency = float(mass @ result[path][:, j] / mass.sum())
        if abs(frequency - req["target"]) > 1e-9:
            raise ValueError("frequency drift on reference weights")
        actual = report["frequencies"]
        summaries.append(dict(kind=req["kind"], path=list(path), action=req["action"],
                              reference=req["reference"], target=req["target"],
                              onReference=frequency, achieved=actual[j] if actual else None))
    return summaries


def solve(game, policy, requests, *, rounds, mode, cancel=None):
    """Re-solve or take a single exact best response against one fixed seat."""
    if mode not in ("equilibrium", "response") or type(rounds) is not int or rounds <= 0:
        raise ValueError("expected equilibrium or response and a positive integer round budget")
    if not np.isfinite(game.pot) or game.pot <= 0:
        raise ValueError("expected a positive root pot")
    try:
        if not isinstance(requests, (list, tuple)):
            raise ValueError("expected a list of lock requests")
        constraints, selected, frozen, responder = _compile(game, policy, requests, mode)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("invalid input or lock request") from exc
    tree = _Tree(game)
    if responder is None:
        result = _equilibrium(tree, policy, constraints, rounds, cancel)
        algorithm = "simultaneous CFR+ with uniform averaging"
        if any(isinstance(c, _Aggregate) for c in constraints.values()):
            algorithm += " and projected gradient at aggregate nodes"
    else:
        result = {path: c.mix(policy[path]) for path, c in constraints.items()}

        def respond(path, values, _own):
            result[path] = constraints[path].best(values)
            return result[path]

        tree.value(result, responder, respond)
        rounds = 1
        algorithm = "exact best response"
    ev = [tree.value(result, seat) for seat in (0, 1)]
    diagnostics = dict(
        mode=mode, rounds=rounds, algorithm=algorithm, responder=responder,
        frozenAncestors=[list(path) for path in sorted(frozen, key=str)],
        restricted=_audit(tree, result, constraints, ev), unlocked=_audit(tree, result, None, ev),
        targets=_targets(game, result, requests, selected),
    )
    if responder is not None:
        before = tree.value(policy, responder, _unlocked)
        after = diagnostics["unlocked"]["brBb"][responder]
        diagnostics["responseComparison"] = dict(
            seat=responder, beforeBb=before, afterBb=after, deltaBb=after - before,
        )
    return result, diagnostics
