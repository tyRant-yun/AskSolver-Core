"""FP64 sequence-form realization, linear-response audit and alternating CFR+.

The sparse traversal follows the paired turn research (ea06a81). There is
one action sequence per public history and own hand. The opponent has
already been summed out before we optimize a row, including in the audit.
"""
import numpy as np


class Seat:
    def __init__(self, actions):
        self.size = actions + 1
        # Sentinel 0 is the empty sequence with realization one.
        self.reference = np.ones(self.size)
        self.parent = np.zeros(self.size, dtype=np.intp)
        self.row = np.zeros(self.size, dtype=np.intp)
        self.fixed = np.zeros(self.size)
        self.free = np.ones(self.size, dtype=bool)
        self.layers = []
        self.next_id = self.next_row = 1

    def add(self, parent, depth, mix, width, locks):
        after = self.next_id + parent.size * width
        ids = np.arange(self.next_id, after).reshape(parent.size, width)
        self.next_id = after
        self.parent[ids] = parent[:, None]
        self.row[ids] = np.arange(self.next_row, self.next_row + parent.size)[:, None]
        self.next_row += parent.size
        # Masked hands are never terminals. Store no synthetic probabilities.
        self.reference[ids] = [r if r is not None else [0.] * width for r in mix]
        for i, j, value in locks:
            self.fixed[ids[i, j]] = value
            self.free[ids[i, j]] = False
        if depth == len(self.layers):
            self.layers.append([])
        self.layers[depth].append(ids.ravel())
        return ids

    def seal(self):
        if self.next_id != self.size:
            raise ValueError("wrong action count")
        self.active = np.bincount(self.row, self.reference)[self.row] > 0.
        self.order = []
        for layer in self.layers:
            ids = np.concatenate(layer)
            starts = np.r_[0, np.flatnonzero(np.diff(self.row[ids])) + 1]
            self.order.append((ids, starts, self.parent[ids[starts]]))
        del self.layers

    def realize(self, policy):
        reach = policy.copy()
        for ids, _, _ in self.order:
            reach[ids] *= reach[self.parent[ids]]
        return reach

    def legal(self, constrained):
        return Legal(self, constrained)


class Legal:
    """Hard equalities plus a simplex of free residual probabilities for each hand."""
    def __init__(self, table, constrained):
        self.table = table
        self.fixed = table.fixed.copy() if constrained else np.zeros(table.size)
        self.free = table.free.copy() if constrained else np.ones(table.size, dtype=bool)
        self.free &= table.active
        self.free[0], self.fixed[0] = False, 1.
        self.row = table.row
        self.mass = np.maximum(0., 1. - np.bincount(self.row, self.fixed))
        self.uniform = self.free / np.maximum(1., np.bincount(self.row, self.free)[self.row])

    def mix(self, weights):
        free = weights * self.free
        total = np.bincount(self.row, free)[self.row]
        share = np.divide(free, total, out=self.uniform.copy(), where=total > 0.)
        return self.fixed + self.mass[self.row] * share

    def best(self, gradient):
        # Ties use the first legal action, including in unreachable subtrees.
        policy = self.fixed.copy()
        for ids, starts, parents in reversed(self.table.order):
            scores = np.where(self.free[ids], gradient[ids], -np.inf)
            top = np.maximum.reduceat(scores, starts)
            valid = np.isfinite(top)
            rows = self.row[ids[starts]]
            # All actions of one row are consecutive, within one layer.
            active = np.zeros(self.table.next_row)
            active[rows] = top
            first = np.minimum.reduceat(np.where(scores == active[self.row[ids]], ids, self.table.size), starts)
            policy[first[valid]] = self.mass[rows[valid]]
            np.add.at(gradient, parents, np.add.reduceat(gradient[ids]*policy[ids], starts))
        return policy, float(gradient[0])

    def fold_values(self, gradient, policy):
        for ids, starts, parents in reversed(self.table.order):
            np.add.at(gradient, parents, np.add.reduceat(gradient[ids]*policy[ids], starts))
        return gradient


class Training:
    def __init__(self, legal):
        self.legal = legal
        self.regrets = np.zeros(legal.table.size)
        self.total = np.zeros(legal.table.size)
        self.policy = legal.mix(self.regrets)
        self.reach = legal.table.realize(self.policy)

    def update(self, gradient, iteration):
        legal = self.legal
        self.total += iteration * self.reach
        legal.fold_values(gradient, self.policy)
        free = self.policy * legal.free
        mass = np.bincount(legal.row, free)
        values = np.bincount(legal.row, free * gradient)
        mean = np.divide(values, mass, out=np.zeros_like(values), where=mass > 0)
        # Divide away a hand's constant residual. Hard rows never change.
        self.regrets = np.maximum(0., self.regrets + gradient - mean[legal.row]) * legal.free
        self.policy = legal.mix(self.regrets)
        self.reach = legal.table.realize(self.policy)

    def average(self):
        # Reinsert fixed entries verbatim, even if own realization vanished.
        return self.legal.mix(self.total)
