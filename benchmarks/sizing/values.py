"""Deterministic zero-sum value brackets, always from the constrained player's side."""

from dataclasses import dataclass

from menus import check

# Numerical allowance per endpoint, not a floating-point proof.
EPS = 1e-7


@dataclass(frozen=True)
class Bounds:
    point: float
    low: float
    high: float

    def __post_init__(self):
        check(self.low <= self.high, "inverted game-value bracket")

    def __sub__(self, other):
        return Bounds(
            self.point - other.point, self.low - other.high, self.high - other.low
        )

    def __add__(self, other):
        return Bounds(
            self.point + other.point, self.low + other.low, self.high + other.high
        )

    def nonnegative(self):
        check(self.high >= -1e-7, "nested game contradiction")
        # An EV plug-in estimate may be negative even for nested games.
        return Bounds(self.point, max(0.0, self.low), max(0.0, self.high))

    def intersect(self, other):
        """Keep the observed EV proxy. Tighten only by another valid bound."""
        return Bounds(self.point, max(self.low, other.low), min(self.high, other.high))

    def data(self, prefix):
        return {
            prefix + "_bb": self.point,
            prefix + "_lo": self.low,
            prefix + "_hi": self.high,
        }


ZERO = Bounds(0.0, 0.0, 0.0)


def value(a, seat):
    """The two strategies secure [-BR_opponent, BR_actor] for the value."""
    br = a["bb_br"], a["sb_br"]
    ev = a["bb_ev"], a["sb_ev"]
    check(
        abs(sum(ev)) < EPS and min(br[i] - ev[i] for i in (0, 1)) >= -EPS,
        "payoff identity",
    )
    return Bounds(ev[seat], -br[1 - seat] - EPS, br[seat] + EPS)


def total_loss(pair):
    """Sum of both unilateral restrictions. Wide game's zero-sum value cancels."""
    return (ZERO - (value(pair[0], 0) + value(pair[1], 1))).nonnegative()


def advantage(new, old, common):
    """Common seats are exactly the same game. Do not spend their errors twice."""
    return tuple(
        ZERO if common[i] else value(new[i], i) - value(old[i], i) for i in range(2)
    )
