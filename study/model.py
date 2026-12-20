"""Producer contract. Chip values here are in big blinds, actions in integer cbb.

The public tree is a bounded, explicit analysis window. A path is a tuple of
action indices or two-character deal strings, relative to its selected root.
Hands use the same order at every node. Board-blocked rows carry zero reach.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from typing import Any

PathKey = tuple[int | str, ...]
Policy = dict[PathKey, Any]  # numpy [actor hand, action]; float64, row stochastic


@dataclass
class Node:
    board: tuple[str, ...]
    paid: tuple[float, float]  # cumulative after window root, including unmatched bets
    actor: int | None = None
    actions: tuple[str, ...] = ()  # check, fold, call, bet-to:1500, raise-to:3000
    children: dict[int | str, Node] = field(default_factory=dict)
    payoff: Any = None  # terminal ndarray [hand0, hand1], root-centred seat 0 EV (bb)

    @property
    def kind(self):
        if self.actor is not None:
            return "decision"
        return "chance" if self.children else "terminal"


@dataclass
class Game:
    root: Node
    pot: float  # root matched pot, bb
    hands: tuple[tuple[str, ...], tuple[str, ...]]
    weights: tuple[Any, Any]  # two unnormalised numpy vectors, nonnegative
    source: dict = field(default_factory=dict)

    def identity(self):
        """Keep identical-looking decision rows pinned to their original game and line."""
        data = {"input": self.source.get("inputSha256"), "prefix": self.source.get("prefix", []),
                "root": self.root.board, "pot": self.pot, "paid": self.root.paid,
                "hands": self.hands, "weights": [list(map(float, side)) for side in self.weights]}
        return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode()).hexdigest()


def at(game: Game, path: PathKey) -> Node:
    node = game.root
    for step in path:
        if type(step) not in (str, int):
            raise ValueError("invalid step")
        node = node.children[step]
    return node
