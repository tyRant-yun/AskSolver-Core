"""Postorder, fixed-policy evaluation on an explicit heads-up tree."""
from __future__ import annotations

import numpy as np

from .model import Game, Policy


def reports(game: Game, policy: Policy):
    """Yield both seats together. Only live joint mass defines a conditional EV.

    Return *pairwise* centred continuation payoffs up the recursion. They omit
    both players' past reach, so even a zero-probability action has a value at
    its parent. Apply the opponent's reach only when projecting to a hand.
    """
    cards = [[{h[:2], h[2:]} for h in side] for side in game.hands]
    compatible = np.array([[a.isdisjoint(b) for b in cards[1]] for a in cards[0]])
    initial_mass = None
    game_id = game.identity()

    def visit(node, path, weights, chance, fold=False):
        nonlocal initial_mass
        live = [np.array([h.isdisjoint(node.board) for h in side]) for side in cards]
        reach = [w * ok for w, ok in zip(weights, live)]
        legal = compatible & live[0][:, None] & live[1]
        opponents = [np.einsum("ij,j->i", legal, reach[1]),
                     np.einsum("ij,i->j", legal, reach[0])]
        joint = [w * o for w, o in zip(reach, opponents)]
        mass = float(joint[0].sum())
        if initial_mass is None:
            initial_mass = mass

        def project(matrix, seat):
            """Conditional mean for each hand before the current decision."""
            values = matrix if seat == 0 else matrix.T
            total = np.einsum("ij,j->i", values, reach[1-seat])
            denom = opponents[seat]
            return np.divide(total, denom, out=np.zeros_like(total), where=denom > 0)

        paid = (min(node.paid),) * 2 if fold else node.paid
        base = [game.pot / 2 + x for x in paid]

        def display(value, seat):
            return project((value if seat == 0 else -value) + base[seat] * legal, seat)

        actor = node.actor
        frequencies = action_ev = equity = None
        if node.kind == "terminal":
            value = np.where(legal, node.payoff, 0.)
            if not fold:
                # No rake, equal effective stacks. At showdown the centred
                # payoff sign alone distinguishes a win, a tie and a loss.
                equity = (np.sign(value) + legal) * .5
        elif node.kind == "chance":
            value = np.zeros(legal.shape)
            equity = np.zeros(legal.shape)
            count = 52 - len(node.board) - 4
            for card, child in node.children.items():
                v, q = yield from visit(child, path + (card,), reach, chance / count)
                value += v
                equity += q
            value /= count
            equity /= count
        else:
            mix = np.asarray(policy[path], dtype=float)
            if (mix.shape != (len(reach[actor]), len(node.actions))
                    or not np.isfinite(mix).all() or np.any(mix < 0)
                    or not np.allclose(mix.sum(axis=1), 1, rtol=0, atol=1e-10)):
                raise ValueError(f"invalid strategy at {path}")
            if mass:
                frequencies = (joint[actor] @ mix / mass).tolist()
            value = np.zeros(legal.shape)
            action_ev = np.empty_like(mix)
            for a, label in enumerate(node.actions):
                child_weights = reach.copy()
                p = mix[:, a]
                child_weights[actor] = reach[actor] * p
                v, q = yield from visit(node.children[a], path + (a,), child_weights,
                                        chance, label == "fold")
                action_ev[:, a] = display(v, actor)
                value += v * (p[:, None] if actor == 0 else p)
                # Checkdown ignores all future actions. Every non-fold branch
                # has exactly the same physical runouts and comparison.
                if q is not None:
                    equity = q

        report = dict(gameId=game_id, path=list(path), board=list(node.board), kind=node.kind,
                      actor=actor, actions=list(node.actions), potBb=sum(base),
                      absoluteReach=chance * mass / initial_mass if initial_mass else 0.,
                      frequencies=frequencies, ev=[], eq=[], rows=[])
        for s in (0, 1):
            ev = display(value, s)
            eq = None if equity is None else project(equity if s == 0 else legal - equity, s)
            for name, vec in (("ev", ev), ("eq", eq)):
                mean = float(joint[s] @ vec / mass) if mass and vec is not None else None
                report[name].append(mean)
            rows = []
            for i, combo in enumerate(game.hands[s]):
                active = joint[s][i] > 0
                rows.append(dict(
                    combo=combo, reach=float(reach[s][i]), opponentMass=float(opponents[s][i]),
                    jointMass=float(joint[s][i]), ev=float(ev[i]) if active else None,
                    eq=float(eq[i]) if active and eq is not None else None,
                    strategy=mix[i].tolist() if s == actor and live[s][i] else None,
                    actionEv=action_ev[i].tolist() if s == actor and active else None,
                ))
            report["rows"].append(rows)
        yield report
        return value, equity

    yield from visit(game.root, (), game.weights, 1., game.source.get("terminal") == "fold")
