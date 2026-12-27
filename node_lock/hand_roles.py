"""Observable hand-role evidence for a specific physical action and public range.

The labels are hypotheses. Values and combination masses come from the fixed
source strategy. No actual private opponent hand or future deal is consulted.
"""
from collections import Counter, OrderedDict
from itertools import combinations
from math import comb

import numpy as np

from cuda.worker.game import DECK
from study import cards, policy_views
from .contract import require


def _draws(board, hand):
    """Visible four-flush or a four-rank straight window requiring an own card."""
    ranks = "23456789TJQKA"
    hole = (hand[:2], hand[2:])
    all_cards = (*board, *hole)
    made = cards._strength(all_cards)[0]
    suits = Counter(c[1] for c in all_cards)
    flush = nut = straight = False
    if made < 5:
        for suit, n in suits.items():
            own = [c for c in hole if c[1] == suit]
            if n == 4 and own:
                flush = True
                nut = next(r+suit for r in reversed(ranks) if r+suit not in board) in own
    if made < 4:
        sequence = "A"+ranks
        complete = set(c[0] for c in all_cards)
        shared = set(c[0] for c in board)
        for i in range(10):
            segment = set(sequence[i:i+5])
            if len(segment & complete) == 4 and len(segment & shared) < 4:
                straight = True
    return flush, straight, nut, made


def _potential(board, hand):
    flush, straight, nut, made = _draws(board, hand)
    if len(board) < 5:
        return (flush or straight, nut, False, False, made)
    previous = _draws(board[:4], hand)
    return False, False, previous[0] and made < 5, previous[1] and made < 4, made


def _conditional(matrix, weights):
    den = weights.sum(1)
    return np.divide((matrix*weights).sum(1), den, out=np.full(len(den), np.nan), where=den > 0)


class CardContext:
    """A bounded cache of exact conditional runout matrices, keyed by the visible board."""
    def __init__(self, game, seat, cancel):
        self.game, self.seat, self.cancel = game, seat, cancel
        self.cache = OrderedDict()
        self.holes = [[{h[:2], h[2:]} for h in side] for side in game.hands]

    def get(self, board):
        key = tuple(board)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        policy_views._cancel(self.cancel)
        game, seat = self.game, self.seat
        def orient(m):
            return -m.T if seat else m
        current = orient(cards.showdown(board, game.hands))
        checkdown = np.zeros(current.shape)
        # Each compatible pair removes four private cards. Count unordered
        # runouts only for checkdown; the betting tree still uses both orders.
        denom = comb(52-len(board)-4, 5-len(board))
        for k, runout in enumerate(combinations([c for c in DECK if c not in board], 5-len(board))):
            if k % 64 == 0:
                policy_views._cancel(self.cancel)
            score = game.ranks.get(frozenset((*board, *runout)))
            require(score is not None, "MODEL_RUNOUT")
            ok = [np.array([h.isdisjoint(runout) for h in side]) for side in self.holes]
            checkdown += (.5+.5*orient(score))*np.outer(ok[seat], ok[1-seat])
        checkdown /= denom
        drawings = [_potential(board, h) if holes.isdisjoint(board) else (False,)*4+(0,)
                    for h,holes in zip(game.hands[seat], self.holes[seat])]
        self.cache[key] = current, checkdown, drawings
        if len(self.cache) > 4:
            self.cache.popitem(last=False)
        return self.cache[key]


def _reachable_mass(game, point, seat, realization):
    raw = [game.weights[s]*point.live[s]*realization[s][point.parents[s]] for s in (0, 1)]
    opp = raw[1-seat]
    legal = game.compatible.T if seat else game.compatible
    joint = legal*np.outer(raw[seat], opp)
    masses = joint.sum(1)
    return opp,legal,joint,masses


def reached(game, point, seat, realization):
    return _reachable_mass(game,point,seat,realization)[-1]>0


def context(game, point, seat, realization, gradients, cards_at):
    """Resolve one information set, never average actor hands before card removal."""
    opp,legal,joint,masses = _reachable_mass(game,point,seat,realization)
    mass = float(masses.sum())
    if not mass:
        return None
    scale = game.mass*point.deals
    active = masses > 0
    incoming = realization[seat][point.parents[seat]]
    ratio = np.divide(scale*incoming, masses, out=np.zeros_like(masses), where=active)
    centred = gradients[point.actions]*ratio[:, None]
    mix = game.reference[seat][point.actions]
    actions = centred+point.info["baseBb"]
    current, equity, drawings = cards_at.get(point.info["board"])
    return dict(mass=mass, share=masses/mass, reach=mass/scale, before=mix, legal=legal, opp=opp,
                equity=_conditional(equity, joint), now=_conditional(.5+.5*current, joint),
                potential=_conditional(equity*(current < 0), joint),
                risk=_conditional((1.-equity)*(current > 0), joint),
                nuts=~np.any((current < 0) & (joint > 0), axis=1), drawings=drawings,
                actionEv=actions, ev=(actions*mix).sum(1), matrix=equity)


def _removed(legal, weights):
    total = float(weights.sum())
    if not total:
        return np.full(len(legal), np.nan)
    return np.maximum(0., 1.-(legal @ weights)/total)


def response_facts(game, key, index, ctx):
    """Track the specific price and the direct opponent response to that action."""
    seat = game.points[key].info["actor"]
    child = game.points.get(key+(index,))
    opp, legal, equity = ctx["opp"], ctx["legal"], ctx["matrix"]
    missing = np.full(len(legal), np.nan)
    if child is None or "fold" not in child.info["actions"]:
        return missing, missing, missing, missing
    labels = child.info["actions"]
    other = game.reference[1-seat][child.actions]
    fold = opp*other[:, labels.index("fold")]
    call = opp*other[:, labels.index("call")]
    cont = np.maximum(0., opp-fold)
    called = _conditional(equity, legal*call)
    continued = _conditional(equity, legal*cont)
    removed = _removed(legal, cont)-_removed(legal, fold)
    fold_chance = _conditional(np.broadcast_to(other[:, labels.index("fold")], legal.shape), legal*opp)
    return called, continued, removed, fold_chance


def hand_roles(ctx, info, action, facts, i):
    """Transparent overlapping tags, including uncertain counterfactual cases."""
    if not ctx["share"][i]:
        return ()
    called, continued, removed, folds = [x[i] for x in facts]
    equity, now = ctx["equity"][i], ctx["now"][i]
    drawing, nut_draw, missed_flush, missed_straight, made = ctx["drawings"][i]
    river = len(info["board"]) == 5
    threshold = info["callCbb"]/(info["potCbb"]+info["callCbb"])
    paid = called if np.isfinite(called) else continued
    value = paid if np.isfinite(paid) else equity
    passive = info["actions"].index("call") if "call" in info["actions"] else 0
    gap = ctx["actionEv"][i, action]-ctx["actionEv"][i, passive]
    aggressive = info["actions"][action].startswith(("bet-to:", "raise-to:"))
    tags = ["all"]
    if ctx["nuts"][i]:
        tags.append("nuts")
    if value >= .70:
        tags.append("strong-value")
    if .50 < value < .70 and aggressive:
        tags.append("thin-value")
    if now >= .35 and value < .70:
        tags.append("showdown-value")
    if info["callCbb"] and threshold*.65 <= equity <= .62:
        tags.append("bluff-catcher")
    if equity < max(.4, threshold):
        tags.append("weak")
        if not drawing and made <= 1:
            tags.append("unimproved")
    if drawing:
        tags.append("nut-draw" if nut_draw else "weak-draw")
    if missed_flush or missed_straight:
        tags.append("missed-draw")
        if missed_flush:
            tags.append("missed-flush")
        if missed_straight:
            tags.append("missed-straight")
    if value < .36 and now < .50 and aggressive:
        tags.append("bluff")
        semi = not river and (drawing or ctx["potential"][i] >= .11)
        tags.append("semi-bluff" if semi else "pure-bluff")
        if missed_flush or missed_straight:
            tags.append("missed-bluff")
            if missed_flush:
                tags.append("missed-flush-bluff")
            if missed_straight:
                tags.append("missed-straight-bluff")
        if removed > .01:
            tags.append("blocker-bluff")
        elif np.isfinite(removed):
            tags.append("no-key-blocker")
    if removed > .01:
        tags.append("unblocker")
    if not river and now >= .55 and ctx["risk"][i] >= .10 and (made >= 1 or now > .7):
        tags.append("protection")
    if aggressive and (not np.isfinite(called) or abs(value-.50) <= .05 or
                       abs(gap) <= .001 or (value > .5 and gap < 0)):
        tags.append("uncertain")
    return tuple(tags)
