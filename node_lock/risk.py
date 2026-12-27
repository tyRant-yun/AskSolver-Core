"""Exploitation and model error on a finite set of realized opponent strategies."""
from hashlib import sha256

import numpy as np

from study import policy_views
from .contract import require


def best_reply(game, hero, gradient):
    """Information-set BR. On exact ties preserve the source mix among maximizing actions."""
    legal = game.open[hero]
    scores = gradient.copy()
    policy, best = legal.best(scores)
    # Legal.best has folded all optimal descendants into each score. Ties
    # include zero-opponent-reach information sets. Their continuations can
    # matter against a different opponent, so avoid arbitrary first folds.
    src = game.reference[hero]
    for ids, starts, _ in legal.table.order:
        maxima = np.maximum.reduceat(scores[ids], starts)
        repeated = np.repeat(maxima,np.diff(np.r_[starts,len(ids)]))
        selected = src[ids]*(scores[ids] == repeated)
        mass = np.add.reduceat(selected,starts)
        divisor = np.repeat(mass, np.diff(np.r_[starts,len(ids)]))
        policy[ids] = np.divide(selected,divisor,out=policy[ids].copy(),where=divisor > 0)
    real = game.seats[hero].realize(policy)
    require(abs(float(real @ gradient)-best) <= 1e-9, "MODEL_AUDIT")
    return policy, best


def _behavior(game, hero, real):
    """Undo a mixture in realization space. Never average conditional rows."""
    table = game.seats[hero]
    policy = game.reference[hero].copy()
    denom = real[table.parent]
    np.divide(real,denom,out=policy,where=denom > 0)
    require(np.allclose(table.realize(policy),real,rtol=1e-11,atol=1e-12), "MODEL_REALIZATION")
    return policy


def _floor(game, hero, gradients, reference, mean, cancel, *, iterations=64):
    """Bound the maximin *increment* including the unchanged opponent.

    Each opponent mixture gives a true upper bound via a BR. Every feasible
    hero realization gives a lower bound. Fictitious play is only a proposal
    generator. Always report the remaining gap, even if the bound is loose.
    """
    table = game.seats[hero]
    base = gradients @ reference
    best, lower, upper = reference, 0., float("inf")
    counts = np.full(len(base),1./len(base))
    average = np.zeros_like(reference)
    for t in range(1, iterations+1):
        policy_views._cancel(cancel)
        q = counts/counts.sum()
        reply, v = game.open[hero].best(q @ gradients)
        upper = min(upper, v-float(q @ base))
        reach = table.realize(reply)
        average += (reach-average)/t
        for candidate in ((mean,reach,average) if t == 1 else (reach,average)):
            gains = gradients @ candidate-base
            current = float(gains.min())
            if current > lower:
                lower, best = current, candidate.copy()
        # The opponent chooses a worst case for the running player average.
        counts[int(np.argmin(gradients @ average-base))] += 1
        require(upper+1e-9 >= lower, "MODEL_AUDIT")
        if upper-lower <= 1e-6:
            break
    return best, dict(lowerBb=lower,upperBb=max(lower,upper),gapBb=max(0.,upper-lower),
                      iterations=t,protectedSource=True)


def analyze(game, hero, weights, gradients, replies, oracle, cancel):
    """Payoff table rows are hero plans. Columns hold opponent behavior fixed."""
    seat = game.seats[hero]
    prob = np.array(weights,dtype=float)
    prob /= prob.sum()
    g = np.asarray(gradients)
    src = game.reference[hero]
    ref = seat.realize(src)
    original = game.gradient(hero,game.seats[1-hero].realize(game.reference[1-hero]))
    common = float(ref @ original)
    fixed = g @ ref
    mean, weighted_best = best_reply(game, hero, prob @ g)
    average = seat.realize(mean)
    light = _behavior(game,hero,.75*ref+.25*average)
    worst, certificate = _floor(game,hero,np.vstack((g,original)),ref,average,cancel)
    policies = dict(source=src,light=light,mean=mean,robust=_behavior(game,hero,worst))
    rows = np.array([seat.realize(p) for p in replies])
    values = rows @ g.T
    report = dict(basis="realized-opponent-policies",lightShare=.25,weights=prob.tolist(),
                  payoffsBb=values.tolist(),certificate=certificate,
                  worstMistakeBb=float(np.max(np.asarray(oracle)-values)))
    for name, policy in policies.items():
        real = seat.realize(policy)
        returns = g @ real
        anchor = float(original @ real)
        require(np.all(returns <= np.asarray(oracle)+1e-9),"MODEL_AUDIT")
        report[name] = dict(returnsBb=returns.tolist(),meanBb=float(prob @ returns),
                            worstBb=float(returns.min()),anchorBb=anchor,
                            worstGainBb=min(anchor-common,float((returns-fixed).min())),
                            maxRegretBb=max(0.,float((np.asarray(oracle)-returns).max())),
                            strategySha256=sha256(policy.astype("<f8",copy=False).tobytes()).hexdigest())
    require(abs(report["mean"]["meanBb"]-weighted_best)<=1e-9 and
            abs(report["robust"]["worstGainBb"]-certificate["lowerBb"])<=1e-9,"MODEL_AUDIT")
    return report, policies
