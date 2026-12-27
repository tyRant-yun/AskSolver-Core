"""One shared physical window, many counterfactual strategies, no source writes."""
from copy import copy
from time import perf_counter

import numpy as np

from study import policy_views
from .contract import require
from .experiment import audit, policy_id, train
from .opponent import compile_experiment, fits, PAGE
from . import risk


def _at(game, point, profile, reach):
    incoming = [reach[s][point.parents[s]]*point.live[s] for s in (0,1)]
    joint = game.base*np.outer(*incoming)
    actor = point.info["actor"]
    mass = joint.sum(axis=1-actor)
    total = float(mass.sum())
    mix = profile[actor][point.actions]
    summary = dict(reach=total/point.deals,frequencies=(mass @ mix/total).tolist() if total else None)
    return summary, mass, mix


def _reply(game, actor, profile):
    hero = 1-actor
    gradient = game.gradient(hero,game.seats[actor].realize(profile[actor]))
    reply, v = risk.best_reply(game,hero,gradient)
    result = profile.copy()
    result[hero] = reply
    restricted = audit(game,result,game.open,frozen=actor)
    require(abs(restricted["evBb"][hero]-v)<1e-9,"MODEL_AUDIT")
    return result,dict(rounds=1,targetMet=None,restricted=restricted)


def _treatment(c, fixed, index, baseline, cancel):
    game, header = c.game, c.header
    seat = header["actor"]
    if not c.masks[index].any():
        return baseline
    if header["mode"]=="response":
        return _reply(game,seat,fixed)
    # Share immutable sequence indices. This scenario only owns a fixed-value
    # vector and a free mask. Re-solving never mutates another treatment.
    constrained = copy(game.seats[seat])
    constrained.fixed = np.where(c.masks[index],fixed[seat],0.)
    constrained.free = ~c.masks[index]
    legal = game.open.copy()
    legal[seat] = constrained.legal(True)
    return train(game,legal,header,cancel)


def _hero_page(game, obs, inspect, policies, variants, actor, mixes, masses, action_evs):
    if obs is None:
        return None
    offset = inspect.get("heroOffset",0)
    start = inspect.get("switchOffset",0)
    point = game.points[tuple(obs)]
    hands = game.hands[actor]
    switches, rows, counts = [], [], []
    count = used = 0
    order = sorted(range(len(hands)),key=hands.__getitem__)
    choices = [m.argmax(axis=1) for m in mixes]
    for j in range(1,len(variants)):
        change = (choices[j-1]!=choices[j]) & (masses[j-1]>0) & (masses[j]>0)
        counts.append(int(change.sum()))
        for i in order:
            if change[i]:
                if start <= count < start+PAGE:
                    switches.append(dict(combo=hands[i],low=variants[j-1]["scale"],high=variants[j]["scale"],
                                         before=int(choices[j-1][i]),after=int(choices[j][i])))
                count += 1
    require(start==0 or start<count,"MODEL_PAGE")
    for i in range(offset,min(offset+PAGE,len(hands))):
        data = {name:policy[point.actions[i]].tolist() for name,policy in policies.items()}
        row = dict(combo=hands[i],blocked=not bool(point.live[actor][i]),
                   scenarios=[m[i].tolist() for m in mixes],
                   reach=[float(x[i])/point.deals for x in masses],
                   actionEvBb=[v[i].tolist() if x[i]>0 else None for v,x in zip(action_evs,masses)],
                   **data)
        ok,used = fits(rows,row,used,170)
        if not ok:
            break
    return dict(**point.info,offset=offset,total=len(hands),rows=rows,
                intervalChanges=counts,switchOffset=start,switchCount=count,switches=switches)


def _one(c, index, item, baseline, cancel):
    game, header = c.game, c.header
    actor = header["actor"]
    hero = 1-actor
    fixed = game.reference.copy()
    fixed[actor] = c.opponents[index]
    fixed_ev = float(game.values(game.realize(fixed)).sum())*(1-2*hero)
    profile, solution = _treatment(c,fixed,index,baseline,cancel)
    locked = c.masks[index]
    require(np.array_equal(profile[actor][locked], fixed[actor][locked]),"MODEL_LOCK_CHANGED")
    reach = game.realize(profile)
    gradient = game.gradient(hero,reach[actor])
    ref = game.seats[hero].realize(game.reference[hero])
    frozen_hero = float(gradient @ ref)
    best_value = game.open[hero].best(gradient.copy())[1]
    ev = float(gradient @ reach[hero])
    baseline_ev = baseline[1]["restricted"]["evBb"][hero]
    require(abs(solution["restricted"]["evBb"][hero]-ev)<=1e-9 and best_value>=ev-1e-9, "MODEL_AUDIT")
    focus = game.points[tuple(header["referencePath"])]
    lock, _, _ = _at(game,focus,profile,reach)
    decision = None
    observe = None
    if header["observe"] is not None:
        point = game.points[tuple(header["observe"])]
        observe, mass, mix = _at(game,point,profile,reach)
        incoming = reach[hero][point.parents[hero]]
        ratio = np.divide(incoming,mass,out=np.zeros_like(mass),where=mass > 0)
        values = game.open[hero].fold_values(gradient.copy(),profile[hero])
        actions = values[point.actions]*(point.deals*ratio[:,None])+point.info["baseBb"]
        decision = (mix, mass, actions)
    unrestricted = audit(game,profile,game.open)
    row = dict(**item, heroEvBb=ev, fixedEvBb=fixed_ev, frozenHeroEvBb=frozen_hero, brValueBb=best_value,
               deltaBb=ev-baseline_ev, exploitBb=ev-frozen_hero, lock=lock, observe=observe,
               policySha256=policy_id(header,profile), restricted=solution["restricted"],
               unrestricted=unrestricted, rounds=solution["rounds"], targetMet=solution["targetMet"])
    return row,gradient,profile[hero],decision


def run(db,q,*,memory_bytes,cancel=None):
    c = compile_experiment(db,q,memory_bytes=memory_bytes,cancel=cancel)
    game, header = c.game, c.header
    opp = header["actor"]
    hero = 1-opp
    start = perf_counter()
    source = audit(game,game.reference,game.open)
    control = (_reply(game,opp,game.reference) if header["mode"]=="response"
               else train(game,game.open,header,cancel))
    control_policy, info = control
    baseline = dict(**info["restricted"],policySha256=policy_id(header,control_policy),
                    unrestricted=audit(game,control_policy,game.open),
                    rounds=info["rounds"],targetMet=info["targetMet"])
    ready = perf_counter()
    variants, gradients, replies, observations = [], [], [], []
    for i,item in enumerate(q["rule"]["scenarios"]):
        policy_views._cancel(cancel)
        before = perf_counter()
        row, grad, policy, decision = _one(c,i,item,control,cancel)
        variants.append(dict(**row,elapsedMs=1000*(perf_counter()-before)))
        gradients.append(grad)
        replies.append(policy)
        if decision is not None:
            observations.append(decision)
    end = perf_counter()
    report, policies = risk.analyze(game,hero,[v["weight"] for v in variants],gradients,
                                    replies,[v["brValueBb"] for v in variants],cancel)
    mixes, masses, action_evs = zip(*observations) if observations else ([],[],[])
    page = _hero_page(game,header["observe"],q["rule"]["inspect"],
                      policies,variants,hero,mixes,masses,action_evs)
    policy_views._cancel(cancel)
    require(policy_views.archive_stamp(db)==c.stamp,"MODEL_SOURCE")
    return dict(**header,source=source,baseline=baseline,variants=variants,risk=report,hero=page,
                baselineMs=1000*(ready-start),scenariosMs=1000*(end-ready),
                comparisonMs=1000*(perf_counter()-end),windowBuilds=1)
