"""Paired controls. Net EV in bb relative to equal division of the matched pot."""
from hashlib import sha256
from math import fsum
from time import perf_counter

import numpy as np

from cuda.worker.game import DECK
from study import policy_views
from .contract import digest, require
from .sequences import Training
from .window import Window


def policy_id(header, policy):
    key = [header[k] for k in ("version", "referenceStudyId", "referenceRoot", "gameId")]
    h = sha256(digest(key).encode())
    for side in policy:
        h.update(len(side).to_bytes(8, "little"))
        h.update(side.astype("<f8", copy=False).tobytes())
    return h.hexdigest()


def audit(game, policy, legal, frozen=None):
    reach = game.realize(policy)
    value = float(game.values(reach).sum())
    ev = [value, -value]
    br = [ev[s] if s == frozen else
          legal[s].best(game.gradient(s, reach[1-s]))[1] for s in (0, 1)]
    gain = [b - v for b, v in zip(br, ev)]
    require(min(gain) > -1e-9, "best response worse than feasible strategy")
    half = max(0., fsum(gain)/2)
    return dict(evBb=ev, brBb=br, gainBb=[max(0., g) for g in gain], nashConvBb=half*2,
                halfNashConvBb=half, halfNashConvPctPot=100*half/game.pot)


def train(game, legal, header, cancel):
    target, rounds = header["targetPctPot"], header["rounds"]
    training = [Training(c) for c in legal]
    checkpoints = []
    started = perf_counter()
    checks = 0.
    for t in range(1, rounds+1):
        policy_views._cancel(cancel)
        for s, player in enumerate(training):
            player.update(game.gradient(s, training[1-s].reach), t)
        if t not in (32, 128, 512, 2048, rounds):
            continue
        check = perf_counter()
        policy = [p.average() for p in training]
        metric = audit(game, policy, legal)
        checkpoints.append(dict(rounds=t, halfNashConvPctPot=metric["halfNashConvPctPot"]))
        checks += perf_counter() - check
        if metric["halfNashConvPctPot"] <= target:
            break
    met = metric["halfNashConvPctPot"] <= target
    elapsed = perf_counter() - started
    return policy, dict(rounds=t, restricted=metric, targetMet=met, checkpoints=checkpoints,
                        stop="target" if met else "round-limit",
                        trainingMs=1000*(elapsed-checks), convergenceMs=1000*checks)


def respond(game, policy, hero):
    start = perf_counter()
    other = 1-hero
    reach = game.seats[other].realize(policy[other])
    best, value = game.open[hero].best(game.gradient(hero, reach))
    result = policy.copy()
    result[hero] = best
    check = perf_counter()
    metric = audit(game, result, game.open, frozen=other)
    require(abs(metric["evBb"][hero] - value) <= 1e-9, "best response replay drift")
    return result, dict(rounds=1, restricted=metric, targetMet=None, stop="exact-response",
                        trainingMs=1000*(check-start), convergenceMs=1000*(perf_counter()-check))


def chance_menu(game, board, joint, mass):
    # Enumerate the intersection, so a fully blocked card has probability
    # exactly zero even for highly unequal prior weights.
    available = {}
    for card in DECK:
        if card in board:
            continue
        live = [[card not in (h[:2], h[2:]) for h in hands] for hands in game.hands]
        valid = float(joint[np.outer(*live)].sum())
        available[card] = valid / mass / (48-len(board)) if mass else None
    require(not mass or abs(fsum(available.values()) - 1.) < 1e-10, "invalid conditional chance mass")
    return available


def describe(game, policy, baseline=None):
    """Recompute own realization, compatible marginals and conditional values."""
    reach = game.realize(policy)
    payoffs = game.values(reach)
    gradients = [c.fold_values(game.gradient(s, reach[1-s]), policy[s]) for s, c in enumerate(game.open)]
    results = []
    for k, point in enumerate(game.nodes):
        actor = point.info["actor"]
        incoming = [reach[s][point.parents[s]] for s in (0, 1)]
        weights = [game.weights[s] * point.live[s] * incoming[s] for s in (0, 1)]
        joint = game.compatible * np.outer(*weights)
        mass = float(joint.sum())
        scale = game.mass * point.deals
        section = slice(point.start, point.end)
        value = float(payoffs[section].sum()) * scale / mass if mass else None
        rows = [[], []]
        frequencies = reference = None
        for s in (0, 1):
            totals = joint.sum(axis=1-s)
            per_hand = np.bincount(game.pairs[s][section], payoffs[section],
                                   minlength=len(game.hands[s])) * (scale if s == 0 else -scale)
            if s == actor:
                mix = policy[s][point.actions]
                if mass:
                    frequencies = (totals @ mix / mass).tolist()
                if baseline is not None:
                    prior = np.array([r["jointMass"] for r in baseline[k]["rows"][s]])
                    if prior.sum():
                        reference = (prior @ mix / prior.sum()).tolist()
            for j, hand in enumerate(game.hands[s]):
                live = bool(point.live[s][j])
                w = float(totals[j])
                actions = None
                if w and s == actor:
                    actions = (gradients[s][point.actions[j]] * (scale * incoming[s][j] / w)).tolist()
                status = ("board-blocked" if not live else "zero-reach" if not weights[s][j] else
                          "no-opponent" if not w else "live")
                rows[s].append(dict(combo=hand, blocked=not live, status=status,
                                    reach=float(weights[s][j]), jointMass=w,
                                    share=w/mass if mass else None, evBb=float(per_hand[j])/w if w else None,
                                    strategy=mix[j].tolist() if s == actor and live else None, actionEvBb=actions))
        menu = chance_menu(game, point.info["board"], joint, mass) if point.info["kind"] == "chance" else None
        results.append(dict(reach=mass/scale, deals=menu, frequencies=frequencies, onReference=reference,
                            evBb=[value, -value if value is not None else None], rows=rows))
    return results


def compare(db, selection, cancel):
    header, targets, locations, stamp = selection
    started = perf_counter()
    game = Window(db, header, targets, locations, cancel)
    hero = 1-header["actor"]
    reference = game.reference
    fixed = reference.copy()
    fixed[1-hero] = reference[1-hero].copy()
    # Exact untouched rows: never round them by normalizing a second time.
    for target in header["constraints"]:
        ids = game.points[tuple(target["path"])].actions
        for row in target["rows"]:
            hand = game.hands[1-hero].index(row["combo"])
            fixed[1-hero][ids[hand]] = row["fixed"]
    build_ms = 1000*(perf_counter()-started)
    source = audit(game, reference, game.open)
    fixed_ev = float(game.values(game.realize(fixed)).sum())
    fixed_summary = dict(evBb=[fixed_ev, -fixed_ev])
    response = header["mode"] == "response"
    policy_views._cancel(cancel)
    if response:
        control, baseline = respond(game, reference, hero)
        treatment, locked = respond(game, fixed, hero)
    else:
        control, baseline = train(game, game.open, header, cancel)
        treatment, locked = train(game, game.constrained, header, cancel)
    report_start = perf_counter()
    for profile, summary in ((control, baseline), (treatment, locked)):
        summary["evBb"] = summary["restricted"]["evBb"]
        summary["unlocked"] = audit(game, profile, game.open)
        summary["policySha256"] = policy_id(header, profile)
    source_reports = describe(game, reference)
    root_reach = db.policy_summary(header["referenceRoot"])["absoluteReach"]
    for point, row in zip(game.nodes, source_reports):
        expected = db.policy_summary(point.info["path"])
        require(abs(row["reach"] - expected["absoluteReach"]/root_reach) < 1e-10,
                "reference reach mismatch")
        if row["frequencies"] is not None:
            require(np.allclose(row["frequencies"], expected["frequencies"], rtol=0., atol=1e-10),
                    "reference frequency mismatch")
    views = {"source": source_reports, "fixed": describe(game, fixed, source_reports),
             "baseline": describe(game, control, source_reports),
             "locked": describe(game, treatment, source_reports)}
    nodes = [{**p.info, **{k: v[i] for k, v in views.items()}} for i, p in enumerate(game.nodes)]
    for node in nodes:
        key = tuple(node["path"])
        if key in targets:
            for row in node["locked"]["rows"][1-hero]:
                for name, p in targets[key]["rows"].get(row["combo"], {}).items():
                    require(row["strategy"][node["actions"].index(name)] == p, "constraint drift")
    policy_views._cancel(cancel)
    require(stamp == policy_views.archive_stamp(db), "source changed during solve")
    before, after = baseline["evBb"][hero], locked["evBb"][hero]
    result = dict(**header, responder=hero, source=source, fixed=fixed_summary,
                  baseline=baseline, locked=locked, deltaBb=after-before, nodes=nodes,
                  bothMet=None if response else baseline["targetMet"] and locked["targetMet"],
                  algorithm="exact-best-response/1" if response else "alternating-linear-cfr-plus/1",
                  units="centered-bb", buildMs=build_ms, reportMs=1000*(perf_counter()-report_start))
    if response:
        result["responseComparison"] = dict(seat=hero, beforeBb=before, afterBb=after,
                                            deltaBb=after-before,
                                            adaptationBb=after-fixed_summary["evBb"][hero])
    else:
        # Each game's value lies between minus the other seat's legal BR
        # and our legal BR. Do not substitute an unrestricted BR here.
        b, t = baseline["restricted"]["brBb"], locked["restricted"]["brBb"]
        result["deltaBoundsBb"] = [-t[1-hero]-b[hero], t[hero]+b[1-hero]]
    return result
