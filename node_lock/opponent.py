"""Compile inspectable, versioned opponent hypotheses on an immutable physical window."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
import json
from time import perf_counter

import numpy as np

from study import policy_views
from study.policy_lock import check_budget
from study.stream_reader import _actions
from . import hand_roles, model_rules, window_budget
from .contract import count, digest, MIB, path_key, require
from .window import Window


# Same checked work and transport envelopes as the paired engine. This path
# shares the full action graph across the sweep and pages its explanations.
PAGE = 24


def fits(page, item, used, kib):
    """A wide menu may fill a wire page before its row limit. Never cut a row."""
    encoded = len(json.dumps(item, ensure_ascii=True, separators=(",", ":"), allow_nan=False))+1
    if page and (len(page) == PAGE or used+encoded > kib*1024):
        return False, used
    page.append(item)
    return True, used+encoded


def _cost(db, pos, q, available):
    a, b = db._game.widths
    opt = q["rule"]
    samples = len(opt["scenarios"])
    # Bounded public traversal, even on very sparse private ranges.
    size = count(db, pos.index, len(pos.board))
    pairs = size.nodes*a*b
    ends = size.terminals*a*b
    actions = size.first+size.second
    depth = size.depth
    training = 2*q["rounds"]*(samples+1) if q["mode"] == "equilibrium" else 0
    # Physical classification, source audits, response vectors and comparison.
    # Robust comparisons use cached linear gradients and no repeated terminal tables.
    hero = size.second if opt["model"]["seat"] == 0 else size.first
    # BR to a mixture, two feasible proposals and adversarial evaluation.
    comparisons = hero*(64*(4+4*(samples+1)) + samples*(samples+4))
    work = ((ends+actions)*(training+10+5*samples) + size.nodes*window_budget.per_node((a, b))
            + actions*len(opt["model"]["rules"])*(1+samples) + 2*pairs + comparisons)
    ram = (20*MIB + 80*ends + (416+48*samples)*actions + 4096*size.nodes +
           256*a*b*(depth+1) + (a+b)*4096 + 1024*len(opt["model"]["rules"]))
    check_budget("window-pairs","pairs",pairs,window_budget.MAX_PAIRS)
    check_budget("window","bytes",ram,min(available,policy_views._host_room()))
    check_budget("paired-work","work",work,window_budget.MAX_WORK)
    return dict(nodes=size.nodes, pairCells=pairs, terminalCells=ends,
                actionCells=[size.first,size.second], maxDepth=depth, work=work,
                estimatedBytes=ram, estimatedArchiveBytes=960*1024, backend="cpu-fp64",
                rounds=q["rounds"], vramBytes=0)


def _locations(raw):
    def capture(key, n, board, paid):
        actor = n.seat
        price = max(paid)-paid[actor]
        pot = raw.pot+sum(paid)
        start = (n.amount-raw.pot)//2
        # For a raise this is the *additional* amount divided by the matched
        # pot after calling. For fold/call use the wager over the pre-bet pot.
        sizes = [(start+move-max(paid))/(pot+price) if move > 0 else price/(pot-price)
                 for move,_ in n.edges]
        last = max((i for i,x in enumerate(key) if type(x) is str), default=-1)
        street = key[last+1:]
        lines = []
        if not price and street == (0,):
            lines.append("checked-to")
        if price and actor == 0 and street[:1] == (0,):
            lines.append("check-raise")
        if not price and last >= 2 and key[last-2:last] == (0,0):
            lines.append("delayed")
        return dict(path=list(key), board=list(board), actor=actor, actions=_actions(n),
                    paidCbb=list(paid), callCbb=price, potCbb=pot, baseBb=(raw.pot/2+paid[actor])/100,
                    street=("flop","turn","river")[len(board)-3], lines=lines, sizes=sizes)
    return capture


@dataclass
class Compiled:
    header: dict
    game: Window
    opponents: np.ndarray
    masks: np.ndarray
    locations: list
    stamp: tuple


def _physical(x):
    return float(x) if isfinite(x) else None


def _row(hand, i, info, ctx, facts, roles, after, hits):
    active = ctx["share"][i] > 0
    return dict(combo=hand, share=float(ctx["share"][i]), roles=list(roles), rules=hits,
                before=ctx["before"][i].tolist(), after=after[i].tolist(),
                equity=_physical(ctx["equity"][i]), currentEquity=_physical(ctx["now"][i]),
                improvement=_physical(ctx["potential"][i]), vulnerability=_physical(ctx["risk"][i]),
                calledEquity=_physical(facts[0][i]) if active else None,
                continueEquity=_physical(facts[1][i]) if active else None,
                blockerEdge=_physical(facts[2][i]) if active else None,
                foldChance=_physical(facts[3][i]) if active else None,
                evBb=float(ctx["ev"][i]) if active else None,
                actionEvBb=ctx["actionEv"][i].tolist() if active else None)


def _manual(game, key, override, rows, share, seat):
    require(override["actions"] == game.points[key].info["actions"], "MODEL_ACTION")
    changed = np.zeros(len(rows), dtype=bool)
    for combo, mix in override["rows"].items():
        require(combo in game.hands[seat] and type(mix) is list and len(mix) == rows.shape[1] and
                all(model_rules.number(x,0,1) for x in mix) and abs(sum(mix)-1.) < 1e-10, "MODEL_OVERRIDE")
        i = game.hands[seat].index(combo)
        require(share[i] > 0, "MODEL_UNREACHABLE")
        rows[i] = mix
        changed[i] = True
    return changed


def _other(labels, indices, kind):
    chosen = set(model_rules.select(labels,kind))
    rest = [j for j,label in enumerate(labels) if j not in indices and
            (kind=="proportional" or kind=="passive" and label in ("call","check") or j in chosen)]
    require(rest, "MODEL_REDISTRIBUTE")
    return rest


def _direct(rules):
    """Independent per-hand rules need only the positive-reach mask.

    Never pool for mass, share, value compensation or hand roles. All of
    those depend on a particular node's public and private distributions.
    """
    if len(rules) != 1:
        return False
    r, _ = rules[0]
    return (r["method"] in ("frequency","points") and r["filter"]=="all"
            and "hands" not in r and "path" not in r)


class _DirectBatch:
    """Bounded tiles use the same FP64 adjust() as fully explained rows."""
    def __init__(self, seat, game, scenarios, opponents, masks, totals, cancel):
        self.seat, self.game, self.scenarios = seat, game, scenarios
        self.opponents, self.masks, self.totals = opponents, masks, totals
        self.cancel = cancel
        self.groups = {}
        self.cells = 0

    def add(self, point, rule, indices, chosen):
        group = (rule["id"], tuple(point.info["actions"]), tuple(indices))
        if group not in self.groups:
            other = _other(point.info["actions"],indices,rule["redistribute"])
            self.groups[group] = (rule,indices,other,[],[])
        _,_,_,rows,positive = self.groups[group]
        rows.append(point.actions)
        positive.append(chosen)
        self.cells += point.actions.size
        if self.cells >= 32768:
            self.flush()

    def flush(self):
        for r, indices, other, rows, positive in self.groups.values():
            ids, active = np.vstack(rows), np.concatenate(positive)
            original = self.game.reference[self.seat][ids]
            for i,scenario in enumerate(self.scenarios):
                policy_views._cancel(self.cancel)
                if scenario["scale"] == 0:
                    continue
                after = original.copy()
                clipped,_ = model_rules.adjust(after,active,None,r,active,indices,other,scenario["scale"],None)
                self.opponents[i,ids] = after
                self.masks[i,ids] = active[:,None]
                self.totals[i]["affected"] += int(np.count_nonzero(np.any(after!=original,axis=1)))
                self.totals[i]["clipped"] += clipped
        self.groups.clear()
        self.cells = 0


def _site(game, key, ctx, rules, override, opt, opponents, masks, coverage):
    model, page = opt["model"], opt["inspect"]
    seat = model["seat"]
    point = game.points[key]
    info, labels = point.info, point.info["actions"]
    combos = game.hands[seat]
    share = ctx["share"]
    cache = {}
    def describe(j):
        if j not in cache:
            facts = hand_roles.response_facts(game,key,j,ctx)
            roles = [hand_roles.hand_roles(ctx,info,j,facts,i) for i in range(len(combos))]
            cache[j] = facts, roles
        return cache[j]

    compiled = []
    for r, indices in rules:
        tags = [describe(j)[1] for j in indices]
        hands = set(r["hands"]) if "hands" in r else None
        if hands is not None:
            require(hands.issubset(combos), "MODEL_HAND")
        # A grouped action may only use a role common to every selected size.
        # Select a concrete amount for hands whose role depends on the price.
        chosen = np.array([(not hands or hand in hands) and all(r["filter"] in rows[i] for rows in tags)
                           for i,hand in enumerate(combos)])
        if not chosen.any():
            continue
        other = _other(labels,indices,r["redistribute"])
        donors = np.array([all("strong-value" in rows[i] or "thin-value" in rows[i] for rows in tags)
                           for i in range(len(combos))])
        coverage[r["id"]] += int(np.count_nonzero(chosen))
        compiled.append((r, indices, other, chosen, donors))

    if not compiled and not override:
        return None
    info_summary = dict(path=list(key), actions=labels, board=info["board"], sizes=info["sizes"],
                        potCbb=info["potCbb"],callCbb=info["callCbb"],referenceReach=ctx["reach"])
    sample = None
    changes = []
    for index, scenario in enumerate(opt["scenarios"]):
        after = ctx["before"].copy()
        fixed = np.zeros(len(combos), dtype=bool)
        conflicts = np.zeros(len(combos), dtype=bool)
        hit = []
        clipped = 0
        for r, indices, other, chosen, donors in compiled:
            saturation, moved = model_rules.adjust(after,share,ctx["equity"],r,chosen,indices,other,
                                                    scenario["scale"],donors)
            clipped += saturation
            touched = chosen | moved
            conflicts |= fixed & touched
            require(model["conflict"]=="compose" or not conflicts.any(), "MODEL_CONFLICT")
            fixed |= touched
            hit.append((r["id"],touched))
        # Scale zero is the unmodified control unless an explicit complete
        # manual override is present. Never constrain unrelated rows to source.
        if scenario["scale"] == 0:
            fixed.fill(False)
        if override:
            manual = _manual(game,key,override,after,share,seat)
            hit.append(("manual",manual))
            fixed |= manual
        require(np.isfinite(after).all() and np.min(after) >= 0., "MODEL_CAPACITY")
        opponents[index,point.actions] = after
        masks[index,point.actions] = fixed[:,None]
        changed = np.any(after != ctx["before"], axis=1)
        changes.append(dict(affected=int(np.count_nonzero(changed)), mass=float(share[changed].sum()),
                            clipped=clipped, composed=int(np.count_nonzero(conflicts))))
        if index == page["index"]:
            sample = (after, hit, fixed)
    return info_summary, changes, sample, describe, compiled


def _after_ancestors(game, real, opponents, masks, seat, matches, strict, totals, sites, index, cancel):
    # A zero at an already fixed ancestor cannot be repaired by a later
    # decision. Other branches remain available to a recomputed hero.
    for sample, policy in enumerate(opponents):
        policy_views._cancel(cancel)
        weights = game.seats[seat].realize(policy)
        dropped = 0
        for k,key in enumerate(matches):
            if k % 512 == 0:
                policy_views._cancel(cancel)
            p = game.points[key]
            absent = (weights[p.parents[seat]] == 0.) & masks[sample, p.actions[:,0]]
            if absent.any():
                require(key not in strict, "MODEL_ANCESTOR")
                dropped += int(absent.sum())
                masks[sample,p.actions[absent]] = False
        totals[sample]["unreachableRows"] = dropped
        if sample == index:
            for site in sites:
                p = game.points[tuple(site["path"])]
                w = [game.weights[s]*p.live[s]*(weights if s==seat else real[s])[p.parents[s]]
                     for s in (0,1)]
                site["modelReach"] = float(w[0] @ game.compatible @ w[1])/(game.mass*p.deals)


class _Pages:
    """Bound extra work to at most one more request-sized page per dimension."""
    def __init__(self, kib, adjacent):
        self.rows, self.extra = [], []
        self.part = self.rows
        self.kib, self.adjacent, self.used = kib, adjacent, 0
        self.full = False

    def add(self, row):
        fit, self.used = fits(self.part, row, self.used, self.kib)
        if not fit or len(self.part) == PAGE:
            if self.adjacent and self.part is self.rows:
                self.part = self.extra
                self.used = 0
                if not fit:
                    self.add(row)
            else:
                self.full = True


def _neighbour(pages, header, plan, axis, start, section, updated):
    # Compute the very same signature as a separate request. Never transfer
    # authorization, elapsed time or a mutable game between requests.
    rule = plan["rule"]
    inspect = {**rule["inspect"], axis: start}
    target = {**plan, "rule": dict(rule, inspect=inspect)}
    adjacent = {**header, "planSha256": digest(target), section: updated}
    adjacent["reportSha256"] = digest(adjacent)
    pages.append(dict(axis=axis, start=start, result=adjacent))


def compile_experiment(db, q, *, memory_bytes, cancel=None, pages=None):
    started = perf_counter()
    policy_views._cancel(cancel)
    model_rules.validate(q)
    stamp = policy_views.archive_stamp(db)
    meta = db.meta
    opt, src = q["rule"], meta["provenance"]
    model, page = opt["model"], opt["inspect"]
    seat = model["seat"]
    require(q["studyId"] == db._blocks.digest and opt["policySha256"] == src["policySha256"] and
            meta["sourceKind"] in ("cpu-physical-average/2","resident-policy/1") and
            meta["strategyEncoding"]=="raw-average-fp32" and meta["scope"]=="complete-tree" and
            meta["analysisProfile"]=="fixed-policy-lazy/1", "MODEL_SOURCE")
    root, focus = path_key(q["root"]), path_key(q["path"])
    pos = db._position(root)
    initial = db.policy_summary(root)
    require(initial["kind"]=="decision" and initial["absoluteReach"]>0, "MODEL_UNREACHABLE")
    cost = _cost(db,pos,q,memory_bytes)
    header = dict(version=model_rules.VERSION, referenceStudyId=q["studyId"], referencePolicySha256=opt["policySha256"],
                  referenceRoot=q["root"], referencePath=q["path"], observe=opt["observe"],
                  gameId=meta["gameId"], contextId=meta["contextId"], sourceKind=meta["sourceKind"],
                  inputSha256=src.get("inputSha256"), topologySha256=src.get("topologySha256"),
                  sourceRounds=src.get("rounds"), effectiveStackCbb=db._game.stack,
                  units="centered-bb", algorithm=("exact-best-response/1" if q["mode"]=="response" else
                                                  "alternating-linear-cfr-plus/1"),
                  actor=seat, rootBoard=list(pos.board), rootPotCbb=db._game.pot+2*min(pos.paid),
                  referenceReach=initial["absoluteReach"], qualityBasis=meta["qualityBasis"],
                  mode=q["mode"], rounds=q["rounds"], targetPctPot=opt["targetPctPot"], cost=cost,
                  modelSha256=digest(model), planSha256=digest(q))
    game = Window(db,header,{}, {},cancel,discover=_locations(db._game))
    check_budget("window","bytes",cost["estimatedBytes"],memory_bytes)
    compiled_at = perf_counter()
    require(focus in game.points and game.points[focus].info["actor"]==seat, "MODEL_PATH")
    if opt["observe"] is not None:
        obs = game.points.get(tuple(opt["observe"]))
        require(obs is not None and obs.info["actor"]==1-seat and
                page.get("heroOffset",0)<len(game.hands[1-seat]), "MODEL_OBSERVE")
    overrides = {tuple(r["path"]):r for r in model["overrides"]}
    require(all(k in game.points and game.points[k].info["actor"]==seat for k in overrides), "MODEL_PATH")
    exact = {tuple(r["path"]) for r in model["rules"] if "path" in r}
    require(all(k in game.points and game.points[k].info["actor"]==seat for k in exact), "MODEL_PATH")
    real = game.realize(game.reference)
    gradients = game.open[seat].fold_values(game.gradient(seat,real[1-seat]),game.reference[seat])
    cards_at = hand_roles.CardContext(game,seat,cancel)
    scenarios = opt["scenarios"]
    opponents = np.tile(game.reference[seat], (len(scenarios),1))
    masks = np.zeros(opponents.shape,dtype=bool)
    coverage = dict.fromkeys((r["id"] for r in model["rules"]),0)
    matches, inaccessible = [], 0
    sites, hands = _Pages(110, pages is not None), _Pages(150, pages is not None)
    page_at = page.get("siteOffset",0)
    details = None
    totals = [dict(affected=0, clipped=0, composed=0) for _ in scenarios]
    direct = _DirectBatch(seat,game,scenarios,opponents,masks,totals,cancel)
    for n,(key,point) in enumerate(game.points.items()):
        if n % 128 == 0:
            policy_views._cancel(cancel)
        info = point.info
        if info["actor"] != seat or len(info["actions"]) < 2:
            continue
        rules = [(r,indices) for r in model["rules"] if (indices := model_rules.select_rule(key,info,r))]
        if not rules and key not in overrides:
            continue
        # Render the requested page and focus in full. Other independent
        # per-hand actions can be pooled without scoring every possible draw.
        if key!=focus and key not in overrides and (len(matches)<page_at or sites.full) and _direct(rules):
            r,indices = rules[0]
            active = hand_roles.reached(game,point,seat,real)
            if not active.any():
                require(key not in exact, "MODEL_UNREACHABLE")
                inaccessible += 1
                continue
            direct.add(point,r,indices,active)
            coverage[r["id"]] += int(active.sum())
            matches.append(key)
            continue
        ctx = hand_roles.context(game,point,seat,real,gradients,cards_at)
        if ctx is None:
            require(key not in overrides and key not in exact, "MODEL_UNREACHABLE")
            inaccessible += 1
            continue
        result = _site(game,key,ctx,rules,overrides.get(key),opt,opponents,masks,coverage)
        if result is None:
            continue
        info_summary,changes,(after,hit,fixed),describe,compiled = result
        for total, change in zip(totals,changes):
            for field in total:
                total[field] += change[field]
        if page_at <= len(matches) and not sites.full:
            sites.add(dict(**info_summary, **changes[page["index"]]))
        matches.append(key)
        if key == focus:
            anchor = compiled[0][1][0] if compiled else 0
            facts, roles = describe(anchor)
            combos = game.hands[seat]
            first = page["offset"]
            require(first < len(combos), "MODEL_PAGE")
            for i in range(first, len(combos)):
                if hands.full:
                    break
                row = _row(combos[i],i,info,ctx,facts,roles[i],after,
                           [name for name,mask in hit if mask[i]])
                row["blocked"] = not bool(point.live[seat][i])
                row["locked"] = bool(fixed[i])
                hands.add(row)
            details = dict(**info_summary, before=(ctx["share"] @ ctx["before"]).tolist(),
                           after=(ctx["share"] @ after).tolist(), rows=hands.rows, offset=first, total=len(combos),
                           actionIndex=anchor, **changes[page["index"]])
    direct.flush()
    require(matches and all(coverage.values()), "MODEL_NO_MATCH")
    require(page_at < len(matches), "MODEL_PAGE")
    if details is None:
        # Search can start at a public node that the selected role doesn't
        # affect. Return real matching paths; never invent an inspection row.
        require(focus not in exact, "MODEL_NO_MATCH")
    _after_ancestors(game,real,opponents,masks,seat,matches,exact|set(overrides),totals,
                     sites.rows+sites.extra,page["index"],cancel)
    if details is not None:
        point = game.points[focus]
        for i, row in enumerate(hands.rows+hands.extra,details["offset"]):
            row["locked"] = bool(masks[page["index"],point.actions[i,0]])
    game.ranks.clear()
    require(policy_views.archive_stamp(db) == stamp, "MODEL_SOURCE")
    signature = sha256()
    for values in (opponents, masks):
        signature.update(memoryview(values).cast("B"))
    header["selection"] = dict(nodes=len(matches), skippedUnreachable=inaccessible, coverage=coverage,
                               siteOffset=page_at, sites=sites.rows, scenarios=totals)
    header["inspection"] = details
    header["constraintSha256"] = signature.hexdigest()
    if sites.extra:
        start = page_at+len(sites.rows)
        _neighbour(pages, header, q, "siteOffset", start, "selection",
                   dict(header["selection"], siteOffset=start, sites=sites.extra))
    if hands.extra:
        start = details["offset"]+len(hands.rows)
        _neighbour(pages, header, q, "offset", start, "inspection",
                   dict(details, offset=start, rows=hands.extra))
    header["reportSha256"] = digest(header)
    header["buildMs"] = 1000*(compiled_at-started)
    header["classifyMs"] = 1000*(perf_counter()-compiled_at)
    return Compiled(header,game,opponents,masks,matches,stamp)


def preview(db, q, *, memory_bytes, cancel=None, pages=None):
    return compile_experiment(db,q,memory_bytes=memory_bytes,cancel=cancel,pages=pages).header
