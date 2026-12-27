"""Versioned opponent hypotheses. All selectors describe public action histories."""
from math import isfinite
import re

import numpy as np

from .contract import check_fields, path_key, require

VERSION = "asksolver.experiment-plan/1"
MODEL = "asksolver.opponent-model/1"
PRESETS = set("""underbluff overbluff overfold overcall underraise overraise passive overaggressive
calling-station fit-or-fold fast-play slow-play missed-draw-give-up thin-value-deficit
polarization-error sizing-tell protection-bias river-honesty delayed-aggression custom""".split())
FILTERS = set("""all nuts strong-value thin-value showdown-value bluff-catcher weak unimproved nut-draw weak-draw
missed-draw missed-flush missed-straight missed-bluff missed-flush-bluff missed-straight-bluff bluff pure-bluff semi-bluff blocker-bluff no-key-blocker
unblocker protection uncertain""".split())
LINES = {"any", "checked-to", "check-raise", "delayed"}
ACTIONS = {"bet", "raise", "aggressive", "smallest", "largest", "call", "check", "fold"}
LIMITS = dict(frequency=(-1, 4), points=(-1, 1), mass=(-1, 4), share=(0, 1), swap=(-1, 4))


def number(x, low, high):
    return type(x) in (int, float) and isfinite(x) and low <= x <= high


def action(s):
    return type(s) is str and (s in ACTIONS or re.fullmatch(r"(?:bet|raise)-to:[1-9][0-9]{0,9}", s))


def inside(root, path):
    key = path_key(path)
    require(key[:len(root)] == root, "MODEL_PATH")
    return key


def validate(q):
    check_fields(q, "studyId root path mode rounds rule")
    opt = q["rule"]
    check_fields(opt, "kind version policySha256 targetPctPot model scenarios observe inspect")
    require(opt["kind"] == "opponent" and opt["version"] == VERSION, "MODEL_VERSION")
    require(q["mode"] in ("response", "equilibrium") and type(q["rounds"]) is int and
            1 <= q["rounds"] <= (1 if q["mode"] == "response" else 4096) and
            number(opt["targetPctPot"], 1e-9, 100), "MODEL_MODE")
    model = opt["model"]
    check_fields(model, "version name seat conflict rules overrides")
    require(model["version"] == MODEL and type(model["name"]) is str and 0 < len(model["name"].strip()) <= 80
            and type(model["seat"]) is int and model["seat"] in (0, 1)
            and model["conflict"] in ("reject", "compose"), "MODEL_VERSION")
    root = path_key(q["root"])
    inside(root, q["path"])
    if opt["observe"] is not None:
        inside(root, opt["observe"])
    require(type(model["rules"]) is list and type(model["overrides"]) is list and
            0 < len(model["rules"])+len(model["overrides"]) <= 64, "MODEL_SIZE")
    ids = set()
    for r in model["rules"]:
        required = set("id preset street action filter method change redistribute".split())
        require(type(r) is dict and required <= r.keys() <= required | {"path","line","minPot","maxPot","hands"}
                and type(r["id"]) is str and re.fullmatch("[a-zA-Z0-9_-]{1,32}", r["id"])
                and r["id"] not in {"__proto__", "manual"} and r["id"] not in ids and r["preset"] in PRESETS and r["filter"] in FILTERS
                and r["street"] in ("any","flop","turn","river") and r.get("line","any") in LINES
                and r["method"] in LIMITS and number(r["change"], *LIMITS[r["method"]])
                and action(r["action"]) and (action(r["redistribute"]) or r["redistribute"] in ("passive","proportional"))
                and number(r.get("minPot",0),0,1e9) and number(r.get("maxPot",1e9),r.get("minPot",0),1e9),
                "MODEL_RULE")
        ids.add(r["id"])
        if "path" in r:
            inside(root, r["path"])
        if "hands" in r:
            hands = r["hands"]
            require(type(hands) is list and 0 < len(hands) <= 1326 and len(set(hands)) == len(hands)
                    and all(type(h) is str and re.fullmatch(r"(?:[2-9TJQKA][cdhs]){2}",h) for h in hands),
                    "MODEL_HAND")
    paths = set()
    for row in model["overrides"]:
        check_fields(row, "path actions rows")
        k = inside(root, row["path"])
        require(k not in paths and type(row["rows"]) is dict and 0 < len(row["rows"]) <= 1326, "MODEL_CONFLICT")
        paths.add(k)
    scenarios = opt["scenarios"]
    require(type(scenarios) is list and 0 < len(scenarios) <= 25, "MODEL_SIZE")
    prev = -1
    for item in scenarios:
        check_fields(item, "scale weight")
        require(number(item["scale"], 0, 1) and item["scale"] > prev and number(item["weight"],1e-9,1e6),
                "MODEL_SCENARIOS")
        prev = item["scale"]
    page = opt["inspect"]
    require(type(page) is dict and {"index","offset"} <= page.keys() <= {"index","offset","siteOffset","heroOffset","switchOffset"}
            and all(type(x) is int and x >= 0 for x in page.values()) and page["index"] < len(scenarios),
            "MODEL_PAGE")


def select(labels, kind):
    active = [i for i, a in enumerate(labels) if "-to:" in a]
    if kind == "aggressive":
        return active
    if kind in ("bet","raise"):
        return [i for i in active if labels[i].startswith(kind+"-to:")]
    if kind in ("smallest","largest"):
        return active[:1] if kind == "smallest" else active[-1:]
    return [labels.index(kind)] if kind in labels else []


def select_rule(key, info, r):
    if r["street"] not in ("any", info["street"]) or "path" in r and tuple(r["path"]) != key:
        return []
    if r.get("line","any") != "any" and r["line"] not in info["lines"]:
        return []
    return [i for i in select(info["actions"], r["action"])
            if r.get("minPot",0) <= info["sizes"][i] <= r.get("maxPot",1e9)]


def _fill(dest, capacity, share, score, change):
    """Allocate an absolute fraction of root-of-decision compatible mass."""
    left = abs(change)
    sign = 1 if change >= 0 else -1
    # Weakest first when reducing, strongest first when adding. Preserve input
    # order on ties. Only the last hand can be partially filled.
    for i in np.argsort(-sign*score, kind="stable"):
        if left <= 1e-14:
            break
        if share[i] <= 0 or capacity[i] <= 0:
            continue
        take = min(left, capacity[i]*share[i])
        dest[i] += sign*take/share[i]
        left -= take
    require(left <= 1e-11, "MODEL_CAPACITY")


def _split(rows, indices, totals):
    old = rows[:, indices]
    mass = old.sum(1)
    weights = np.divide(old, mass[:, None], out=np.full_like(old, 1./len(indices)), where=mass[:, None] > 0)
    rows[:, indices] = weights*totals[:, None]


def adjust(rows, share, strength, rule, selected, indices, other, scale, compensate):
    """Apply a checked transformation on one decision. Returned mask includes donors."""
    before = rows[:, indices].sum(1)
    room = rows[:, other].sum(1)
    method, delta = rule["method"], rule["change"]
    matched = selected & (share > 0)
    after = before.copy()
    clipped = 0
    if method in ("frequency", "points"):
        raw = before + delta*scale*(before if method=="frequency" else 1.)
        after[matched] = np.clip(raw, 0., before+room)[matched]
        clipped = int(np.count_nonzero(matched & (np.abs(after-raw) > 1e-11)))
    else:
        mass = float(share[matched] @ before[matched])
        other_mass = float(share[~matched] @ before[~matched])
        if method == "share":
            require(mass+other_mass > 0, "MODEL_CAPACITY")
            ratio = mass/(mass+other_mass)
            want = ratio + (delta-ratio)*scale
            if abs(want-ratio) <= 1e-14:
                change = 0.
            else:
                require(other_mass > 0 and want < 1, "MODEL_CAPACITY")
                change = other_mass*want/(1.-want)-mass
        else:
            change = mass*delta*scale
        _fill(after, np.where(matched, room if change > 0 else before, 0.), share, strength, change)
        if method == "swap":
            donors = compensate & ~matched
            _fill(after, np.where(donors, before if change > 0 else room, 0.), share, strength, -change)
            matched |= donors & (after != before)
    moved = (after != before) & matched
    if not moved.any():
        return clipped, moved
    require(len(other) > 0, "MODEL_REDISTRIBUTE")
    work = rows[moved].copy()
    _split(work, indices, np.maximum(0., after[moved]))
    _split(work, other, np.maximum(0., room[moved]+before[moved]-after[moved]))
    require(np.isfinite(work).all() and np.min(work) >= 0 and
            np.max(np.abs(work.sum(1)-1.)) < 1e-10, "MODEL_CAPACITY")
    rows[moved] = work
    return clipped, moved
