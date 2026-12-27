"""Exact managed policy input, absolute paths and bounded paired experiments."""
from dataclasses import dataclass
from hashlib import sha256
from math import fsum, isfinite
import json

from cuda.worker.game import DECK
from study import locks, policy_views
from study.policy_lock import check_budget
from . import wire, window_budget
from study.stream_reader import _actions

VERSION = "node-lock/2"
MIB = 1 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def check_fields(item, fields):
    require(type(item) is dict and item.keys() == set(fields.split()), "invalid contract fields")


def path_key(path):
    require(type(path) is list and len(path) <= 24 and all(
        (type(x) is int and 0 <= x < 256) or (type(x) is str and x in DECK) for x in path),
        "invalid action or physical card")
    return tuple(path)


@dataclass
class Size:
    nodes: int = 0
    terminals: int = 0
    first: int = 0
    second: int = 0
    depth: int = 0

    def add(self, other, times=1):
        self.nodes += times * other.nodes
        self.terminals += times * other.terminals
        self.first += times * other.first
        self.second += times * other.second
        self.depth = max(self.depth, other.depth + 1)


def count(db, index, street, depth=0, *, node_limit=None):
    if node_limit is None:
        node_limit = window_budget.node_limit(db._game.widths)
    check_budget("window-depth","depth",depth,96,partial=True)
    node = db._node(index)
    size = Size(nodes=1)
    if node.kind == "d":
        actions = len(node.edges) * db._game.widths[node.seat]
        if node.seat == 0:
            size.first = actions
        else:
            size.second = actions
        for _, child in node.edges:
            size.add(count(db, child, street, depth + 1, node_limit=node_limit))
    elif node.kind == "c":
        cards = 52 - street
        implicit = street == len(db._game.board)
        require(street in (3, 4) and len(node.edges) == (1 if implicit else cards),
                "invalid physical chance template")
        for _, child in node.edges:
            size.add(count(db, child, street+1, depth+1, node_limit=node_limit), cards if implicit else 1)
    else:
        require(node.kind in ("f", "s") and (node.kind != "s" or street == 5),
                "unexpected unfinished river")
        size.terminals = 1
    check_budget("window-nodes","nodes",size.nodes,node_limit,partial=True)
    return size


def estimate(db, pos, rounds, reports, memory_bytes, targets=()):
    s = count(db, pos.index, len(pos.board))
    a, b = db._game.widths
    cells = s.nodes * a * b
    ends = s.terminals * a * b
    actions = s.first + s.second
    traversal = window_budget.traversal((a, b), s.nodes)
    work = window_budget.paired_work(traversal, ends, actions, rounds)
    # Sparse terminal contributions, action sequences, Python metadata,
    # current & average policies, BR passes, rank cache and report assembly.
    # The reader is admitted separately before opening the archive.
    ram = 12*MIB + 80*ends + 384*actions + 1536*s.nodes + 256*a*b*(s.depth+1)
    check_budget("window-pairs","pairs",cells,window_budget.MAX_PAIRS)
    check_budget("window","bytes",ram,memory_bytes)
    check_budget("paired-work","work",work,window_budget.MAX_WORK)
    report = wire.estimate((a,b), reports, targets)
    check_budget("report","bytes",report,960*1024)
    return dict(nodes=s.nodes, pairCells=cells, terminalCells=ends, actionCells=[s.first, s.second],
                maxDepth=s.depth, work=work, traversal=traversal, estimatedBytes=ram, estimatedArchiveBytes=report,
                backend="cpu-fp64", rounds=rounds, vramBytes=0)


def location(db, key):
    p = db._position(key)
    n = db._node(p.index)
    actor = n.seat if n.kind == "d" else None
    price = max(p.paid) - p.paid[actor] if actor is not None else 0
    return dict(path=list(key), board=list(p.board), actor=actor,
                kind={"d": "decision", "c": "chance", "s": "showdown", "f": "fold"}[n.kind],
                actions=_actions(n) if actor is not None else [], paidCbb=list(p.paid),
                callCbb=price, potCbb=db._game.pot + sum(p.paid))


def live_rows(db, path, actor):
    rows = []
    for i in range(0, db._game.widths[actor], 100):
        rows.extend(db.policy_page(path, actor, i)["rows"])
    return rows


def completion(original, actions, fixed):
    """Only for fixed continuations. Uniform if *all* free reference entries vanish."""
    free = [i for i, name in enumerate(actions) if name not in fixed]
    residual = max(0., 1. - fsum(fixed.values()))
    total = fsum(original[i] for i in free)
    values = [fixed.get(k, 0.) for k in actions]
    for i in free:
        values[i] = residual * (original[i] / total if total else 1. / len(free))
    return values, bool(not total and residual and len(free) > 1)


def prepare(db, q, memory_bytes, cancel):
    policy_views._cancel(cancel)
    stamp = policy_views.archive_stamp(db)
    check_fields(q, "studyId root path mode rounds rule paired")
    paired = q["paired"]
    check_fields(paired, "version policySha256 actor actions extra observe targetPctPot")
    check_fields(q["rule"], "kind rows")
    meta = db.meta
    source = meta["provenance"]
    require(paired["version"] == VERSION and q["rule"]["kind"] == "manual",
            "unsupported version or rule")
    require(q["studyId"] == db._blocks.digest and paired["policySha256"] == source["policySha256"] and
            meta["sourceKind"] in ("cpu-physical-average/2", "resident-policy/1") and
            meta["strategyEncoding"] == "raw-average-fp32" and meta["scope"] == "complete-tree" and
            meta["analysisProfile"] == "fixed-policy-lazy/1", "exact source identity mismatch")
    require(type(memory_bytes) is int and memory_bytes > 0, "invalid memory budget")
    require(q["mode"] in ("response", "equilibrium") and type(q["rounds"]) is int and
            1 <= q["rounds"] <= (1 if q["mode"] == "response" else 4096), "invalid solve mode or rounds")
    require(type(paired["targetPctPot"]) in (int, float) and isfinite(paired["targetPctPot"]) and
            0 < paired["targetPctPot"] <= 100, "invalid quality goal")
    require(type(paired["extra"]) is list and len(paired["extra"]) < 8 and
            type(paired["observe"]) is list and len(paired["observe"]) <= 8, "invalid observation count")
    root = path_key(q["root"])
    start = db._position(root)
    initial = db.policy_summary(root)
    require(initial["kind"] == "decision" and len(start.board) in (3, 4, 5) and
            initial["absoluteReach"] > 0, "expected a reachable postflop decision root")
    primary = dict(path=q["path"], actor=paired["actor"], actions=paired["actions"], rows=q["rule"]["rows"])
    points = [primary, *paired["extra"]]
    targets = {}
    for point in points:
        check_fields(point, "path actor actions rows")
        k = path_key(point["path"])
        require(k[:len(root)] == root and k not in targets, "duplicate or out-of-window lock")
        require(type(point["actor"]) is int and point["actor"] == paired["actor"] and
                point["actor"] in (0, 1), "one locked opponent required")
        targets[k] = point
    observations = dict.fromkeys([root, *targets, *map(path_key, paired["observe"])])
    require(all(k[:len(root)] == root for k in observations), "observation outside window")
    locations = {k: location(db, k) for k in observations}
    cost = estimate(db, start, q["rounds"], locations.values(),
                    min(memory_bytes, policy_views._host_room()), targets.values())
    receipts = []
    for k, point in targets.items():
        policy_views._cancel(cancel)
        actor = point["actor"]
        summary = db.policy_summary(k)
        require(summary["kind"] == "decision" and summary["absoluteReach"] > 0 and
                summary["actor"] == actor and summary["actions"] == point["actions"] and
                len(point["actions"]) > 1, "unreachable, forced or mismatched lock")
        rows = live_rows(db, k, actor)
        evidence = {**summary, "rows": [rows if s == actor else [] for s in (0, 1)]}
        locks.manual(evidence, point["rows"])
        selected = []
        for row in rows:
            combo = row["combo"]
            if combo not in point["rows"]:
                continue
            require(row["jointMass"] > 0, "unreachable combo")
            complete, uniform = completion(row["strategy"], summary["actions"], point["rows"][combo])
            selected.append(dict(combo=combo, reference=row["strategy"], fixed=complete,
                                 uniformRemainder=uniform, referenceJointMass=row["jointMass"]))
        receipts.append({**locations[k], "rows": selected, "referenceReach": summary["absoluteReach"],
                         "affectedMass": fsum(x["referenceJointMass"] for x in selected) /
                         fsum(r["jointMass"] for r in rows)})
    for target in receipts:
        for ancestor in receipts:
            a, b = ancestor["path"], target["path"]
            if len(a) >= len(b) or b[:len(a)] != a:
                continue
            step = b[len(a)]
            for row in ancestor["rows"]:
                if not any(t["combo"] == row["combo"] for t in target["rows"]):
                    continue
                fixed = targets[tuple(a)]["rows"][row["combo"]]
                room = fixed.get(ancestor["actions"][step], max(0., 1 - fsum(fixed.values())))
                require((row["fixed"][step] if q["mode"] == "response" else room) > 0,
                        "lock unreachable under ancestor constraint")
    require(stamp == policy_views.archive_stamp(db), "source changed")
    header = dict(version=VERSION, referenceStudyId=q["studyId"], referenceRoot=q["root"],
                  referencePath=q["path"], referencePolicySha256=paired["policySha256"],
                  gameId=meta["gameId"], contextId=meta["contextId"], actor=paired["actor"],
                  inputSha256=source.get("inputSha256"), topologySha256=source.get("topologySha256"),
                  referenceReach=initial["absoluteReach"], qualityBasis=meta["qualityBasis"],
                  sourceRounds=source.get("rounds"), effectiveStackCbb=db._game.stack,
                  rootBoard=list(start.board), board=receipts[0]["board"], actions=paired["actions"],
                  rootPotCbb=db._game.pot + 2*min(start.paid), sourceKind=meta["sourceKind"],
                  mode=q["mode"], rounds=q["rounds"], cost=cost, constraints=receipts,
                  targetPctPot=paired["targetPctPot"], constraintSha256=digest(q))
    header["reportSha256"] = digest([header, list(locations.values())])
    return header, targets, locations, stamp
