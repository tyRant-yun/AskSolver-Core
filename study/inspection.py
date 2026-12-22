"""Study query supplement. Standard library only. Never derives reach from EV."""
from math import fsum
from . import reports


def inspect(db, path, seat=0, start=0):
    spec = db.meta.get("spec")
    if not spec:
        raise ValueError("inspection requires complete betting terms")
    summary = db.summary(path)
    paid = [0., 0.]
    for i, step in enumerate(path):
        if isinstance(step, str):
            continue
        prev = db.summary(path[:i])
        actor = prev["actor"]
        if prev["actions"][step] == "fold":
            paid = [min(paid)] * 2
        else:
            paid[actor] += db.summary(path[:i+1])["potBb"] - prev["potBb"]
    parent = db.summary(path[:-1])["absoluteReach"] if path else 1.
    entry = summary["absoluteReach"] / parent if parent else None
    page = db.page(path, seat, start)
    rows = list(reports._rows(db, path, seat))
    total = fsum(x["jointMass"] for x in rows)
    opponent = fsum(x["reach"] for x in reports._rows(db, path, 1-seat))
    for row in page["rows"]:
        hand = row["combo"]
        blocked = any(c in summary["board"] for c in (hand[:2], hand[2:]))
        state = ("blocked" if blocked else "zero-reach" if not row["reach"] else
                 "no-compatible-opponent" if not row["opponentMass"] else "live")
        row.update(status=state, conditionalShare=row["jointMass"]/total if total else None,
                   excludedOpponentMass=max(0., opponent-row["opponentMass"]) if not blocked else None,
                   actionContributionBb=([p*v for p, v in zip(row["strategy"], row["actionEv"])]
                                         if row["actionEv"] is not None else None))
    return dict(page, stackBb=[spec["stack"]/100-x for x in paid],
                stepProbability=entry, reachable=bool(summary["absoluteReach"]),
                provenance=db.meta.get("provenance"), nodeLock="unsupported", resume="unsupported")
