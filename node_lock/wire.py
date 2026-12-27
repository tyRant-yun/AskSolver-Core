"""Bounded, reversible transport for wide paired reports. No float conversion."""
import json

VIEWS = ("source", "fixed", "baseline", "locked")
FIELDS = ("combo", "blocked", "status", "reach", "jointMass", "share", "evBb",
          "strategy", "actionEvBb")


def estimate(widths, locations, targets):
    # A finite binary64 round-trip takes at most 24 ASCII bytes, plus a
    # separator. The tuple's non-vector fields take at most 156. Only the
    # acting seat owns both action vectors. Include all four comparisons,
    # even if a seat loses reach. Keep space for paths, deal menus, audits
    # and target rows, and independently bound the final serialized bytes.
    size = 32768
    for p in locations:
        k = len(p["actions"])
        actor = p["actor"]
        size += 12288 + 256*k
        size += 4*(156*sum(widths) + (50*widths[actor]*k if actor is not None else 0))
    for target in targets:
        k = len(target["actions"])
        size += 2048 + 32*k + len(target["rows"])*(160+50*k)
    return size


def _rows(view):
    def encode(row):
        if set(row) != set(FIELDS):
            raise ValueError("unexpected report row fields")
        return [row[key] for key in FIELDS]
    return dict(view, rows=[[encode(r) for r in seat] for seat in view["rows"]])


def envelope(result, plain_limit=960*1024):
    # Keep previous small replies byte-compatible. A wide report still
    # fits in one authenticated response. No observations are dropped.
    plain = dict(result=result)
    bound = min(plain_limit, result["cost"]["estimatedArchiveBytes"]-2)
    if "nodes" not in result or len(json.dumps(plain, separators=(",",":"), allow_nan=False)) <= bound:
        return plain
    nodes = [{**n, **{k:_rows(n[k]) for k in VIEWS}} for n in result["nodes"]]
    return dict(rowEncoding="node-lock-rows/1", result=dict(result,nodes=nodes))
