"""Exhaustive offline audit against an independently pinned RLP (no solver)."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from .archive import source
from .capacity import LIMITS
from .replay import Layout, Replay
from .store import open_study, _check


def _quality(replay, top, layout, best, initial):
    replay.run(layout, 0, top, best=best)
    w = replay.game.widths[0]
    return [float(np.dot(weights, out)/initial/100)
            for weights, out in zip(replay.game.weights, (replay.root[:w], replay.root[w:]))]


def _rows(layout):
    by_shape = {}
    for node, pos, n in zip(layout.nodes, layout.offsets, layout.sizes):
        if n:
            by_shape.setdefault((node[5], n//node[5]), []).append(pos)
    for (k, w), offsets in by_shape.items():
        yield (np.array(offsets)[:, None]+np.arange(k*w)).reshape(-1, k, w)


def _mix(data, index):
    x = data[index].astype(float)
    total = x.sum(axis=1, keepdims=True)
    return np.divide(x, total, out=np.full_like(x, 1/x.shape[1]), where=total > 0)


def audit(rlp, digest, archives, progress=None, *, fixed=False):
    with ExitStack() as stack:
        g, t, meta, top, banks = stack.enter_context(source(rlp, digest))
        studies = [stack.enter_context(open_study(p, d)) for p, d in archives]
        for db in studies:
            _check(db.meta["provenance"]["manifestSha256"] == digest and db.meta["spec"] == meta["spec"],
                   "different reference")
        if fixed:
            _check(t.nodes == 1789786 and list(t.widths) == [237, 427] and
                   t.turn_cells+t.river_cells == 511783549 and g.pot == 2000 and g.stack == 9000
                   and meta["provenance"]["rounds"] == 64 and
                   meta["provenance"]["algorithm"] == "alternating-dcfr-1.5-0-2-f32/1",
                   "wrong fixed benchmark")
            _check({db.meta["storageMode"] for db in studies} == set(LIMITS), "missing mode")
            for db, (path, _) in zip(studies, archives):
                _check(Path(path).stat().st_size <= LIMITS[db.meta["storageMode"]],
                       "archive exceeds release budget")
        initial = studies[0]._initial
        actual = [db._blocks._block(0, 0)[0] for db in studies]
        _check(all(np.array_equal(p, top) for p in actual), "flop strategy mismatch")
        names = ["source"] + [db.meta["storageMode"] for db in studies]
        _check(len(set(names)) == len(names), "duplicate mode")
        runs = [(Replay(g, t, top), Replay(g, t, top)) for _ in names]
        layout, trunk = Layout(t), Layout(t, True)
        errors = np.zeros((len(studies), 5))
        index = list(_rows(layout))
        for group, v, p, a in banks:
            if progress:
                progress(group)
            for j, db in enumerate(studies):
                copy = np.empty_like(p)
                for r, (rows, slots) in enumerate(zip((layout if group else trunk).rows,
                                                     (layout if group else trunk).slots)):
                    policy, values, actions = db._blocks._block(group, r)
                    copy[slots] = policy
                    diff = np.abs(values.reshape(-1, 2, sum(g.widths)) - v[rows])
                    peak = [diff[:, i].max(initial=0) for i in range(2)]
                    peak.append(np.abs(actions-a[slots]).max(initial=0))
                    errors[j, 2:] = np.maximum(errors[j, 2:], peak)
                if group:
                    for ix in index:
                        x, y = _mix(p, ix), _mix(copy, ix)
                        _check(np.array_equal(x > 0, y > 0), "changed support")
                        errors[j, :2] = np.maximum(errors[j, :2], [
                            np.abs(x-y).max(), np.abs(y.sum(axis=1)-1).max()])
                    if db.meta["storageMode"] == "full":
                        _check(np.array_equal(copy, p), "raw policy mismatch")
                    for best, run in enumerate(runs[j+1]):
                        run.run(layout, group, copy, best=best)
            if group:
                for best, run in enumerate(runs[0]):
                    run.run(layout, group, p, best=best)
        results = {}
        for i, (name, (profile, response)) in enumerate(zip(names, runs)):
            ev = _quality(profile, top, trunk, False, initial)
            br = _quality(response, top, trunk, True, initial)
            item = dict(ev=ev, br=br, nashConv=sum(br)-sum(ev))
            if i:
                item["maxErrors"] = errors[i-1].tolist()
                item["rootDelta"] = max(abs(x-y) for x, y in zip(ev, results["source"]["ev"]))
                limits = [0, 1e-6, 0, 0, 0] if name == "full" else [1e-4, 1e-6, .001, .0001, .001]
                _check(np.all(errors[i-1] <= limits) and item["rootDelta"] <= (.0 if name == "full" else .0001),
                       f"{name} failed precision gate {item}")
            results[name] = item
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rlp")
    parser.add_argument("digest")
    parser.add_argument("--study", nargs=2, required=True, action="append")
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.rlp, args.digest, args.study, fixed=args.fixed), allow_nan=False))
