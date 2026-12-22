"""Compare a reopened physical Study with the independent bounded CPU oracle."""
import argparse
import json

from . import evaluate, rlp
from .reports import _rows
from .store import open_study, _check


def cross_check(path, digest, archive, manifest, prefix=()):
    game, policy = rlp.load(path, digest, prefix)
    maxima = dict(ev=0., eq=0., strategy=0., actionEv=0.)
    count = rows = 0
    with open_study(archive, manifest) as db:
        _check(db.meta["provenance"]["manifestSha256"] == digest, "wrong source")
        for ref in evaluate.reports(game, policy):
            count += 1
            key = (*prefix, *ref["path"])
            node = db.summary(key)
            for field in ("board", "actor", "kind", "actions"):
                _check(node[field] == ref[field], f"wrong {field}")
            for seat in (0, 1):
                for left, right in zip(ref["rows"][seat], _rows(db, key, seat), strict=True):
                    rows += 1
                    _check(left["combo"] == right["combo"] and
                           (left["jointMass"] > 0) == (right["jointMass"] > 0),
                           "wrong hand or reach")
                    for field in maxima:
                        x, y = left[field], right[field]
                        if field == "actionEv" and not left["jointMass"]:
                            _check(y is None, "unreachable action value")
                            continue
                        if x is None or y is None:
                            _check(x is y, f"wrong availability of {field}")
                        elif field in ("ev", "eq"):
                            maxima[field] = max(maxima[field], abs(x-y))
                        else:
                            maxima[field] = max(maxima[field], max(
                                abs(a-b) for a, b in zip(x, y, strict=True)))
    _check(max(maxima["ev"], maxima["actionEv"]) <= .001 and
           max(maxima["eq"], maxima["strategy"]) <= .0001, "cross-engine error")
    return dict(nodes=count, rows=rows, maxima=maxima)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("digest")
    parser.add_argument("archive")
    parser.add_argument("manifest")
    parser.add_argument("--prefix", type=json.loads, default=[])
    args = parser.parse_args()
    print(json.dumps(cross_check(args.source, args.digest, args.archive, args.manifest, args.prefix)))
