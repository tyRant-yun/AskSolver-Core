"""Offline query benchmark. Run once per archive in a fresh process."""
import argparse
import json
import random
import statistics
from time import perf_counter

from .store import open_study
from .reports import range_report, hand


def measure(path, digest, count=200):
    import psutil
    proc = psutil.Process()
    start = proc.memory_info().rss
    begin = perf_counter()
    with open_study(path, digest) as db:
        opened = perf_counter()
        root = range_report(db, [], 0)
        matrix = perf_counter()
        from cuda.worker.game import DECK
        rng = random.Random(3728)
        samples = {k: [] for k in ("first", "cached", "combo", "river")}
        rss = proc.memory_info().rss
        for i in range(count):
            cards = rng.sample([c for c in DECK
                                if c not in db.meta["game"]["board"]], 2)
            path = [0, 0, cards[0]]
            if i % 4:
                path.extend([0, 0, cards[1]])
            if i % 3:
                path.append(0)
            t = perf_counter()
            result = db.page(path, 0)
            first = perf_counter()
            db.page(path, 0)
            cached = perf_counter()
            hand(db, path, 0, rng.choice(result["rows"])["combo"])
            end = perf_counter()
            samples["first"].append(first-t)
            if i % 4:
                samples["river"].append(first-t)
            samples["cached"].append(cached-first)
            samples["combo"].append(end-cached)
            rss = max(rss, proc.memory_info().rss)
        rss = max(rss, getattr(proc.memory_info(), "peak_wset", 0))
        return dict(openMs=(opened-begin)*1000, matrixMs=(matrix-begin)*1000,
                    rootRows=len(root["rows"]), extraMiB=(rss-start)/2**20,
                    peakMiB=rss/2**20, samples=count,
                    p95Ms={k: statistics.quantiles(v, n=100, method="inclusive")[94]*1000
                           for k, v in samples.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("digest")
    args = parser.parse_args()
    print(json.dumps(measure(args.archive, args.digest)))
