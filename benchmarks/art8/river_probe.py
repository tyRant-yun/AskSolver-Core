"""Standalone ART8 showdown check. Synthetic ordered scores, direct pair oracle.

Run with --gpu only in an allocated slot. Use --baseline path/to/rake.ptx
for interleaved diagnostic timings using the prior 16-byte ABI.
"""
import argparse
from array import array
from bisect import bisect_left, bisect_right
from contextlib import closing
import csv
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from random import Random
from statistics import median
from struct import pack
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "cuda/worker"), str(ROOT / "benchmarks/profiling")]
from emit import compile_source, LIB


def tables(hero, opp, scores):
    order = sorted((m for m in opp if scores[m]), key=scores.get)
    index, segments, query = [0] * (3 * len(opp) + 53), [], []
    pos = {m: j for j, m in enumerate(opp)}
    entries = []
    start = 0
    for card in [0] + [1 << c for c in range(52)]:
        group = [m for m in order if not card or m & card]
        entries.append((start, [scores[m] for m in group]))
        segments.extend((start, len(group)))
        for m in group:
            start += 1
            index[start] = pos[m]
        start += 1
    for m in hero:
        if not scores[m]:
            query.extend([0] * 6)
            continue
        lo, hi = [], []
        for i in (0, (m & -m).bit_length(), m.bit_length()):
            base, group = entries[i]
            lo.append(base + bisect_left(group, scores[m]))
            end = bisect_right(group, scores[m])
            hi.append(base if end == len(group) else base + end + 1)
        query.extend(lo + hi)
    return index, segments, query


def fixture(h, v, n):
    rng = Random(4070 + h + 1000 * v)
    deck = [(1 << a) | (1 << b) for a, b in combinations(range(49), 2)]
    hero, opp = rng.sample(deck, h), rng.sample(deck, v)
    # Shared hand, each single blocker, live opponent and dead hero.
    if min(h, v) >= 5:
        def leading(seq):
            return [3, 5, 10, 12, 17] + [m for m in seq if m not in (3, 5, 10, 12, 17)][:len(seq)-5]
        hero, opp = leading(hero), leading(opp)
    pos = {m: j for j, m in enumerate(opp)}
    hands = []
    for m in hero:
        hands.extend(((m & -m).bit_length() - 1, m.bit_length() - 1, pos.get(m, v)))
    ranks = []
    cols = [array("I") for _ in range(3)]
    for i in range(min(n, 48)):
        dead = 48 if i < 2 else sum(1 << c for c in rng.sample(range(49), 2))
        scores = {m: 0 if m & dead else (1 if i == 1 else rng.randrange(1, 42)) for m in deck}
        if i == 0:
            scores.update({3: 20, 5: 19, 10: 21, 12: 30})
        ranks.append(scores)
        for col, entries in zip(cols, tables(hero, opp, scores), strict=True):
            col.extend(entries)
    rows, reach, truth = bytearray(), array("f"), {}
    for k in range(n):
        board = (0, 1, 0, 0, 1, 0)[k] if k < 6 else k % len(ranks)
        amount = 10000 if k % 2 else 513
        fee = min(300., amount * 0.1)
        pay, half = array("f", [amount - fee / 2, fee / 2])
        rows.extend(pack("<IIff", k, board, pay, half))
        weights = array("f", (rng.random() if rng.random() > 0.2 else 0 for _ in opp))
        if k < 5:
            if k == 0:
                weights = array("f", [0]) * v
            elif k == 1:
                weights = array("f", [2**-120]) * v
            elif min(h, v) >= 5:
                weights = array("f", [1, 0.7, 0.8, (0, 2**-100, 2**-100)[k-2]] + [0]*(v-4))
        if k == 6 and min(h, v) >= 5:
            board = 0
            rows[-16:] = pack("<IIff", k, board, pay, half)
            # Three successively smaller blocked weights, one legal loss.
            weights = array("f", [1, 2**-25, 2**-55, 2**-100] + [0]*(v-4))
        reach.extend(weights)
        if k < 12:
            scores = ranks[board]
            live = [(m, scores[m], w) for m, w in zip(opp, weights) if scores[m] and w]
            for i in range(h) if k < 7 else rng.sample(range(h), min(h, 16)):
                m = hero[i]
                rank = scores[m]
                terms = [w * (pay * ((rank > s) - (rank < s)) - half)
                         for other, s, w in live if rank and not m & other]
                truth[k*h+i] = math.fsum(terms), math.fsum(map(abs, terms))
    # Non-contiguous descriptor order guards against using blockIdx as slot.
    return [reach, *cols, array("I", rows[16:] + rows[:16]), array("I", hands)], truth


def probe(d, code, old, h, v, data, truth, n):
    from driver import F, U, ScheduledStream
    reach, idx, seg, query, rows, hero = [d.upload(F if a.typecode == 'f' else U, a) for a in data]
    out = d.upload(F, [float('nan')] * (n*h))

    def launch(image):
        fn = d.function(d.module_data(image), 'showdown')
        return d.invocation(fn, 64, n, out, reach, idx, seg, query, U(h), U(v), rows, hero)

    new = launch(code)
    d.launch(new)
    got = d.read(out, h*n)
    assert all(map(math.isfinite, got))
    errors = []
    for i, (expected, norm) in truth.items():
        error = abs(got[i] - expected)
        assert error <= 1.5e-7 * norm + 2**-149, (h, v, i, got[i], expected, norm)
        if norm:
            errors.append(error/norm)
    result = dict(h=h, v=v, checked=len(truth), max_scaled_error=max(errors, default=0))
    if old:
        with closing(ScheduledStream()) as a, closing(ScheduledStream()) as b:
            a.capture([launch(old)], 16)
            b.capture([new], 16)
            runs = {a: [], b: []}
            for stream in (a, b, a, b, b, a, b, a, a, b):
                t = perf_counter()
                stream.submit([], 64, 16)
                runs[stream].append((perf_counter() - t) * 1e6 / 64)
            before, after = runs[a][1:], runs[b][1:]
            result.update(rows=n, old_us=before, new_us=after, speedup=median(before)/median(after))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=Path, default=LIB)
    p.add_argument("--gpu", action="store_true")
    against = p.add_mutually_exclusive_group()
    against.add_argument("--baseline", type=Path)
    against.add_argument("--g3-scan", action="store_true",
                         help="compare G3 against the G2 scan at the two screening widths")
    p.add_argument("--generic", action="store_true")
    args = p.parse_args()
    baseline = args.baseline.read_bytes() if args.baseline else None
    src = (HERE / "river.cu").read_text(encoding="ascii")
    original = src
    if args.g3_scan:
        import g3_scan
        src = g3_scan.source(original)
    print(json.dumps(dict(source_sha256=sha256(src.encode()).hexdigest(),
                          baseline_sha256=sha256(baseline).hexdigest() if baseline else None,
                          gpu=args.gpu, generic=args.generic, g3_scan=args.g3_scan)), flush=True)
    with (HERE / "baseline.csv").open(encoding="utf-8-sig") as fp:
        widths = {r["id"]: (int(r["OOP"]), int(r["IP"])) for r in csv.DictReader(fp)}
    cases = ([widths[k] for k in ("3BP1", "BIG2")] if args.g3_scan
             else [(1, 1), (5, 8), *widths.values(), (800, 800)])
    for x, y in cases:
        prefix = "" if args.generic else f"#define RIVER_WIDTH {max(x,y)}\n"
        code = compile_source(prefix + src, args.bin.resolve()).encode("ascii")
        if args.g3_scan:
            baseline = compile_source(prefix + original, args.bin.resolve()).encode("ascii")
        for h, v in dict.fromkeys(((x, y), (y, x))):
            n = 1024 if baseline and args.gpu else 12
            data, truth = fixture(h, v, n)
            if args.gpu:
                from driver import BudgetedDriver
                with closing(BudgetedDriver()) as d:
                    row = probe(d, code, baseline, h, v, data, truth, n)
            else:
                row = dict(h=h, v=v, prepared=len(truth))
            print(json.dumps(row), flush=True)
