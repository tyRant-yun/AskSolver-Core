"""CUDA-event time per 1176-row showdown, on repeatedly reused synthetic data."""
import argparse
from contextlib import closing
from hashlib import sha256
from math import isfinite
from pathlib import Path
import random
from statistics import median
import struct
from time import perf_counter, sleep

from compare import verified, snapshot
from check_showdown import (
    B, ENTRY, WORKER, Game, Ranks, build_input, check, guarded_samples, kernel_images,
    profile, public_spot, synthetic, values, write,
)
from driver import BudgetedDriver, ScheduledStream, P, call
from monitor import Watch
from timing import Events
from training import Engine


def measure(engine, candidate, seat, baseline=None):
    e, d, m = engine, engine.d, engine.monitor
    h, v = e.widths[seat], e.widths[1 - seat]
    reach = e.upload(values(random.Random(57 + h + 2 * v), v).tobytes())
    desc = e.upload(b"".join(struct.pack("<IIf", (37*i+17) % 1176, i, (1+i%91)/1980)
                             for i in range(1176)))
    old = d.zeros(1176*h)
    new = e.upload(struct.pack("<f", float("nan")) * (1176*h))
    if baseline is None:
        a = e.showdown_jobs(seat, old, reach, desc, 1176, scratch=e.showdown_scratch(v))
    else:
        a = e.showdown_jobs(seat, old, reach, desc, 1176, backend="showdown", candidate=baseline)
    b = e.showdown_jobs(seat, new, reach, desc, 1176, backend="showdown", candidate=candidate)
    d.sync()
    chunk, repeats = 16, 4
    with closing(ScheduledStream()) as first, closing(ScheduledStream()) as second, closing(Events()) as ev:
        first.capture(a, chunk)
        second.capture(b, chunk)
        m.arm(d.bytes["owned"])

        def batch(st):
            ev.stamp(0, st.stream)
            for _ in range(repeats):
                call("cuGraphLaunch", [P, P], st.exec, st.stream)
            ev.stamp(1, st.stream)
            call("cuStreamSynchronize", [P], st.stream)
            elapsed = ev.duration()
            e.sample()
            check(elapsed > 0, "invalid event interval")
            return elapsed * 1e6 / (chunk * repeats)

        try:
            batch(first)
            batch(second)
            start = len(m.stats)
            times = [[batch(s) for s in (first, second, second, first)] for _ in range(10)]
            samples = guarded_samples(m, start, d.bytes["owned"])
            ref, got = e.pull(old, 1176*h), e.pull(new, 1176*h)
            check(ref.tobytes() == got.tobytes() and all(map(isfinite, got)), "output mismatch")
        finally:
            m.owned = 0
    base = median(t for x, _, _, y in times for t in (x, y))
    fused = median(t for _, x, y, _ in times for t in (x, y))
    wins = sum(b+c < a+d for a, b, c, d in times)
    print(h, v, round(base, 2), round(fused, 2), round((1-fused/base)*100, 2), wins, flush=True)
    return dict(hero=h, opponent=v, seat=seat, tile_us=base, showdown_us=fused,
                wins= wins, abba_us=times, repetitions=chunk*repeats, guarded_samples=samples,
                sha256=sha256(got.tobytes()).hexdigest())


def run(spot, image, reference=None):
    g = Game(build_input(spot, profile(B, B)))
    ranks = Ranks(g)
    deadline = perf_counter() + 120

    def poll():
        check(perf_counter() < deadline, "timeout")

    with closing(Watch(poll)) as m, closing(BudgetedDriver()) as d:
        e = Engine(g, ranks, m, d, dcfr=True)
        baseline = d.function(d.module_data(reference), ENTRY) if reference is not None else None
        candidate = d.function(d.module_data(image), ENTRY)
        sleep(.3)
        m.check()
        m.baseline = m.stats[-1][1]
        cases = []
        for seat in (0, 1):
            d.check_context()
            row = measure(e, candidate, seat, baseline)
            if reference is not None:
                row["v01_us"] = row.pop("tile_us")
                row["w2_us"] = row.pop("showdown_us")
            cases.append(row)
            e.free()
    return cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--proof", type=Path, required=True)
    args = p.parse_args()
    check(not args.out.exists(), "choose a new output")
    image = kernel_images(WORKER / "kernels")
    code = verified(args.proof)
    check(sha256(image).hexdigest() == code, "candidate changed")
    before = snapshot()
    root = public_spot()
    cases = []
    for spot in (root, synthetic(root, 671, 451), synthetic(root, 1176, 1176)):
        cases.extend(run(spot, image))
    write(args.out, dict(before=before, after=snapshot(), measured=code, cases=cases))
