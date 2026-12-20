"""GPU differential test. Check every runout, not just the root EV or BR.

Compare tile.ptx against the explicit fused candidate on identical tables
and synthetic reach values. Use --synthetic or point --lab at pinned PR15 data.
It never constructs an alternative betting tree or trains a policy.
"""

from array import array
import argparse
from contextlib import closing
from hashlib import sha256
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
import random
import struct
import sys
from time import perf_counter, sleep

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sizing"))
from menus import (  # noqa: E402
    B,
    DEV,
    DECK,
    WORKER,
    build_input,
    check,
    public_spot,
    profile,
    real_spot,
    write,
)
from game import Game  # noqa: E402
from audit import Ranks  # noqa: E402

TILE_SHA256 = "c92e34cab784f99478c8b55736dc517c5c4734c5010444b98eb55e47d5fbfe64"
ENTRY = "showdown"


def kernel_images(folder):
    # Fail before loading CUDA, native tables or a private input.
    path = folder / "showdown.ptx"
    check(path.is_file(), f"missing candidate {path} (build with emit.py)")
    image = path.read_bytes()
    tile = (folder / "tile.ptx").read_bytes()
    check(sha256(tile).hexdigest() == TILE_SHA256, "unexpected tile.ptx reference")
    check(image.strip() and image != tile, "empty or reference showdown.ptx candidate")
    return image


def synthetic(base, a, b):
    cards = [i for i in DECK if i not in base["board"]]
    hands = [i + j for i, j in combinations(cards, 2)]
    random.Random(93).shuffle(hands)
    return dict(
        base, ranges=[dict.fromkeys(hands[:a], 1.0), dict.fromkeys(hands[-b:], 1.0)]
    )


def values(rng, n):
    special = (0.0, 1.0, 2.0**-149, 2.0**-126, 2.0**-65, 2.0**-33, 0.5)
    data = array("f")
    for k in range(1176):
        if k % 11 == 0:
            data.extend([0.0] * n)
        elif k % 3 == 0:
            data.extend(rng.choices(special, k=n))
        else:
            data.extend(rng.random() for _ in range(n))
    return data


def guarded_samples(m, start, owned):
    # The differential holds the allocation after launch. This is not a kernel timer.
    samples = [s for s in m.stats[start:] if s[2] == owned]
    check(owned > 0 and samples and all(local >= owned and remote <= m.baseline
          for local, remote, _ in samples), "no guarded residency sample")
    return len(samples)


def compare(e, ranks, seat, candidate):
    d = e.d
    h, v = e.widths[seat], e.widths[1 - seat]
    raw = values(random.Random(57 + h + 2 * v), v)
    reach = e.upload(raw.tobytes())
    # Odd permutation. Physical row, sorted board pair and payoff must stay together.
    row = [((i * 37 + 17) % 1176, i, (1 + i % 91) / 1980) for i in range(1176)]
    desc = e.upload(b"".join(struct.pack("<IIf", *x) for x in row))
    scratch = e.showdown_scratch(v)
    prev = d.zeros(1176 * h)
    # A missed write must fail even on blocked hands and all-zero reach rows.
    current = e.upload(struct.pack("<f", float("nan")) * (1176 * h))
    d.sync()
    m = e.monitor
    m.arm(d.bytes["owned"])
    samples = len(m.stats)
    try:
        for job in e.showdown_jobs(seat, prev, reach, desc, len(row), scratch=scratch):
            d.launch(job)
        for job in e.showdown_jobs(
            seat, current, reach, desc, len(row), backend="showdown", candidate=candidate
        ):
            d.launch(job)
        d.sync()
        ref = e.pull(prev, 1176 * h)
        got = e.pull(current, 1176 * h)
        sleep(0.12)
        e.sample()
        guarded_samples(m, samples, d.bytes["owned"])
    finally:
        m.owned = 0
    if ref.tobytes() != got.tobytes():
        at = next(
            i
            for i, (x, y) in enumerate(zip(ref, got, strict=True))
            if struct.pack("<f", x) != struct.pack("<f", y)
        )
        raise ValueError(("different showdown", seat, h, v, at, ref[at], got[at]))
    check(all(map(isfinite, got)), "non-finite showdown")
    # Independent enumeration, outside the timed benchmark, for selected physical hands.
    tested = 0
    masks = ranks.masks
    for i in (0, 1, 15, 16, 31, 32, 187, 653, 1023, 1024, 1175):
        slot, _, factor = row[i]
        hero = ranks.ranks[seat][i * h : (i + 1) * h]
        opp = ranks.ranks[1 - seat][i * v : (i + 1) * v]
        weights = raw[slot * v : (slot + 1) * v]
        for j in range(0, h, max(1, h // 13)):
            assert len(opp) == v
            result = 0.0
            if hero[j]:
                for rank, mask, w in zip(opp, masks[1 - seat], weights, strict=True):
                    if rank and not mask & masks[seat][j]:
                        result += w * ((hero[j] > rank) - (hero[j] < rank))
            check(
                isclose(got[slot * h + j], result * factor, rel_tol=3e-6, abs_tol=1e-6),
                ("direct showdown", i, j),
            )
            tested += 1
    return dict(
        seat=seat,
        hero=h,
        opponent=v,
        rows=len(row),
        matched_floats=len(got),
        cpu_values=tested,
        sha256=sha256(got.tobytes()).hexdigest(),
    )


def run(spot, image):
    from driver import BudgetedDriver
    from monitor import Watch
    from training import Engine

    g = Game(build_input(spot, profile(B, B)))
    ranks = Ranks(g)
    deadline = perf_counter() + 120

    def poll():
        check(perf_counter() < deadline, "timeout")

    with closing(Watch(poll)) as m, closing(BudgetedDriver()) as d:
        engine = Engine(g, ranks, m, d, dcfr=True)
        # Engine already binds parallel/gather from tile.ptx (unchanged by DCFR).
        module = d.module_data(image)
        try:
            candidate = d.function(module, ENTRY)
        except RuntimeError as exc:
            raise RuntimeError(f"showdown.ptx missing entry {ENTRY}") from exc
        sleep(0.3)
        m.check()
        m.baseline = m.stats[-1][1]
        cases = []
        for s in (0, 1):
            d.check_context()
            cases.append(compare(engine, ranks, s, candidate))
            engine.sample()
            engine.free()
    return cases


def spots(lab):
    root = public_spot() if lab is None else real_spot(DEV, lab)
    yield root
    for a, b in (
        (1, 2),
        (3, 31),
        (32, 33),
        (63, 65),
        (256, 257),
        (1023, 1024),
        (1176, 1176),
    ):
        yield synthetic(root, a, b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="public fixtures only")
    source.add_argument("--lab", type=Path, help="explicit root containing both PR15 frames")
    args = p.parse_args()
    image = kernel_images(WORKER / "kernels")
    tests = []
    for cfg in spots(args.lab):
        result = run(cfg, image)
        tests.extend(result)
        print("equal", result[0]["hero"], result[0]["opponent"], flush=True)
    write(
        args.out,
        dict(
            cases=tests,
            source="synthetic" if args.synthetic else "PR15",
            reference=TILE_SHA256,
            measured=sha256(image).hexdigest(),
            reference_entries=["parallel", "gather"],
            measured_entries=[ENTRY],
        ),
    )
