"""Reduce raw CUPTI kernel activities, separately from end-to-end timings."""

from collections import Counter
import csv
import gzip
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sizing"))
from menus import check  # noqa: E402


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii", newline="") as f:
        yield from csv.DictReader(f)


def span(events):
    # CUPTI may deliver records out of order. Sort before calling.
    check(events, "empty timeline")
    edge = events[0][0]
    union = 0
    for a, b, *_ in events:
        check(0 < a < b, "untimed kernel")
        union += max(0, b - max(edge, a))
        edge = max(edge, b)
    return edge - events[0][0], union


def activities(path, timeline, discard=2):
    train, evaluation = [], []
    streams = set()
    for item in rows(path):
        if int(item["graph"]):
            streams.add(item["stream"])
        draw = (
            int(item["start_ns"]),
            int(item["end_ns"]),
            item["kernel"],
            int(item["node"]),
            int(item["x"]),
            int(item["y"]),
        )
        (train if int(item["graph"]) else evaluation).append(draw)
    train.sort()
    evaluation.sort()
    expected = timeline["graph"]["nodes_per_round"]
    launches = timeline["graph"]["graph_launches"]
    starts = [k for k, r in enumerate(train) if r[2] == "tick_round"]
    check(
        starts == list(range(0, expected * launches, expected))
        and len(train) == expected * launches
        and len(starts) > discard,
        "unexpected, missing or reordered graph nodes",
    )
    check(
        len(evaluation) == timeline["calls"]["eval_launch"], "evaluation launch count"
    )
    check(len({v[3] for v in train}) == expected, "graph identity")
    per = []
    for i in starts[discard:]:
        block = train[i : i + expected]
        check(len({v[3] for v in block}) == expected, "wrong graph epoch")
        per.append(span(block))
    used = train[starts[discard] :]
    time = Counter()
    count = Counter()
    shows = 0
    for t, u, k, _, _, gy in used:
        time[k] += u - t
        count[k] += 1
        if k in ("parallel", "showdown"):
            shows += gy
    n = len(per)
    total = sum(time.values())
    show_time = sum(time[k] for k in ("parallel", "gather", "showdown"))
    whole, busy = span(used)
    evalu_ns, evalu_busy = span(evaluation)
    check(len(timeline["evaluation"]) == 1, "single final diagnostic EV/BR expected")
    check(
        shows % n == 0 and shows > 0 and len(streams) == 1,
        "expected all showdowns on one graph stream",
    )
    main = dict(
        trained=launches,
        discarded=discard,
        measured=n,
        kernels_per_round=expected,
        showdowns_per_round=shows // n,
        graph_ms=whole / (1e6 * n),
        kernel_ms=busy / (1e6 * n),
        gap_ms=(whole - busy) / (1e6 * n),
        summed_ms=total / (1e6 * n),
        overlap_ms=(total - busy) / (1e6 * n),
        p50_kernel_ms=median(t[1] for t in per) * 1e-6,
        busy_pct=100 * busy / whole,
        showdown_ms=show_time / (1e6 * n),
        showdown_pct=show_time * 100 / total,
        eval_kernels=len(evaluation),
        eval_span_ms=evalu_ns * 1e-6,
        eval_busy_ms=evalu_busy * 1e-6,
    )
    detail = [
        dict(
            kernel=k,
            count=count[k] // n,
            ms=v / (1e6 * n),
            pct=100 * v / total,
            mean_us=v / (1e3 * count[k]),
        )
        for k, v in time.most_common()
    ]
    return main, detail


def traffic(showdowns, hands):
    """Legacy FP64 scratch accesses implied by the two kernels, not bus bytes."""
    # For each seat, each of 49*48 ordered runouts has equal terminal multiplicity.
    # Each private hand is legal on exactly 47*46 of those boards.
    pairs = 49 * 48
    copies, rem = divmod(showdowns, 2 * pairs)
    check(not rem and len(hands) == 2, "shape mismatch")
    live = sum(hands) * 47 * 46
    # Global and two blocker entries per legal hand, 53 zero sentinels per seat,
    # both prefix and suffix. Gather makes six loads even for blocked hero hands.
    writes = 8 * 2 * (3 * live + 2 * 53 * pairs) * copies
    reads = 8 * 6 * sum(hands) * pairs * copies
    return dict(
        leaves_per_runout_seat=copies, scratch_writes=writes, scratch_reads=reads
    )


def bandwidth(path):
    # Device-wide samples. Treat gaps or counter overflow as invalid evidence.
    raw = [
        tuple(map(int, (r["start_ns"], r["end_ns"], r["read_bytes"], r["write_bytes"])))
        for r in rows(path)
    ]
    # Counter initialization can start before the first valid timestamp. The last
    # interval can be partial. Drop exactly those two boundary records in both arms.
    data = raw[1:-1]
    check(len(data) > 10, "insufficient hardware samples")
    check(all(a < b and min(x, y) >= 0 for a, b, x, y in data), "invalid PM counter")
    check(all(a[1] <= b[0] for a, b in zip(data, data[1:])), "overlapping PM samples")
    time = sum(z[1] - z[0] for z in data)
    wall = data[-1][1] - data[0][0]
    check(time >= 0.98 * wall, "incomplete hardware coverage")
    read = sum(z[2] for z in data)
    written = sum(z[3] for z in data)
    check(min(read, written) > 0, "zero byte counters")
    return dict(
        raw_samples=len(raw),
        excluded_boundary_samples=2,
        samples=len(data),
        sampled_s=time * 1e-9,
        coverage_pct=100 * time / wall,
        read_bytes=read,
        write_bytes=written,
        GB_s=(read + written) / time,
        p50_GB_s=median((x + y) / (b - a) for a, b, x, y in data),
    )


def transfers(path, receipt):
    # Logical host copies and recorded copy-engine activity are separate.
    # Inlined transfers can be absent or untimed. Never count these as zero cost.
    seen = list(rows(path))
    values = {}
    for kind, prefix, metered in [
        (1, "h2d", receipt["gpu"]["h2d"]),
        (2, "d2h", receipt["readbackBytes"]),
    ]:
        seq = sorted(
            (int(r["start_ns"]), int(r["end_ns"]), int(r["bytes"]))
            for r in seen
            if int(r["kind"]) == kind
        )
        timed = [t for t in seq if 0 < t[0] < t[1]]
        copied = sum(t[2] for t in timed)
        values[prefix + "_activities"] = len(seq)
        values[prefix + "_timed"] = len(timed)
        values[prefix + "_measured_bytes"] = copied
        values[prefix + "_worker_bytes"] = metered
        values[prefix + "_busy_ms"] = span(timed)[1] * 1e-6 if timed else None
    return values
