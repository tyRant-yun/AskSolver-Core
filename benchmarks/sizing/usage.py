"""For each configured size measure how often it adds a distinct playable action.

A seat can open or have its first raise opportunity at most once per street.
Report probabilities per hand dealt, with reach, blockers, chance, and automatic
jam rules. Later re-raises are retained separately in the amount-level table.
"""

import argparse
from contextlib import ExitStack
from copy import copy
import ctypes as C
from math import fsum
from pathlib import Path

from menus import SEATS, STREETS, check, digest, read, write
from runner import env

env()

import numpy as np  # noqa: E402
from audit import bank_sizes  # noqa: E402
from compile import FLOW, SRC, USAGE  # noqa: E402
from complete import Overlay  # noqa: E402
from evaluate import (  # noqa: E402
    Bank,
    combine,
    flop_reach,
    legal_bits,
    pointers,
    resident,
    top_policy,
    u32,
)
from game import joint  # noqa: E402
from reader import metadata  # noqa: E402


class Reach(Bank):
    def __init__(self, g, t, reach):
        super().__init__(g, t, legal_bits(g, t, False), reach, [1, 1, 1], False)
        check(
            FLOW.with_suffix(".sha256").read_text().split()
            == [digest(x) for x in (USAGE, SRC, FLOW)],
            "run compile.py",
        )
        self.library = C.CDLL(str(FLOW))
        self.flow = self.library.flow
        self.flow.argtypes = [C.c_int] * 5 + [C.c_void_p] * 14
        self.flow.restype = C.c_int

    def __call__(self, c, raw):
        cards = [x for x in self.g.cards if x != c]
        pair = u32([self.ranks.pair[tuple(sorted((c, x)))] for x in cards])
        dead = np.array(
            [1 << c] + [(1 << c) | (1 << x) for x in cards], dtype=np.uint64
        )
        mass = np.zeros(len(self.edges))
        totals = np.empty(len(self.front))
        args = [
            self.nodes,
            self.edges,
            self.starts,
            *self.masks,
            dead,
            *self.scores,
            pair,
            raw,
            *self.w,
            mass,
            totals,
        ]
        check(
            raw.dtype == np.float32 and all(x.flags.c_contiguous for x in args),
            "bank strides",
        )
        rc = self.flow(
            *self.t.widths, len(self.nodes), raw.size, len(totals), *pointers(*args)
        )
        check(rc == 0, "reach computation failed")
        return [mass, totals], np.zeros(1)


def grouped(g, t, fp, workers, swap):
    """Sum probabilities over exact public histories with identical legal menus."""
    sizes = bank_sizes(t)
    fp.seek(0)
    raw = np.fromfile(fp, dtype="<f4", count=sizes[0])
    if swap is not None:
        swap(0, raw)
    reach = flop_reach(t, g.weights, top_policy(t, raw))
    scale = joint(g.masks, g.weights)
    check(scale > 0, "empty deal")
    bank = Reach(g, t, reach)
    (edges, frontier), _ = combine(bank, fp, sizes, workers, swap)
    check(fp.tell() == t.state // 2, "incomplete strategy")
    start = [joint(g.masks, reach[i]) for i in bank.front]
    err = float(max(abs(frontier - start)) / scale)
    check(err < 1e-9, "reach lost between flop and final outcomes")
    out = {}

    def visit(i, st, high=0, last=g.minimum, raised=False):
        n = t.trunk[i] if i < t.ntrunk else t.group[i - t.ntrunk]
        if n.kind == "c":
            for _, j in n.edges:
                visit(j, st + 1)
        if n.kind != "d":
            return
        context = (st, n.seat, n.amount, high, last, raised)
        masses = out.setdefault(context, dict.fromkeys((a for a, _ in n.edges), 0.0))
        for k, (a, j) in enumerate(n.edges):
            if st == 0:
                mass = joint(g.masks, reach[j])
            else:
                mass = float(edges[bank.nodes[i - t.ntrunk, 4] + k])
            masses[a] += mass / scale
            if a > 0:
                visit(j, st, a, a - high, bool(high and a < g.cap(n.amount)))
            else:
                visit(j, st)

    visit(0, 0)
    check(
        abs(fsum(out[(0, 0, g.pot, 0, g.minimum, False)].values()) - 1) < 1e-9,
        "missing initial mass",
    )
    return out, err


def describe(g, data):
    """An action is credited only when it vanishes on deletion of that nominal option."""
    temp = copy(g)
    temp.menus = [[None, None] for _ in STREETS]
    sheets = []
    summary = {}
    for st, seat, p, high, last, raised in sorted(data):
        key = (st, seat, p, high, last, raised)
        masses = data[key]
        reach = fsum(masses.values())
        typ = "raise" if high else "bet"
        cap = g.cap(p)
        sizes = g.menus[st][seat][int(high > 0)]

        # Compare amounts, not tokens. Empty lists are used only to identify mandatory jams.
        def targets(choices):
            temp.menus[st][seat] = (choices, choices)
            return set(temp.targets(*key))

        full, automatic = targets(sizes), targets([])
        check(full == {a for a in masses if a > 0}, "unexpected legal actions")
        actions = []
        unique = {}
        if not raised and high < cap:
            for number, (code, value) in enumerate(sizes):
                lost = full - targets(sizes[:number] + sizes[number + 1 :])
                check(len(lost) <= 1, "multiple moves for one size")
                identity = (st, seat, typ, number)
                label = (
                    value / 100
                    if code == "pot"
                    else value / 10000
                    if code == "multiple"
                    else None
                )
                row = summary.setdefault(
                    identity,
                    dict(
                        street=STREETS[st],
                        seat=SEATS[seat],
                        kind=typ,
                        unit=code,
                        value=label,
                        opportunity=0.0,
                        unique=0.0,
                        picked=0.0,
                        pickedAsJam=0.0,
                    ),
                )
                row["opportunity"] += reach
                if lost:
                    (move,) = lost
                    row["unique"] += reach
                    row["picked"] += masses[move]
                    if move == cap:
                        row["pickedAsJam"] += masses[move]
                    unique[move] = number
        for move, m in masses.items():
            actions.append(
                dict(
                    move=move,
                    automatic=move in automatic,
                    jam=move == cap,
                    uniqueIndex=unique.get(move),
                    mass=m,
                    frequency=m / reach if reach else None,
                )
            )
        sheets.append(
            dict(
                street=STREETS[st],
                seat=SEATS[seat],
                basePot=p,
                high=high,
                lastIncrement=last,
                alreadyRaised=raised,
                reach=reach,
                actions=actions,
            )
        )
    for row in summary.values():
        check(
            0 <= row["pickedAsJam"] <= row["picked"] + 1e-12
            and row["picked"] <= row["unique"] + 1e-12
            and row["unique"] <= row["opportunity"] + 1e-12
            and row["opportunity"] <= 1 + 1e-9,
            "opportunity identity",
        )
        row["frequencyWhenUnique"] = (
            row["picked"] / row["unique"] if row["unique"] else None
        )
    return list(summary.values()), sheets


def conservation(g, data):
    """Reconstruct all incoming masses from public actions, independently of hand storage."""
    from collections import defaultdict

    incoming = defaultdict(float)
    incoming[0, 0, g.pot, 0, g.minimum, False] = 1.0
    end = 0.0
    for (st, seat, p, high, last, raised), masses in data.items():
        expected = ({-2, -1} if high else {0}) | set(
            g.targets(st, seat, p, high, last, raised)
        )
        check(set(masses) == expected, "wrong amount list")
        for a, m in masses.items():
            check(0 <= m <= 1 + 1e-9, "action mass out of range")
            if a > 0:
                incoming[st, 1 - seat, p, a, a - high, bool(high and a < g.cap(p))] += m
            elif a == 0 and not seat:
                incoming[st, 1, p, 0, g.minimum, False] += m
            elif a != -2 and st < 2 and g.cap(p) > high:
                incoming[st + 1, 0, p + 2 * high, 0, g.minimum, False] += m
            else:
                end += m
    check(set(incoming) == set(data), "missing/redundant public state")
    error = max(abs(fsum(v.values()) - incoming[k]) for k, v in data.items())
    check(max(error, abs(end - 1)) < 1e-9, "joint reach flow")
    return max(error, abs(end - 1))


def verify_usage(g, report, anchors):
    """No RLP is required to re-expand the legal sizes and the public flow network."""
    check(
        report["format"] == "riverline-playable-size/1"
        and report["manifests"] == anchors
        and report["board"] == g.spec["board"]
        and report["role"] == ("paired" if len(anchors) == 2 else "direct")
        and 0 <= report["maxFlowError"] < 1e-9,
        "flow identity",
    )
    data = {
        (
            STREETS.index(x["street"]),
            SEATS.index(x["seat"]),
            x["basePot"],
            x["high"],
            x["lastIncrement"],
            x["alreadyRaised"],
        ): {a["move"]: a["mass"] for a in x["actions"]}
        for x in report["contexts"]
    }
    conservation(g, data)
    sizes, lines = describe(g, data)
    check(
        (sizes, lines) == (report["sizes"], report["contexts"]),
        "usage amounts or counts",
    )


def usage(job, paired=None, workers=4):
    with ExitStack() as stack:
        status = read(job / "status.json")
        check(status["ok"], "unsuccessful solve")
        fp = stack.enter_context((job / "policy.rlp").open("rb"))
        g, t, summary = metadata(fp, status["manifestSha256"])
        resident(summary)
        sources = [job]
        mix = None
        if paired:
            check(len(paired) == 2, "expected both unilateral games")
            sources = list(paired)
            mix = Overlay(stack, dict(enumerate(sources)), True)
            mix.bind(g, t)
        data, err = grouped(g, t, fp, workers, mix)
        err = max(err, conservation(g, data))
        sizes, lines = describe(g, data)
        return dict(
            format="riverline-playable-size/1",
            board=g.spec["board"],
            manifests=[read(s / "status.json")["manifestSha256"] for s in sources],
            role="paired" if paired else "direct",
            maxFlowError=err,
            sizes=sizes,
            contexts=lines,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="compact job directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--paired", nargs=2, metavar=("OOP", "IP"), type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    write(args.output, usage(args.job, args.paired, args.workers))
