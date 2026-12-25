"""Read-only flop capacity witness. No allocation of CFR banks, training or export."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import candidate, compact


MAX_FRAME = 256 * 1024


def normalize(frame):
    if not frame.endswith(b"\n") or len(frame) > MAX_FRAME:
        raise ValueError("bad frame size")
    lines = frame.split(b"\n")[:-1]
    if (len(lines) != 10 or len(lines[1].split(b",")) != 3
            or any(not line or any(c < 33 or c > 126 for c in line) for line in lines)
            or any(c != 10 and not 33 <= c <= 126 for c in frame)):
        raise ValueError("expected an exact LF-terminated flop frame")
    if lines[0] == b"riverline-current/2":
        lines[0] = b"riverline-flop-capacity/1"
    elif lines[0] != b"riverline-flop-capacity/1":
        raise ValueError("unsupported frame header")
    return b"\n".join(lines) + b"\n"


def board_accounting(g, tree, iso):
    """Independent count of represented board entries, not hand strength values.

    Mirrors the native deck-order equivalence and exact (not rounded) range
    weights. A mismatch with the native canonical counters rejects the audit.
    """
    public = set(g.board)
    weights = [
        {tuple(c for c in range(52) if h & (1 << c)): w for h, w in zip(masks, ws)}
        for masks, ws in zip(g.masks, g.weights)
    ]

    def switch(c, a, b):
        if c % 4 == a:
            return c - a + b
        if c % 4 == b:
            return c - b + a
        return c

    allowed = [[False] * 4 for _ in range(4)]
    if iso:
        for a in range(4):
            for b in range(4):
                allowed[a][b] = (
                    all(switch(c, a, b) in public for c in public)
                    and all(
                        all(row.get(tuple(sorted(switch(c, a, b) for c in hand))) == w
                            for hand, w in row.items())
                        for row in weights
                    )
                )

    def representatives(board):
        reps = []
        for c in range(52):
            if c in board:
                continue
            a = c % 4
            for r, item in enumerate(reps):
                d, aliases = item
                b = d % 4
                if (c // 4 == d // 4 and allowed[a][b]
                        and (len(board) == 3 or switch(board[-1], a, b) == board[-1])):
                    reps[r] = (d, aliases + 1)
                    break
            else:
                reps.append((c, 0))
        return reps

    by_card = [[sum(c in h for h in row) for c in range(52)] for row in weights]
    width = [len(row) for row in weights]
    turn_sum, river_sum = [0, 0], [0, 0]
    alias_slots = 0
    turns = representatives(g.board)
    river_reps = 0
    for tc, aliases in turns:
        live = [width[p] - by_card[p][tc] for p in range(2)]
        alias_slots += aliases * sum(live)
        turn_sum = [a + b for a, b in zip(turn_sum, live)]
        board = [*g.board, tc]
        for rc, aliases in representatives(board):
            river_reps += 1
            pair = tuple(sorted((tc, rc)))
            live = [width[p] - by_card[p][tc] - by_card[p][rc] + int(pair in weights[p])
                    for p in range(2)]
            river_sum = [a + b for a, b in zip(river_sum, live)]
            alias_slots += aliases * sum(live)
    # The Python Study geometry keeps a representative physical turn template
    # with all 48 river boards. Forced actions count for frozen storage but
    # not for training bank cells/scales.
    actions, rows = [[0, 0] for _ in range(3)], [0, 0, 0]
    for street, nodes in [(0, tree.trunk), (1, tree.group)]:
        for n in nodes:
            if n.kind != "d" or len(n.edges) <= 1:
                continue
            st = 2 if street == 1 and n.card >= 0 else street
            actions[st][n.seat] += len(n.edges)
            rows[st] += 1
    if rows[2] % 48 or any(n % 48 for n in actions[2]):
        raise ValueError("river template mismatch")
    rows[2] //= 48
    actions[2] = [n // 48 for n in actions[2]]

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    cells = sum(dot(a, b) for a, b in zip(actions, (width, turn_sum, river_sum)))
    decisions = rows[0] + len(turns)*rows[1] + river_reps*rows[2]
    full_cells = (dot(actions[0], width) + 47*dot(actions[1], width)
                  + 47*46*dot(actions[2], width))
    root_entries = sum(width)
    turn_entries, rank_entries = sum(turn_sum), sum(river_sum)
    entry_slots = root_entries + turn_entries + rank_entries
    return dict(
        turns=len(turns), rivers=river_reps, cells=cells, decisions=decisions, full_cells=full_cells,
        rootEntries=root_entries, turnEntries=turn_entries, riverRankEntries=rank_entries,
        allBoardEntries=entry_slots, aliasMapEntries=alias_slots, parentMapEntries=entry_slots,
        # Entry stores 2 card bytes and three u16 indices (same/lower/upper);
        # raw ranks are temporary during construction, not a second resident array.
        rankEntryFieldBytes=8*rank_entries, allEntryFieldBytes=8*entry_slots,
        parentMapFieldBytes=2*entry_slots, aliasMapFieldBytes=2*alias_slots,
        # This is an included part of native workspace, not additional memory.
        nativeDealMapAllowanceBytes=28*(turn_entries + rank_entries),
        nonforcedActionArityByStreet=actions, decisionTemplatesByStreet=rows,
    )


def probe(worker, expected_sha, frame, threads, symmetry, budget, timeout):
    with worker.open("rb") as fp:
        actual_sha = hashlib.file_digest(fp, "sha256").hexdigest()
    if actual_sha != expected_sha.lower():
        raise ValueError("binary pin mismatch")
    with TemporaryDirectory(prefix="compact-capacity-") as tmp:
        temporary = Path(tmp)
        handshake = subprocess.check_output([worker, "--describe-v2"], cwd=temporary,
                                            timeout=10).decode("ascii").strip()
        source = re.fullmatch(r"compact-study/2 source=([a-f0-9]{40}) average=physical-average/2 rounds=1000 bits=8,16,32 streets=3,4,5", handshake)
        if not source:
            raise ValueError("unexpected source pin or probe")
        # v2 (not study-v2) zero rounds is the exact native planner and
        # returns before Solver allocation; it does not emit topology.tsv.
        cmd = [worker, "v2", "16", str(threads), "0", budget, symmetry]
        p = subprocess.run(cmd, input=frame, cwd=temporary, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if list(temporary.iterdir()):
            raise ValueError("preflight wrote unexpected files")
    lines = p.stdout.decode("ascii").splitlines()
    if len(lines) != 1 or not lines[0].startswith("compact/2 "):
        raise ValueError("no complete native census; cannot infer production admission")
    native = dict(part.split("=", 1) for part in lines[0].split()[1:])
    if (native.get("bits") != "16" or int(native["threads"]) != threads
            or native["admitted"] not in ("true", "false")
            or (p.returncode == 0) != (native["admitted"] == "true")
            or (p.returncode and b"resident banks and workspace" not in p.stderr)):
        raise ValueError("unverified native capacity result")
    return source[1], actual_sha, native


def audit(frame, native, symmetry, threads, disk_bytes):
    g, tree = compact.geometry(frame)
    board = board_accounting(g, tree, symmetry == "iso")
    if (tree.nodes != int(native["nodes"]) or g.widths != [int(native[k]) for k in ("oop", "ip")]
            or any(board[key] != int(native[key]) for key in ("turns", "rivers", "cells", "decisions", "full_cells"))):
        raise ValueError("independent geometry or board census mismatch")
    cells, rows, workspace = [int(native[k]) for k in ("cells", "decisions", "workspace")]
    room = int(native["budget"])
    if int(native["banks"]) != cells*4 + rows*8 or int(native["required"]) != cells*4 + rows*8 + workspace:
        raise ValueError("unexpected native memory formula")
    if (native["admitted"] == "true") != (int(native["required"]) <= room):
        raise ValueError("native admission inconsistency")
    if int(native["replay"]) != 0:
        raise ValueError("unexpected native replay allocation")
    # Common physical frozen policy, including forced rows and expanded aliases,
    # regardless of solve-bank precision or suit storage representation.
    spool = 4*(tree.turn_cells+tree.river_cells)
    modes = {}
    for bits, per_pair in ((8, 2), (16, 4), (32, 8)):
        banks = cells*per_pair + rows*8
        quote_native = dict(native, bits=bits, banks=banks, required=banks+workspace)
        estimates = {}
        packed_estimates = {}
        for mode in ("compact", "standard", "full"):
            for packed, collection in ((False, estimates), (True, packed_estimates)):
                quote = candidate.capacity(tree, quote_native, disk_bytes, None, mode,
                                           audit=False, threads=threads, native_export=packed)
                collection[mode] = {
                    k: quote[k] for k in ("canTrain", "canComplete", "blocked", "peakBytes",
                                          "trainBytes", "saveBytes", "controllerBytes", "reopenBytes",
                                          "archiveEstimate", "temporaryPeakBytes", "encoderWorkers",
                                          "spoolBytes")
                }
                if packed:
                    for k in ("nativeSpoolDecodeBytes", "nativeSpoolDescriptorBytes", "sourceSpoolEncoding"):
                        collection[mode][k] = quote[k]
                    if quote["spoolBytes"] != (bits//8)*(spool//4):
                        raise ValueError("unexpected packed freeze transport size")
        # Independent FP64 physical audit is a separate optional allocation.
        replay = tree.nodes*256 + (192 << 20)
        audited = candidate.capacity(tree, dict(quote_native, replay=replay),
                                     disk_bytes, None, "full", audit=True, threads=threads)
        modes[str(bits)] = dict(
            banksBytes=banks, scaleBytes=rows*8, residentNativeBytes=banks+workspace,
            nativeAdmitted=banks+workspace <= room, nativeDeficitBytes=max(0, banks+workspace-room),
            modes=estimates, nativePackedModes=packed_estimates,
            optionalFullAuditPeakBytes=audited["peakBytes"],
            optionalNativePhysicalReplayBytes=replay,
        )
    return dict(
        native=native, board=board, publicNodes=tree.nodes, widths=g.widths,
        physicalFrozenCells=spool//4, physicalFrozenBytes=spool,
        physicalFrozenEncoding="logical-physical-fp32",
        fullPhysicalNonforcedCells=board["full_cells"],
        physicalForcedFrozenCells=spool//4-board["full_cells"],
        precision=modes, diskBytesForQuote=disk_bytes,
        warning="Static plan and phase estimates, not measured solve peak or guaranteed admission; never allocated training banks.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--worker-sha256", required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--symmetry", choices=("iso", "full"), default="iso")
    p.add_argument("--memory", default="auto")
    p.add_argument("--output-volume", type=Path, required=True,
                   help="Existing path used only to sample free disk, not a write destination.")
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--expected-public-nodes", type=int)
    p.add_argument("--expected-frozen-bytes", type=int)
    a = p.parse_args()
    if (not 1 <= a.threads <= 64 or not 1 <= a.timeout <= 120
            or not re.fullmatch(r"auto|[0-9]{3,9}", a.memory)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", a.worker_sha256)):
        p.error("invalid bounded audit arguments")
    frame0 = sys.stdin.buffer.read(MAX_FRAME+1)
    frame = normalize(frame0)
    commit, pin, native = probe(a.worker.resolve(), a.worker_sha256, frame, a.threads,
                                 a.symmetry, a.memory, a.timeout)
    report = audit(frame, native, a.symmetry, a.threads,
                   shutil.disk_usage(a.output_volume).free)
    identity = {
        "sourceCommit": commit, "exeSha256": pin,
        "sourceFrameSha256": hashlib.sha256(frame0).hexdigest(),
        "nativeFrameSha256": hashlib.sha256(frame).hexdigest(),
        "symmetry": a.symmetry, "requestedThreads": a.threads, "memory": a.memory,
    }
    match = {
        k: dict(expected=e, actual=report[k], matches=e == report[k])
        for k, e in (("publicNodes", a.expected_public_nodes),
                     ("physicalFrozenBytes", a.expected_frozen_bytes)) if e is not None
    }
    print(json.dumps(dict(schema="compact-cpu-capacity-audit/1", identity=identity,
                          referenceMatch=match, **report), sort_keys=True))


if __name__ == "__main__":
    main()
