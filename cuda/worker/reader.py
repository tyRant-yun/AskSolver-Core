"""Read-only, CUDA-free validation and path queries on a committed policy."""

from array import array
from hashlib import sha256
from itertools import accumulate
from math import fsum, isfinite
import os

from audit import bank_sizes
import resident_layout
import e6m9
from game import (
    DCFR,
    DECK,
    FORMAT,
    MAGIC,
    Game,
    Tree,
    check,
    compatible,
    exact,
    joint,
    loads,
    policy_algorithm,
    round_limit,
    valid_delay,
)


ARCHIVE_SUFFIX = ".rlp"
MANIFEST_DIGEST_BYTES = sha256().digest_size
MANIFEST_LENGTH_BYTES = 8
FOOTER_BYTES = MANIFEST_DIGEST_BYTES + MANIFEST_LENGTH_BYTES + len(MAGIC)


def write_manifest(fp, data):
    """Append the archive trailer and return the identity used by readers."""
    digest = sha256(data).digest()
    fp.write(data + digest + len(data).to_bytes(MANIFEST_LENGTH_BYTES, "little") + MAGIC)
    return digest.hex()


def _manifest(fp, expected):
    """Verify the envelope. Callers must authenticate every bank before use."""
    end = fp.seek(0, 2)
    check(end >= FOOTER_BYTES, "missing commit footer")
    footer_start = end - FOOTER_BYTES
    fp.seek(footer_start)
    digest = fp.read(MANIFEST_DIGEST_BYTES)
    size = int.from_bytes(fp.read(MANIFEST_LENGTH_BYTES), "little")
    check(fp.read(len(MAGIC)) == MAGIC and 0 < size <= min(footer_start, 2**22), "invalid footer")
    manifest_start = footer_start - size
    fp.seek(manifest_start)
    data = fp.read(size)
    check(sha256(data).digest() == digest, "manifest checksum mismatch")
    check(expected is None or digest.hex() == expected, "unexpected manifest")
    m = loads(data)
    exact(m, ("format", "outcome", "input", "banks", "summary"))
    check(m["format"] == FORMAT and m["outcome"] == "complete", "unsupported archive")
    summary = m["summary"]
    check(
        summary["inputSha256"] == sha256(m["input"].encode()).hexdigest(),
        "input mismatch",
    )
    game = Game(loads(m["input"]))
    t = Tree(game)
    delay = summary.get("schedule", {}).get("delay", 0)
    rounds = summary["gpu"]["rounds"]
    dcfr = summary["algorithm"] in (DCFR, e6m9.ALGORITHM)
    if "trainingLayout" in summary or summary["algorithm"] == e6m9.ALGORITHM:
        check(dcfr and "nodeLock" not in summary, "unsupported training layout")
        resident_layout.validate(game, t, summary)
    check(
        type(rounds) is int and valid_delay(delay, rounds)
        and rounds <= round_limit(delay, dcfr)
        and (not dcfr or delay == 0)
        and summary["algorithm"] == policy_algorithm(delay, summary["algorithm"] if dcfr else None)
        and summary["publicNodes"] == t.nodes
        and summary["handCounts"] == game.widths
        and summary["fp32TableBytes"] == t.state
        and summary["gpu"]["nodes"] == t.nodes
        and summary["memory"]["resident_samples"] > 0
        and summary.get("policyValidated") is True
        and summary["quality"] == "not-evaluated"
        and summary["contextVerified"] is True
        and manifest_start == t.state // 2,
        "inconsistent archive",
    )
    if not hasattr(t, "infos"):
        t.layouts(game.masks, game.cards)
    fp.seek(0)
    check(len(m["banks"]) == 1 + len(game.cards), "missing banks")
    return game, t, dict(**summary, manifestSha256=digest.hex(), archiveBytes=end), m["banks"]


def metadata(fp, expected):
    game, t, summary, banks = _manifest(fp, expected)
    for count, checksum in zip(bank_sizes(t), banks, strict=True):
        h = sha256()
        left = 4 * count
        while left:
            buf = fp.read(min(left, 4 << 20))
            check(buf, "short bank")
            h.update(buf)
            left -= len(buf)
        check(h.hexdigest() == checksum, "bank checksum mismatch")
    return game, t, summary


def strategy(fp, t, bases, group, i, n):
    width = t.widths[n.seat]
    if group == 0:
        offset, pitch, inverse = n.offset, width, range(width)
    else:
        _, _, maps, inv = t.infos[group - 1]
        slot = t.keys[i]
        offset, packed = maps[n.seat][2 * slot : 2 * slot + 2]
        ordinal, pitch = divmod(packed, 65536)
        inverse = inv[n.seat][ordinal * width : (ordinal + 1) * width]
    fp.seek(4 * (bases[group] + offset))
    k = len(n.edges)
    data = array("f")
    data.fromfile(fp, k * pitch)
    rows = []
    for j in inverse:
        if j == 65535:
            rows.append(None)
            continue
        values = [data[a * pitch + j] for a in range(k)]
        check(all(isfinite(x) and x >= 0 for x in values), "invalid policy")
        total = fsum(values)
        rows.append([x / total if total else 1 / k for x in values])
    return rows


def query(fp, game, t, path, start, *, strategy_provider=None):
    check(type(path) is list and len(path) <= 24, "invalid path")
    bases = list(accumulate(bank_sizes(t), initial=0))
    group = i = 0
    weights = game.weights.copy()
    board = list(game.spec["board"])
    cards = game.cards.copy()
    check(all(type(step) is dict for step in path), "bad path")
    for step in path + [None]:
        n = t.trunk[i] if not group else t.group[i - t.ntrunk]
        if n.kind == "d":
            mix = (strategy(fp, t, bases, group, i, n) if strategy_provider is None
                   else strategy_provider(group, i, n))
        if step is None:
            break
        if n.kind == "c":
            exact(step, ("kind", "card"))
            check(step["kind"] == "deal", "expected deal")
            c = DECK.index(step["card"])
            j = cards.index(c)
            cards.remove(c)
            board.append(DECK[c])
            if not group:
                group = j + 1
                j = 0
            i = n.edges[j][1]
            weights = [
                [0.0 if m & (1 << c) else w for m, w in zip(ms, ws)]
                for ms, ws in zip(game.masks, weights)
            ]
        else:
            exact(step, ("kind", "index"))
            a = step["index"]
            check(
                n.kind == "d"
                and step["kind"] == "action"
                and type(a) is int
                and 0 <= a < len(n.edges),
                "illegal action",
            )
            weights[n.seat] = [
                w * row[a] if row else 0.0 for w, row in zip(weights[n.seat], mix)
            ]
            i = n.edges[a][1]
    mass = joint(game.masks, weights)
    result = dict(
        path=path,
        board=board,
        counts=t.widths,
        absoluteReach=mass
        / joint(game.masks, game.weights)
        / (1, 45, 1980)[len(board) - 3],
    )
    if n.kind == "c":
        return dict(**result, kind="chance", deals=[DECK[c] for c in cards])
    if n.kind != "d":
        return dict(
            **result, kind="terminal", reason="fold" if n.kind == "f" else "showdown"
        )
    s = n.seat
    check(0 <= start < t.widths[s], "invalid page offset")
    opp = compatible(game.masks[s], game.masks[1 - s], weights[1 - s])
    actions = []
    for move, _ in n.edges:
        if move <= 0:
            actions.append(dict(kind={0: "check", -1: "call", -2: "fold"}[move]))
        else:
            actions.append(
                dict(
                    kind="raise-to" if n.edges[0][0] == -2 else "bet-to",
                    toCbb=move,
                    jam=move == game.cap(n.amount),
                )
            )
    rows = [
        dict(
            index=j,
            combo=game.hands[s][j],
            reach=weights[s][j],
            compatibleMass=opp[j] if mix[j] else 0.0,
            strategy=mix[j],
        )
        for j in range(start, min(start + 100, t.widths[s]))
    ]
    return dict(**result, kind="decision", actor=s, actions=actions, rows=rows)


def reopen(args):
    check(args.archive.suffix == ARCHIVE_SUFFIX, "expected committed .rlp")
    with args.archive.open("rb") as fp:
        game, t, summary = metadata(fp, args.manifest)
        if args.cmd == "open":
            return summary
        return dict(
            manifestSha256=summary["manifestSha256"],
            page=query(fp, game, t, loads(args.path), args.start),
        )


def file_identity(fp):
    st = os.fstat(fp.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def open_session_archive(path):
    if os.name != "nt":
        return path.open("rb")

    # Deny write/delete sharing while the validated Windows handle is alive.
    import ctypes as C
    import msvcrt
    from ctypes import wintypes as W

    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (
        W.LPCWSTR, W.DWORD, W.DWORD, W.LPVOID, W.DWORD, W.DWORD, W.HANDLE
    )
    kernel.CreateFileW.restype = W.HANDLE
    kernel.CloseHandle.argtypes = (W.HANDLE,)
    kernel.CloseHandle.restype = W.BOOL
    handle = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x80, None)
    if handle == C.c_void_p(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    try:
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def serve(args, stdin, emit):
    """One immutable, hash-pinned archive and a sequential read-only session."""
    check(args.archive.suffix == ARCHIVE_SUFFIX, "expected committed .rlp")
    check(
        len(args.manifest) == 64
        and all(c in "0123456789abcdef" for c in args.manifest),
        "serve requires a lowercase SHA-256 manifest identity",
    )
    with open_session_archive(args.archive) as fp:
        identity = file_identity(fp)
        game, t, summary = metadata(fp, args.manifest)
        check(file_identity(fp) == identity, "archive changed while opening")
        emit(dict(ok=True, event="ready", **summary))
        max_request = 8192
        while line := stdin.readline(max_request + 1):
            check(len(line) <= max_request and line.endswith(b"\n"),
                  "oversize or incomplete query request")
            if file_identity(fp) != identity:
                raise ValueError("archive changed; reopen required")
            rid = None
            try:
                req = loads(line.decode("utf-8"))
                check(type(req) is dict, "expected query object")
                rid = req.get("id")
                check(type(rid) is str and 0 < len(rid) <= 128, "invalid request id")
                exact(req, ("id", "path", "start"))
                check(type(req["start"]) is int and req["start"] >= 0,
                      "invalid page offset")
                page = query(fp, game, t, req["path"], req["start"])
                response = dict(ok=True, id=rid, page=page)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                response = dict(ok=False, id=rid if type(rid) is str else None,
                                code="invalid-query", message=str(exc))
            if file_identity(fp) != identity:
                raise ValueError("archive changed; reopen required")
            emit(response)
