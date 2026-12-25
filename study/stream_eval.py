"""CPU-only streaming producer for a verified worker RLP. See STREAM-EVAL.md."""
from ctypes import CDLL, CFUNCTYPE, c_int, c_void_p
from functools import cache
from hashlib import sha256
from itertools import combinations
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


@cache
def _library():
    # Link just the worker's host hand scorer. No CUDA, driver or training imports.
    source = Path(__file__).resolve().with_suffix(".cpp")
    if not source.is_file():
        # The optional offline viewer carries the host library built on the
        # distribution machine. Never load executable code from a Study.
        from importlib.resources import files
        import atexit
        import _ctypes
        binary = files("study").joinpath("replay.bin")
        if not binary.is_file():
            raise ValueError("physical S3 requires a viewer built with --physical")
        tmp = TemporaryDirectory()
        path = Path(tmp.name) / ("replay.dll" if os.name == "nt" else "replay.so")
        path.write_bytes(binary.read_bytes())
        lib = CDLL(str(path))
        atexit.register(tmp.cleanup)
        if os.name == "nt":
            atexit.register(_ctypes.FreeLibrary, lib._handle)
        return lib
    root = source.parents[1]
    scorer = root / "cuda/worker/native.cpp"
    directory = root / "target/study"
    directory.mkdir(parents=True, exist_ok=True)
    flags = ["-std=c++20", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-shared"]
    flags += ["-static"] if os.name == "nt" else ["-fPIC", "-D__declspec(x)="]
    version = sha256(source.read_bytes() + (source.parent / 'policy_codec.hpp').read_bytes()
                     + scorer.read_bytes() + repr(flags).encode()).hexdigest()
    path = directory / ("stream-" + version + (".dll" if os.name == "nt" else ".so"))
    stamp = path.with_suffix(".sha256")
    if not (path.exists() and stamp.exists() and stamp.read_text() == sha256(path.read_bytes()).hexdigest()):
        with TemporaryDirectory(dir=directory) as tmp:
            built = Path(tmp) / path.name
            subprocess.run(["g++", *flags, source, scorer, "-o", built], check=True)
            built.replace(path)
            stamp.write_text(sha256(path.read_bytes()).hexdigest())
    lib = CDLL(str(path))
    lib.evaluate_bank.argtypes = [c_int] * 6 + [c_void_p] * 11
    lib.evaluate_bank.restype = c_int
    return lib


def _template(tree, trunk):
    nodes, edges = [], []
    start = 0 if trunk else tree.ntrunk
    frontier = {i: j for j, (i, _, _) in enumerate(tree.frontier)}
    out = 0
    for i, n in enumerate(tree.trunk if trunk else tree.group):
        offset = frontier[i] if trunk and n.kind == "c" else n.offset
        nodes.append((ord(n.kind), n.seat, n.card + 1, int(2 * n.amount),
                      len(edges), len(n.edges), offset, out))
        edges.extend((move, child - start) for move, child in n.edges)
        if n.kind == "d":
            out += len(n.edges) * tree.widths[n.seat]
    assert out == tree.units[0 if trunk else 1]
    return np.asarray(nodes, dtype="<i4"), np.asarray(edges, dtype="<i4")


def _frontier(game, tree, raw):
    """Propagate the two independent flop reach vectors, excluding chance."""
    reach = {0: list(map(np.asarray, game.weights))}
    for i, node in enumerate(tree.trunk):
        if node.kind == "d":
            seat = node.seat
            k, width = len(node.edges), game.widths[seat]
            values = raw[node.offset:node.offset + k * width].reshape(k, width).astype(float)
            total = values.sum(axis=0)
            mix = np.divide(values, total, out=np.full_like(values, 1 / k), where=total > 0)
            for p, (_, j) in zip(mix, node.edges, strict=True):
                child = reach[i].copy()
                child[seat] = child[seat] * p
                reach[j] = child
            del reach[i]
    return np.array([np.concatenate(reach[i]) for i, _, _ in tree.frontier], dtype="<f8")


def _cancel_callback(cancel):
    if cancel is None:
        return None
    last = -1.
    cancelled = False
    @CFUNCTYPE(c_int)
    def probe():
        nonlocal last, cancelled
        now = perf_counter()
        if now-last >= .05:
            last = now
            try:
                cancelled = cancelled or bool(cancel())
            except Exception:
                cancelled = True  # unavailable cancellation authority fails closed
        return int(cancelled)
    return probe


def _read(fp, count):
    if hasattr(fp, "read_words"):
        return fp.read_words(count)
    raw = np.fromfile(fp, "<f4", count=count)
    if len(raw) != count or not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("invalid or truncated policy bank")
    return raw


def evaluate(fp, game, tree, *, read=None, timings=None, cancel=None):
    """After reader.metadata(fp, digest), yield (group, values, strategy, action_ev).

    Groups 1..49, then flop trunk 0. All arrays are contiguous little-endian
    FP32. values[node, 0=display bb/1=equity, seat0 then seat1]. Flat action
    arrays follow template decisions, then actions, then physical actor hands.
    Strategy holds raw worker accumulators with zero padding for blocked
    hands. Normalize live rows in FP64, falling back to uniform for zero sums.
    The owner keeps the verified handle open and checks file identity.
    """
    start = perf_counter()
    lib = _library()
    interrupt = _cancel_callback(cancel)
    if interrupt is not None:
        lib.evaluate_cancel_bank.argtypes = [c_int]*6 + [c_void_p]*12
        lib.evaluate_cancel_bank.restype = c_int
    fp.seek(0)
    read_bank = read or _read
    def load(count):
        tick = perf_counter()
        raw = read_bank(fp, count)
        if timings is not None:
            timings["spool_bank_read_wall_s"] = timings.get("spool_bank_read_wall_s", 0.) + perf_counter()-tick
            timings["source_logical_bank_bytes"] = timings.get("source_logical_bank_bytes", 0) + raw.nbytes
        return raw
    top = load(tree.units[0])
    weights = _frontier(game, tree, top)
    starts = np.array([tree.trunk[i].edges[0][1] - tree.ntrunk
                       for i, _, _ in tree.frontier], dtype="<i4")
    sums = np.zeros_like(weights)
    hands = np.array([*game.masks[0], *game.masks[1]], dtype="<u8")
    flop = sum(1 << k for k in game.board)
    group_template = _template(tree, False)
    if timings is not None:
        timings["raw_prepare_wall_s"] = perf_counter()-start

    def run(trunk, raw, boards, nodes, edges, reach):
        values = np.empty((len(nodes), 2, len(hands)), dtype="<f4")
        strategy = np.empty(tree.units[0 if trunk else 1], dtype="<f4")
        action_ev = np.empty_like(strategy)
        arrays = (nodes, edges, starts, hands, np.array(boards, dtype="<u8"),
                  reach, raw, sums, values, strategy, action_ev)
        tick = perf_counter()
        args = (*game.widths, int(trunk), len(nodes), len(starts), len(raw),
                *(x.ctypes.data for x in arrays))
        status = lib.evaluate_bank(*args) if interrupt is None else lib.evaluate_cancel_bank(*args, interrupt)
        if timings is not None:
            timings["raw_eval_wall_s"] = timings.get("raw_eval_wall_s", 0.) + perf_counter()-tick
            timings["dense_evaluation_bytes"] = timings.get("dense_evaluation_bytes", 0) + values.nbytes + strategy.nbytes + action_ev.nbytes
        if status == 2:
            raise InterruptedError("study evaluation cancelled")
        if status:
            raise ValueError("stream evaluation failed: inconsistent layout or allocation failure")
        return values, strategy, action_ev

    for group, turn in enumerate(game.cards, 1):
        dead = flop | (1 << turn)
        boards = [dead] + [dead | (1 << r) for r in game.cards if r != turn]
        raw = load(tree.infos[group - 1][0])
        result = run(False, raw, boards, *group_template, weights)
        # No returned plane aliases the input spool. Drop its physical bank
        # before yielding the dense output to the (possibly slow) encoder.
        del raw
        yield group, *result
        del result
    boards = [flop] + [flop | (1 << a) | (1 << b) for a, b in combinations(game.cards, 2)]
    root = np.array([*game.weights[0], *game.weights[1]], dtype="<f8")
    yield 0, *run(True, top, boards, *_template(tree, True), root)
