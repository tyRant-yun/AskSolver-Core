"""Single-file Study v1. Only the standard library is needed to read or write."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
import zlib


_MAGIC = b"RLSTUDY1"
_VERSION = "riverline-study/1"
_PAGE = 100
_MAX_BLOCK = 1 << 20
_MAX_MANIFEST = 64 << 20
_DECK = tuple(r + s for r in "23456789TJQKA" for s in "cdhs")
_SUMMARY = {"path", "board", "kind", "actor", "actions", "potBb",
            "absoluteReach", "frequencies", "ev", "eq"}
_ROW = {"combo", "reach", "opponentMass", "jointMass", "eq", "ev", "strategy", "actionEv"}


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _encode(value):
    # Never silently stringify JSON object keys, even inside user metadata.
    def keys(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                _check(isinstance(k, str), "non-string key")
                keys(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                keys(v)

    try:
        keys(value)
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                          allow_nan=False).encode()
    except (RecursionError, TypeError) as exc:
        raise ValueError("invalid JSON data") from exc


def _decode(data):
    def unique(pairs):
        obj = dict(pairs)
        _check(len(obj) == len(pairs), "duplicate key")
        return obj

    def finite(token):
        value = float(token)
        _check(math.isfinite(value), "nonfinite number")
        return value

    try:
        return json.loads(data.decode(), object_pairs_hook=unique,
                          parse_float=finite, parse_constant=finite)
    except RecursionError as exc:
        raise ValueError("invalid JSON depth") from exc


def _path(path):
    _check(isinstance(path, (list, tuple)) and all(
        (type(s) is int and s >= 0) or s in _DECK for s in path
    ), "invalid path")
    return tuple(path)


def _number(x):
    return type(x) in (int, float)


def _fraction(x):
    return x is None or (_number(x) and -1e-10 <= x <= 1 + 1e-10)


def _vector(v, width):
    return isinstance(v, list) and len(v) == width and all(
        x is None or _number(x) for x in v)


def _distribution(v, width):
    return _vector(v, width) and all(x is not None and 0 <= x <= 1.00001 for x in v) and (
        abs(sum(v) - 1) <= 1e-5)


def _steps(node):
    """Validate one summary and derive every required immediate successor."""
    _check(isinstance(node, dict) and _SUMMARY <= node.keys() and
           not ({"seat", "start", "total", "rows"} & node.keys()), "invalid summary")
    board, actions = node["board"], node["actions"]
    _check(isinstance(board, list) and 3 <= len(board) <= 5 and
           all(c in _DECK for c in board) and len(set(board)) == len(board), "invalid board")
    _check(all(_number(node[k]) and node[k] >= 0 for k in ("potBb", "absoluteReach"))
           and _fraction(node["absoluteReach"]) and _vector(node["ev"], 2)
           and _vector(node["eq"], 2) and all(map(_fraction, node["eq"])), "invalid aggregates")
    actor, freq = node["actor"], node["frequencies"]
    if node["kind"] == "decision":
        _check(type(actor) is int and actor in (0, 1) and isinstance(actions, list)
               and actions and all(isinstance(a, str) and a for a in actions)
               and len(set(actions)) == len(actions) and
               (freq is None if node["absoluteReach"] == 0 else
                _distribution(freq, len(actions))), "invalid decision")
        return range(len(actions))
    _check(actor is None and actions == [] and freq is None, "unexpected actions")
    if node["kind"] == "chance":
        _check(len(board) < 5, "deal after river")
        return [c for c in _DECK if c not in board]
    _check(node["kind"] == "terminal", "invalid node kind")
    return ()


def _validate_hands(hands):
    _check(isinstance(hands, list) and len(hands) == 2, "missing seat")
    for seat in hands:
        _check(isinstance(seat, list) and 0 < len(seat) <= 1326, "invalid range")
        seen = set()
        for combo in seat:
            _check(isinstance(combo, str) and combo[:2] in _DECK and combo[2:] in _DECK,
                   "invalid hand")
            cards = frozenset((combo[:2], combo[2:]))
            _check(len(cards) == 2 and cards not in seen, "duplicate cards or hand")
            seen.add(cards)


def _validate_rows(rows, expected, node, seat):
    _check(isinstance(rows, list) and len(rows) == len(expected), "wrong row count")
    width = len(node["actions"])
    for row, combo in zip(rows, expected):
        _check(isinstance(row, dict) and _ROW <= row.keys() and row["combo"] == combo,
               "missing row fields or wrong hand order")
        _check(all(_number(row[k]) and row[k] >= 0 for k in ("reach", "opponentMass", "jointMass")),
               "invalid mass")
        _check(math.isclose(row["jointMass"], row["reach"] * row["opponentMass"],
                            rel_tol=1e-9), "inconsistent joint mass")
        reached = row["jointMass"] > 0
        _check((_number(row["ev"]) if reached else row["ev"] is None)
               and (row["eq"] is None or (reached and _fraction(row["eq"]))), "invalid EV or equity")
        strategy, values = row["strategy"], row["actionEv"]
        blocked = combo[:2] in node["board"] or combo[2:] in node["board"]
        _check(not blocked or (row["reach"] == 0 and not reached), "blocked hand reached")
        if node["actor"] == seat:
            _check((blocked and strategy is None) or _distribution(strategy, width), "invalid strategy")
            _check((_vector(values, width) and all(map(_number, values))) if reached else
                   (values is None or values == [None] * width), "invalid action EV")
        else:
            _check(strategy is None and values is None, "strategy for nonactor")


def _index(manifest, data_size):
    """Offsets follow manifest order. No holes, aliases or unindexed tail."""
    _check(isinstance(manifest, dict) and manifest.get("format") == _VERSION and
           isinstance(manifest.get("meta"), dict) and isinstance(manifest.get("nodes"), list),
           "invalid or unsupported manifest")
    hands = manifest.get("hands")
    _validate_hands(hands)
    summaries, children, chunks = {}, {}, {}
    offset = 0
    for entry in manifest["nodes"]:
        _check(isinstance(entry, list) and len(entry) == 2, "invalid index entry")
        node, blocks = entry
        steps = _steps(node)
        key = _path(node["path"])
        _check(key not in summaries, "duplicate path")
        summaries[key] = node
        children[key] = [key + (step,) for step in steps]
        _check(isinstance(blocks, list), "invalid blocks")
        i = 0
        for seat, combos in enumerate(hands):
            for first in range(0, len(combos), _PAGE):
                _check(i < len(blocks) and isinstance(blocks[i], list) and len(blocks[i]) == 3,
                       "missing block")
                size, raw_size, digest = blocks[i]
                _check(all(type(n) is int and 0 < n <= _MAX_BLOCK for n in (size, raw_size))
                       and isinstance(digest, str) and len(digest) == 64 and
                       bytes.fromhex(digest).hex() == digest, "invalid block descriptor")
                chunks[key, seat, first] = (offset, size, raw_size, digest)
                offset += size
                i += 1
        _check(i == len(blocks), "extra block")
    _check(offset == data_size and () in summaries, "unexpected data length or missing root")
    edges = 0
    for parent, paths in children.items():
        for path in paths:
            card = path[-1]
            board = summaries[parent]["board"] + ([card] if isinstance(card, str) else [])
            _check(path in summaries and summaries[path]["board"] == board, "missing or wrong child")
            edges += 1
    _check(edges + 1 == len(summaries), "orphan path")
    game = manifest["meta"].get("game")
    if isinstance(game, dict):
        _check(game.get("hands", hands) == hands, "wrong game hand order")
        board = summaries[()]["board"]
        _check(game.get("board", board) == board, "wrong game board")
    origin = manifest["meta"].get("provenance")
    if isinstance(origin, dict) and "nodes" in origin:
        _check(type(origin["nodes"]) is int and origin["nodes"] == len(summaries),
               "wrong subtree size")
    return summaries, children, chunks


def _write_rows(tmp, meta, reports):
    base = tmp.tell()
    nodes, hands = [], None
    for report in reports:
        _check(isinstance(report, dict), "invalid report")
        node = report.copy()
        rows = node.pop("rows", None)
        _steps(node)
        _check(isinstance(rows, list) and len(rows) == 2 and
               all(isinstance(v, list) for v in rows), "missing seat rows")
        if hands is None:
            hands = [[r.get("combo") if isinstance(r, dict) else None for r in v] for v in rows]
            _validate_hands(hands)
        blocks = []
        for seat, vector in enumerate(rows):
            _validate_rows(vector, hands[seat], node, seat)
            for first in range(0, len(vector), _PAGE):
                raw = _encode(vector[first:first + _PAGE])
                _check(len(raw) <= _MAX_BLOCK, "page too large")
                block = zlib.compress(raw, level=3)
                tmp.write(block)
                blocks.append([len(block), len(raw), sha256(block).hexdigest()])
        nodes.append([deepcopy(node), blocks])
    manifest = dict(format=_VERSION, meta=meta, hands=hands, nodes=nodes)
    _index(manifest, tmp.tell() - base)
    return manifest


def write(path, meta, reports):
    """Stream reports to a new path. Return the SHA-256 hex digest to retain separately."""
    path = Path(path)
    if os.path.lexists(path):
        raise FileExistsError(path)
    _check(isinstance(meta, dict), "expected metadata object")
    meta = _decode(_encode(meta))  # snapshot, including tuple-to-array conversion
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            manifest = _write_rows(tmp, meta, reports)
            data = _encode(manifest)
            _check(len(data) <= _MAX_MANIFEST, "manifest too large")
            tmp.write(data)
            tmp.write(len(data).to_bytes(8, "little") + _MAGIC)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Unlike replace(), both operations fail atomically on a competing publisher.
        if os.name == "nt":
            os.rename(tmp.name, path)
        else:
            os.link(tmp.name, path)
        return sha256(data).hexdigest()
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _manifest(fp, digest):
    end = fp.seek(0, 2)
    _check(end >= 16, "missing footer")
    fp.seek(end - 16)
    size = int.from_bytes(fp.read(8), "little")
    _check(fp.read(8) == _MAGIC and 0 < size <= min(end - 16, _MAX_MANIFEST), "invalid footer")
    offset = end - 16 - size
    fp.seek(offset)
    data = fp.read(size)
    _check(len(data) == size and sha256(data).hexdigest() == digest, "unexpected manifest")
    return data, offset


def open_study(path, digest):
    """Choose the storage backend by magic, retaining the expected digest."""
    from .blocks import MAGIC

    with open(path, "rb") as fp:
        magic = fp.read(len(MAGIC))
        if magic == b"RLSTUDY3":
            from .capacity import directory
            obj, _, digest = directory(fp, digest)
            if obj.get("layout") in ("physical", "current-1", "physical-2", "physical-3"):
                from .physical import Physical
                return Physical(path, digest)
            _check(obj.get("layout") == "rows", "unknown S3 layout")
            return Study(path, digest, s3=True)
    if magic == MAGIC:
        from .stream_reader import StreamStudy
        return StreamStudy(path, digest)
    return Study(path, digest)


class Study:
    """Authenticate summaries on open and each row block before use."""

    def __init__(self, path, digest, *, s3=False):
        self._s3 = s3
        self._digest = digest
        self._lock = Lock()
        self._fp = open(path, "rb", buffering=0)
        try:
            if s3:
                from .capacity import directory
                manifest, offset, _ = directory(self._fp, digest)
                manifest["format"] = _VERSION
                offset -= 8
            else:
                data, offset = _manifest(self._fp, digest)
                manifest = _decode(data)
            self._nodes, self._children, self._chunks = _index(manifest, offset)
            self._hands = manifest["hands"]
            self.meta = manifest["meta"]
            self._cached = lru_cache(maxsize=16)(self._read)
        except BaseException:
            self._fp.close()
            raise

    def _read(self, key, seat, first):
        offset, size, raw_size, digest = self._chunks[key, seat, first]
        with self._lock:
            self._fp.seek(offset + (8 if self._s3 else 0))
            block = self._fp.read(size)
        _check(len(block) == size and sha256(block).hexdigest() == digest, "corrupt block")
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(block, raw_size + 1)
        except zlib.error as exc:
            raise ValueError("bad compression") from exc
        _check(len(raw) == raw_size and decoder.eof and not decoder.unused_data, "bad block length")
        rows = _decode(raw)
        _validate_rows(rows, self._hands[seat][first:first + _PAGE], self._nodes[key], seat)
        return rows

    def verify(self):
        """Reauthenticate the open file, bypassing cached pages."""
        with self._lock:
            if self._s3:
                from .capacity import directory
                directory(self._fp, self._digest)
            else:
                _manifest(self._fp, self._digest)
        for chunk in self._chunks:
            self._read(*chunk)
        return True

    def summary(self, path):
        _check(not self._fp.closed, "closed study")
        return deepcopy(self._nodes[_path(path)])

    def children(self, path):
        _check(not self._fp.closed, "closed study")
        return [deepcopy(self._nodes[p]) for p in self._children[_path(path)]]

    def page(self, path, seat, start=0):
        _check(type(seat) is int and seat in (0, 1) and type(start) is int and start >= 0,
               "invalid seat or offset")
        key = _path(path)
        result = self.summary(key)
        total = len(self._hands[seat])
        rows = []
        for first in range(start - start % _PAGE, min(start + _PAGE, total), _PAGE):
            rows.extend(self._cached(key, seat, first))
        pos = start % _PAGE
        return dict(result, seat=seat, start=start, total=total,
                    rows=deepcopy(rows[pos:pos + _PAGE]))

    def close(self):
        if self._cached is not None:
            self._cached.cache_clear()
            self._cached = None
        self._fp.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
