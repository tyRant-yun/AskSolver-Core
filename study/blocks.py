"""Indexed, losslessly compressed little-endian float planes for full HU studies.

The block directory is authenticated by an out-of-band receipt. Reads verify
the requested chunks, not the whole archive. Index offsets are derived rather
than trusted. The maximum uncompressed page cache is 32 MiB per open archive.
"""
from __future__ import annotations

from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Lock
import zlib

from .store import _check, _decode, _encode

MAGIC = b"RLSTREAM"
FORMAT = "riverline-study-stream/1"
SECTIONS = ("values", "strategies", "action_ev")
FLOATS = 65536
MAX_INDEX = 64 << 20
GROUPS = (*range(1, 50), 0)


def _compress(chunk):
    data = zlib.compress(chunk, level=1)
    # zlib-ng level 1 can exceed the legacy framing allowance for noisy FP32.
    if len(data) > len(chunk) + 1024:
        data = zlib.compress(chunk, level=0)
    return data, sha256(data).hexdigest()


def _write_section(fp, plane, pool, workers):
    buf = memoryview(plane)
    _check(buf.c_contiguous and buf.itemsize == 4 and buf.format in ("f", "<f")
           and sys.byteorder == "little", "expected contiguous little-endian float32")
    buf = buf.cast("B")
    blocks, pending = [], deque()

    def flush():
        data, digest = pending.popleft().result()
        fp.write(data)
        blocks.append([len(data), digest])

    for start in range(0, len(buf), 4 * FLOATS):
        pending.append(pool.submit(_compress, buf[start:start + 4 * FLOATS]))
        if len(pending) >= 2 * workers:
            flush()
    while pending:
        flush()
    return [len(buf) // 4, blocks]


def write(path, meta, groups, workers=4):
    """Publish a new archive only after consuming the entire validated generator."""
    _check(type(workers) is int and 1 <= workers <= 16, "invalid compressor count")
    path = Path(path)
    if os.path.lexists(path):
        raise FileExistsError(path)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp, ThreadPoolExecutor(max_workers=workers) as pool:
            tmp.write(MAGIC)
            index = []
            it = iter(groups)
            for expected in GROUPS:
                item = next(it, None)
                _check(item is not None and len(item) == 4 and item[0] == expected,
                       "missing or unordered strategy bank")
                index.append([_write_section(tmp, plane, pool, workers) for plane in item[1:]])
                del item
            _check(next(it, False) is False, "unexpected trailing bank")
            data = _encode(dict(format=FORMAT, meta=meta, banks=index))
            _check(len(data) <= MAX_INDEX, "index exceeds format limit")
            tmp.write(data)
            tmp.write(len(data).to_bytes(8, "little"))
            tmp.write(MAGIC)
            tmp.flush()
            os.fsync(tmp.fileno())
        if os.name == "nt":
            os.rename(tmp.name, path)
        else:
            os.link(tmp.name, path)
        return sha256(data).hexdigest()
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _directory(fp, digest):
    length = fp.seek(0, 2)
    _check(length >= 24, "missing stream footer")
    fp.seek(0)
    _check(fp.read(8) == MAGIC, "invalid stream header")
    fp.seek(-16, 2)
    size = int.from_bytes(fp.read(8), "little")
    _check(fp.read(8) == MAGIC and 0 < size <= min(length - 24, MAX_INDEX),
           "invalid stream footer")
    offset = length - size - 16
    fp.seek(offset)
    data = fp.read(size)
    _check(len(data) == size and sha256(data).hexdigest() == digest, "unexpected stream manifest")
    return data, offset


def _index(data, end):
    manifest = _decode(data)
    _check(isinstance(manifest, dict) and manifest.get("format") == FORMAT and
           isinstance(manifest.get("meta"), dict), "unsupported stream manifest")
    banks = manifest.get("banks")
    _check(isinstance(banks, list) and len(banks) == len(GROUPS), "missing banks")
    offset = len(MAGIC)
    index = {}
    for group, bank in zip(GROUPS, banks):
        _check(isinstance(bank, list) and len(bank) == len(SECTIONS), "missing sections")
        for name, entry in zip(SECTIONS, bank):
            _check(isinstance(entry, list) and len(entry) == 2, "invalid section")
            count, blocks = entry
            _check(type(count) is int and count >= 0 and isinstance(blocks, list)
                   and len(blocks) == (count + FLOATS - 1) // FLOATS, "invalid section size")
            parts = []
            for i, block in enumerate(blocks):
                _check(isinstance(block, list) and len(block) == 2, "invalid block")
                n, digest = block
                raw = 4 * min(FLOATS, count - i * FLOATS)
                _check(type(n) is int and 0 < n <= raw + raw // 8 + 1024 and isinstance(digest, str)
                       and len(digest) == 64 and offset + n <= end, "invalid chunk size or digest")
                parts.append((offset, n, raw, digest))
                offset += n
            index[group, name] = count, parts
    _check(offset == end, "unexpected stream tail")
    return manifest["meta"], index


class Blocks:
    def __init__(self, path, digest):
        self._lock = Lock()
        self._digest = digest
        self._fp = open(path, "rb", buffering=0)
        try:
            self.meta, self._index = _index(*_directory(self._fp, digest))
            self._cache = lru_cache(maxsize=128)(self._chunk)
        except BaseException:
            self._fp.close()
            raise

    def _chunk(self, desc):
        offset, size, limit, digest = desc
        with self._lock:
            self._fp.seek(offset)
            data = self._fp.read(size)
        _check(len(data) == size and sha256(data).hexdigest() == digest, "corrupt float block")
        z = zlib.decompressobj()
        try:
            raw = z.decompress(data, limit + 1)
        except zlib.error as exc:
            raise ValueError("invalid compressed float block") from exc
        _check(len(raw) == limit and z.eof and not z.unused_data, "float block length mismatch")
        return raw

    def size(self, group, section):
        return self._index[group, section][0]

    def read(self, group, section, start, count):
        _check(not self._fp.closed, "closed study")
        length, chunks = self._index[group, section]
        _check(type(start) is int and type(count) is int and start >= 0 and count >= 0
               and start + count <= length, "invalid plane slice")
        result = array("f")
        while count:
            slot, first = divmod(start, FLOATS)
            n = min(FLOATS - first, count)
            raw = self._cache(chunks[slot])
            result.frombytes(memoryview(raw)[4 * first:4 * (first + n)])
            count -= n
            start += n
        if sys.byteorder != "little":
            result.byteswap()
        return result

    def verify(self):
        with self._lock:
            _directory(self._fp, self._digest)
        for _, parts in self._index.values():
            for desc in parts:
                self._chunk(desc)
        return True

    def close(self):
        self._cache.cache_clear()
        self._fp.close()
