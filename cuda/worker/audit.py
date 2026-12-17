"""Generate showdown tables and validate the persisted policy bytes."""

import ctypes as C
from array import array
from hashlib import sha256
from itertools import combinations

from build import DLL, digest
from game import check


def pointers(*arrays):
    return [a.buffer_info()[0] for a in arrays]


class Ranks:
    def __init__(self, game):
        stamp = DLL.with_suffix(".sha256").read_text().split()
        check(
            stamp == [digest(), sha256(DLL.read_bytes()).hexdigest()],
            "rebuild native tables",
        )
        self.lib = C.CDLL(str(DLL))
        self.lib.tables.argtypes = [C.c_int] * 2 + [C.c_void_p] * 8
        self.lib.tables.restype = None
        self.lib.valid_bank.argtypes = [C.c_void_p, C.c_int, C.c_int]
        self.lib.expand_half.argtypes = [C.c_void_p, C.c_void_p, C.c_uint]
        self.lib.expand_half.restype = C.c_int
        self.masks = [array("Q", m) for m in game.masks]
        self.pair = {p: i for i, p in enumerate(combinations(game.cards, 2))}
        flop = sum(1 << c for c in game.board)
        boards = array("Q", (flop | (1 << a) | (1 << b) for a, b in self.pair))
        self.ranks = [array("I", [0]) * (1176 * w) for w in game.widths]
        self.lookup = []
        for s in (0, 1):
            v = 1 - s
            h, b = game.widths[s], game.widths[v]
            cols = [array("I", [0]) * (1176 * n) for n in (3 * b + 53, 106, 6 * h)]
            self.lib.tables(
                h,
                b,
                *pointers(
                    self.masks[s],
                    self.masks[v],
                    boards,
                    self.ranks[s],
                    self.ranks[v],
                    *cols,
                ),
            )
            self.lookup.append([col.tobytes() for col in cols])


def bank_sizes(t):
    return [t.units[0]] + [n for n, _, _, _ in t.infos]


def write_half_bank(fp, n, cut, read, expand, poll):
    """Transcode a mixed device bank into unchanged v1 FP32 wire bytes."""
    check(0 <= cut <= n and cut % 2 == 0, "binary16 export layout")
    h = sha256()
    for bits, count, offset in ((True, cut, 0), (False, n - cut, 2 * cut)):
        width = 2 if bits else 4
        for start in range(0, count, 1 << 18):
            poll()
            size = min(1 << 18, count - start)
            data = read(offset + width * start, width * size)
            check(len(data) == width * size, "short device bank")
            if bits:
                out = array("f", [0]) * size
                check(expand(*pointers(data, out), size), "invalid binary16 average")
                data = out
            h.update(data)
            fp.write(data)
    return h.hexdigest()


def read_bank(fp, n, digest):
    data = array("f")
    data.fromfile(fp, n)
    check(sha256(data).hexdigest() == digest, "policy checksum mismatch")
    return data


def verify(t, ranks, fp, hashes, rounds, poll):
    for size, checksum in zip(bank_sizes(t), hashes, strict=True):
        poll()
        data = read_bank(fp, size, checksum)
        check(
            ranks.lib.valid_bank(data.buffer_info()[0], size, rounds),
            "invalid average policy",
        )
        del data
