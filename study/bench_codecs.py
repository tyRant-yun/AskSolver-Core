"""Measure one full S2 turn's river policy. One independent frame per board."""
import argparse
import json
import random
from statistics import quantiles
from time import perf_counter
import zlib

import lz4.frame
import numpy as np

from . import codec
from .replay import Layout, Replay
from .store import open_study


def compare(db, group=1):
    layout = Layout(db._tree)
    read = lambda g: np.array(db._blocks.read(g, "strategies", 0, db._tree.units[bool(g)]))
    replay = Replay(db._game, db._tree, read(0))
    raw = read(group)
    x = [raw[ix] for ix in layout.slots[1:]]
    nodes = [layout.nodes[ix] for ix in layout.rows[1:]]
    modes = {
        "zlib-1": (lambda i, a: zlib.compress(a, 1), lambda i, d: zlib.decompress(d)),
        "zstd-5": (lambda i, a: codec.pack(a), lambda i, d: codec.unpack(d, x[i].nbytes)),
        "lz4": (lambda i, a: lz4.frame.compress(a), lambda i, d: lz4.frame.decompress(d)),
        "shuffle": (lambda i, a: codec.pack(codec.shuffle(a)),
                    lambda i, d: codec.unshuffle(codec.unpack(d, x[i].nbytes), "<f4")),
        "xor": (lambda i, a: codec.pack(codec.shuffle(
            a.view("<u4") ^ np.roll(a.view("<u4"), 1) * (np.arange(len(a)) > 0))),
                lambda i, d: np.bitwise_xor.accumulate(codec.unshuffle(
                    codec.unpack(d, x[i].nbytes), "<u4")).view("<f4")),
    }
    for mode in ("compact", "standard"):
        def encode(i, a, mode=mode):
            return codec.policy(replay, group, i+1, nodes[i], a.copy(), mode)[0]

        def decode(i, d, mode=mode):
            a = np.zeros_like(x[i])
            codec.policy(replay, group, i+1, nodes[i], a, mode, d)
            return a
        modes[mode] = encode, decode

    report = dict(rawBytes=sum(a.nbytes for a in x), decodedBoardBytes=max(a.nbytes for a in x))
    for key, (encode, decode) in modes.items():
        begin = perf_counter()
        blobs = [encode(i, a) for i, a in enumerate(x)]
        end = perf_counter()
        decode(0, blobs[0])
        first = perf_counter()
        times = []
        for i in random.Random(719).sample(range(48), 48):
            tic = perf_counter()
            value = decode(i, blobs[i])
            times.append(perf_counter()-tic)
            if key not in ("compact", "standard") and memoryview(value).tobytes() != x[i].tobytes():
                raise ValueError("codec roundtrip mismatch")
        report[key] = dict(bytes=sum(map(len, blobs)), encodeMs=1000*(end-begin),
                           firstMs=1000*(first-end), randomP95Ms=1000*quantiles(
                               times, n=100, method="inclusive")[94])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s2")
    parser.add_argument("digest")
    args = parser.parse_args()
    with open_study(args.s2, args.digest) as study:
        print(json.dumps(compare(study)))
