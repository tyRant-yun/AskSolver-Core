"""Lossless planes and positive-support river simplex codes."""
from ctypes import c_int, c_uint64, c_void_p
import struct

import numpy as np
try:
    import zstandard as zstd
except ImportError:
    zstd = None

from .stream_eval import _library
from .store import _check

EV_STEP = .00196
EQ_STEP = .000196
# (step, maximum error) for EV, equity and action EV. Old physical
# archives use the same steps regardless of mode. Binary steps leave
# headroom for FP32 rounding of large payoffs in new Standard archives.
LEGACY_CORRECTIONS = ((EV_STEP, .001), (EQ_STEP, .0001), (EV_STEP, .001))
STANDARD_CORRECTIONS = ((2**-11, .0005), (2**-16, .00001), (2**-11, .0005))


def shuffle(a):
    return np.ascontiguousarray(a).view('u1').reshape(-1, a.dtype.itemsize).T.tobytes()


def unshuffle(data, dtype):
    d = np.dtype(dtype)
    return np.frombuffer(data, 'u1').reshape(d.itemsize, -1).T.copy().view(d).ravel()


class PolicyCodecContext:
    """Card geometry only, independent of replay's reach/value arrays."""
    def __init__(self, game):
        self.game = game
        self.hands = np.array([*game.masks[0], *game.masks[1]], dtype="<u8")
        self.flop = sum(1 << k for k in game.board)


def policy(replay, group, river, nodes, values, mode, data=None):
    _check(values.dtype == "<f4" and values.ndim == 1 and values.flags.c_contiguous
           and values.flags.writeable and nodes.dtype == "<i4" and nodes.ndim == 2
           and nodes.shape[1] == 8 and nodes.flags.c_contiguous and
           len(values) < (1 << 28), "unsupported policy buffer")
    turn = replay.game.cards[group-1]
    card = [r for r in replay.game.cards if r != turn][river-1]
    dead = replay.flop | (1 << turn) | (1 << card)
    errors = np.zeros(2)
    read = data is not None
    buf = np.frombuffer(data, 'u1') if read else np.empty(values.nbytes*2 + 64, 'u1')
    fn = _library().policy_codec
    fn.argtypes = [c_int]*7 + [c_void_p]*2 + [c_uint64] + [c_void_p]*3
    encoding = int(mode == "standard")
    if mode == "compact-v2":
        # Deterministic order for equal-strength hands. No inference of
        # strategic symmetry: only identical coded bytes can be shared.
        flop = replay.game.board
        order = sorted(range(4), key=lambda s: (
            tuple(c//4 for c in flop if c%4 == s), s != turn%4, s != card%4, s))
        encoding = 2 | sum(order.index(s) << (2+2*s) for s in range(4))
    n = fn(*replay.game.widths, len(nodes), len(values), encoding,
           int(read), len(buf), nodes.ctypes.data, replay.hands.ctypes.data, dead,
           values.ctypes.data, buf.ctypes.data, errors.ctypes.data)
    _check(n > 0 and errors[0] <= .0001 and errors[1] <= .000001,
           "invalid policy code or precision exceeds limit")
    return (None if read else buf[:n].tobytes()), errors


def corrections(ref, actual, unit, limit):
    # Delta codes are monotone positions plus signed multiples of the unit.
    # Keep the exact NumPy FP32 operations and rounding, but recycle the
    # correction scratch instead of allocating one full array per ufunc.
    delta = np.subtract(ref, actual)
    np.divide(delta, unit, out=delta)
    np.rint(delta, out=delta)
    indices = np.flatnonzero(delta)
    changes = delta.flat[indices]
    _check(np.all(np.abs(changes) < 2**31), "correction overflow")
    # Encode before scaling: the wire stores signed integer multiples.
    encoded = changes.astype("<i4")
    np.multiply(changes, unit, out=changes)
    if actual.flags.c_contiguous:
        actual.reshape(-1)[indices] += changes
    else:
        actual.flat[indices] += changes
    np.subtract(ref, actual, out=delta)
    np.abs(delta, out=delta)
    error = float(np.max(delta, initial=0))
    _check(error <= limit, "value precision exceeds limit")
    distance = np.empty(len(indices), "<u4")
    if len(indices):
        distance[0] = indices[0]
        np.subtract(indices[1:], indices[:-1], out=distance[1:], casting="unsafe")
    return (struct.pack("<I", len(indices)) + shuffle(distance) +
            shuffle(encoded)), error

def restore(data, target, unit):
    _check(len(data) >= 4, "missing correction count")
    n, = struct.unpack_from("<I", data)
    _check(n <= target.size and len(data) >= 4 + 8*n, "invalid correction count")
    if n:
        pos = unshuffle(data[4:4+4*n], "<u4").cumsum(dtype=np.int64)
        _check(pos[-1] < target.size and np.all(np.diff(pos) > 0), "bad correction offsets")
        target.flat[pos] += unshuffle(data[4+4*n:4+8*n], "<i4").astype("<f4") * unit
    return data[4+8*n:]


def pack(data, *, level=5):
    if zstd is None:
        from .system_zstd import compress
        return compress(data, level=level)
    return zstd.ZstdCompressor(level=level).compress(data)


def unpack(data, limit):
    if zstd is None:
        from .system_zstd import decompress
        return decompress(data, limit)
    try:
        size = zstd.frame_content_size(data)
        _check(0 <= size <= limit, "oversize frame")
        result = zstd.ZstdDecompressor().decompress(data, max_output_size=limit,
                                                    allow_extra_data=False)
        _check(len(result) == size, "frame length mismatch")
        return result
    except zstd.ZstdError as exc:
        raise ValueError("invalid frame") from exc
