"""ART8 only. Two signed E6M9 packed banks, FP32 arithmetic and flop trunk.

For a 15-bit magnitude m, decode as f32_bits(0x30800000 + (m << 14))
minus 2**-30. Bit 15 holds the sign. Adding this exact bias before packing
gives a zero code and a 2**-39 grid near zero, without a denormal branch.
The top bin ends just below 2**34. Out-of-range writes trap, never wrap.

At each store use a deterministic fractional rounding threshold from a
14-bit Weyl sequence. Each odd stride visits all thresholds once per 16384
rounds. This reduces persistent rounding drift for steady updates. It is
not an independence or convergence guarantee. Equal inputs on suit-related
hands must stay equal, so offsets depend only on arity and action index.
"""
from array import array
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys

PROFILE = Path(__file__).resolve().parents[1] / "profiling"
if str(PROFILE) not in sys.path:
    sys.path.insert(0, str(PROFILE))

import w3_discount  # noqa: E402

ALGORITHM = "alternating-dcfr-1.5-0-3-f32-packed-e6m9-weyl/1"
PACKED_SHA256 = "e0dabcc067197fd9e545bef451cbc15e467e2f3200ec5d2426747c257c63f913"
BIAS = 0x30800000
REGRET_STEP = 6787
AVERAGE_STEP = 10127
ARITY_STEP = 3571
ACTION_STEP = 6257


def words(n):
    """Driver.zeros takes a positive count of 32-bit words, per bank."""
    if type(n) is not int or n < 0:
        raise ValueError("invalid packed cell count")
    return max(1, (n + 1) // 2)


@lru_cache(maxsize=1)
def _table():
    # Compute the inverse directly from exponent and mantissa for CPU replay.
    positive = [(1 + (m & 511) / 512) * 2.0 ** ((m >> 9) - 30) - 2.0**-30
                for m in range(32768)]
    return array("f", positive + [-v for v in positive])


def decode(raw, n):
    """Decode a little-endian packed bank or chunk, ignoring word padding."""
    if len(raw) not in (words(n) * 4, 2 * n):
        raise ValueError("wrong packed byte count")
    table = _table()
    try:
        import numpy as np
    except ImportError:
        codes = array("H")
        codes.frombytes(raw[:2 * n])
        if sys.byteorder != "little":
            codes.byteswap()
        return array("f", (table[i] for i in codes))
    codes = np.frombuffer(raw, dtype="<u2", count=n)
    out = array("f")
    out.frombytes(memoryview(np.frombuffer(table, dtype=np.float32)[codes]).cast("B"))
    return out


def _load(dst, address):
    return f"""ld.global.u16 %code,[%{address}];
 and.b32 %signbit,%code,32768;
 shl.b32 %signbit,%signbit,16;
 and.b32 %code,%code,32767;
 mad.lo.u32 %code,%code,16384,{BIAS};
 sub.rn.f32 %{dst},%code,0f{BIAS:08x};
 or.b32 %{dst},%{dst},%signbit;"""


def _store(src, address, step):
    return f"""mad.lo.u32 %noise,%ti,{step},%phase;
 and.b32 %noise,%noise,16383;
 mov.b32 %code,%{src};
 shr.u32 %signbit,%code,16;
 and.b32 %signbit,%signbit,32768;
 abs.f32 %mag,%{src};
 add.rn.f32 %mag,%mag,0f{BIAS:08x};
 mov.b32 %code,%mag;
 add.u32 %code,%code,%noise;
 sub.u32 %code,%code,{BIAS};
 setp.ge.u32 %overflow,%code,0x20000000;
 @%overflow trap;
 shr.u32 %code,%code,14;
 or.b32 %code,%code,%signbit;
 st.global.u16 [%{address}],%code;"""


def image(path):
    """Derive just packed.ptx from the frozen W4 image. Keep its launch ABI."""
    base = w3_discount.image(path)
    if path.stem != "packed":
        return base
    if sha256(base).hexdigest() != PACKED_SHA256:
        raise ValueError("unrecognized W4 packed image")
    code = base.decode("ascii")

    def edit(old, new, count=1):
        nonlocal code
        if code.count(old) != count:
            raise ValueError("unexpected packed instructions: " + old)
        code = code.replace(old, new)

    # Preserve the mapper, inverse, reach, value and descriptor byte strides.
    edit(".reg .b16 %bits;", ".reg .b32 %code,%signbit;", 5)
    for expr, count in (("%d7, %r10, ", 2), ("%d12, %r15, ", 2),
                        ("%off,%idx,", 5), ("%d16,%r16,", 1)):
        op = "mul.wide.u32 " + expr
        edit(op + "4;", op + "2;", count)

    # Both policy passes and the frozen row in the update use E6M9.
    for dst, address, count in (("f1", "d8", 1), ("f4", "d13", 1),
                                ("one_action", "ptr", 3), ("f5", "d17", 1),
                                ("f7", "d19", 1)):
        space = " " if dst in ("f1", "f4") else ""
        edit(f"ld.global.f32 %{dst},{space}[%{address}];", _load(dst, address), count)

    # Remove the legacy hybrid average addressing, including its split offset.
    for dst, address, idx, count in (("f1", "d8", "r10", 1), ("f4", "d13", "r15", 1),
                                     ("one_action", "ptr", "idx", 2), ("f6", "d18", "r16", 1)):
        edit(f"""ld.param.u32 %cut,[split];
 setp.lt.u32 %short,%{idx},%cut;
 min.u32 %addr,%{idx},%cut;
 mul.wide.u32 %tmp,%addr,2;
 sub.u64 %mp,%{address},%tmp;
 @%short ld.global.u16 %bits,[%mp];
 @%short cvt.f32.f16 %{dst},%bits;
 @!%short ld.global.f32 %{dst},[%mp];""", _load(dst, address), count)

    edit(".reg .f32 %f<18>;", """.reg .f32 %f<18>,%mag;
 .reg .u32 %phase,%noise;
 .reg .pred %overflow;""")
    edit("""st.global.f32 [%d17],%f10;
 @%short cvt.rn.f16.f32 %bits,%f11;
 @%short st.global.u16 [%mp],%bits;
 @!%short st.global.f32 [%mp],%f11;""",
         f"""mul.lo.u32 %phase,%r8,{ARITY_STEP};
 mad.lo.u32 %phase,%r12,{ACTION_STEP},%phase;
 {_store("f10", "d17", REGRET_STEP)}
 {_store("f11", "d18", AVERAGE_STEP)}""")
    return code.encode("ascii")
