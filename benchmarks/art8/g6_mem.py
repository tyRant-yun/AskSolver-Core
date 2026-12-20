"""ART8 G6: cache the exact FP32 G4 discount pair for every training round."""
from ctypes import c_float
from functools import lru_cache
from hashlib import sha256
from math import sqrt
from struct import pack

from fixture import replace_once, require

ROUNDS = 1600


def _f(x):
    return c_float(x).value


@lru_cache(maxsize=1)
def table():
    # Entry zero is the existing uint32 tick followed by alignment padding.
    # Preserve every FP32 operation boundary of G4's adjustment and DCFR.
    data = bytearray(8)
    for t in range(1, ROUNDS + 1):
        power = _f(_f(sqrt(t)) * t)
        positive = _f(power / _f(power + 1))
        factor = _f(1 - _f(256 / _f(t * (t + 255))))
        ratio = _f(_f((t - 1) / t) * factor)
        square = _f(ratio * ratio)
        data.extend(pack("<ff", positive, _f(square * square)))
    return bytes(data)


def layout(g, t, row):
    extra = len(table()) - 4  # Replaces d.zeros(1).
    t.estimate += extra
    t.workspace += extra
    row.update(discount_extra_bytes=extra, discount_sha256=sha256(table()).hexdigest())


def bind(names):
    names["discount_table"] = table


def adapt(src):
    # Engine.upload uses the budgeted driver, recording both owned and H2D.
    return replace_once(src,
        ("self.ctr = d.zeros(1)", "self.ctr = e.upload(discount_table())"),
        ("limit = round_limit(self.delay, self.e.dcfr)",
         f"limit = min({ROUNDS}, round_limit(self.delay, self.e.dcfr))"))


def update(src):
    import g4_schedule
    require(g4_schedule.cuda() in src and "#define G5_CONV" not in src,
            "discount cache requires the G4 schedule")
    return replace_once(src, ("""    const float t = __uint2float_rn(ti);
#ifdef G5_CONV
    float power = regret_power(t);
#else
    float power = __fmul_rn(__fsqrt_rn(t), t);
#endif
    float pos = __fdiv_rn(power, __fadd_rn(power, 1.0f));
    float neg = 0.5f;
    float ratio = adjust_average(t, __fdiv_rn(__fsub_rn(t, 1.0f), t));
    float square = __fmul_rn(ratio, ratio);
    float discount = __fmul_rn(square, square);""",
        """    const float2 pair = reinterpret_cast<const float2 *>(counter)[ti];
    const float pos = pair.x, neg = 0.5f, discount = pair.y;"""))
