"""ART8 G4. Keep G2 signed regrets, change average weights to t^8/(t+256)^4.

The local exponent d log(w) / d log(t) falls smoothly from 8 to 4,
crossing 6 at a fixed 256 rounds, independently of the board and stop.
At round t multiply the old accumulator by w(t-1)/w(t) before adding
the current reach-weighted policy. Factor its fourth root to avoid
large powers: ((t-1)/t) * (1 - 256/(t*(t+255))).
"""
from g2_dcfr import image as _g2_image
from w3_discount import BASE, DIV, SQUARE, UPDATES

SCHEDULE = "alternating-dcfr-1.5-0-t8-over-tplus256pow4"
ALGORITHM = SCHEDULE + "-f32-packed-e6m9-weyl/1"

_QUARTIC = BASE + b"\n " + SQUARE
_DYNAMIC = DIV + b"""
 add.rn.f32 %f16,%f0,0f437f0000;
 mul.rn.f32 %f16,%f0,%f16;
 div.rn.f32 %f16,0f43800000,%f16;
 sub.rn.f32 %f16,0f3f800000,%f16;
 mul.rn.f32 %f14,%f14,%f16;
 """ + SQUARE + b"\n " + SQUARE


def image(path):
    """Apply the same adjustment to the flop and packed street updates."""
    code = _g2_image(path)
    if path.stem not in UPDATES:
        return code
    if code.count(_QUARTIC) != 1 or b"%f16" in code:
        raise ValueError(f"unexpected G2 average update: {path.name}")
    return code.replace(_QUARTIC, _DYNAMIC, 1)


def cuda():
    """Fused update supplies (t-1)/t and squares the result twice."""
    return """
__device__ __forceinline__ float adjust_average(float t, float ratio) {
    float denom = __fmul_rn(t, __fadd_rn(t, 255.0f));
    float factor = __fsub_rn(1.0f, __fdiv_rn(256.0f, denom));
    return __fmul_rn(ratio, factor);
}
"""
