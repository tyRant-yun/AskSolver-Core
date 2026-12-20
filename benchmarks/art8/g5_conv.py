"""ART8 G5. Change only the retention of nonnegative regrets.

For completed round t use p(t)/(1+p(t)), p(t)=t*(1+t/16). This
interpolates between linear and quadratic powers without log or exp.
Compared with G4's t**1.5, p is smaller for integer rounds 2..222
and larger from 223 on: forget early positive regrets faster, then
give recent impulses less influence relative to accumulated regrets.
This is a hypothesis about stability, not a convergence guarantee.
"""
import g4_schedule
from w3_discount import UPDATES

SCHEDULE = "alternating-dcfr-tplust2div16-0-t8-over-tplus256pow4"
ALGORITHM = SCHEDULE + "-f32-packed-e6m9-weyl/1"

_SQRT = b"sqrt.rn.f32 %f12,%f0;"
_POWER = b"""mul.rn.f32 %f12,%f0,0f3d800000;
 add.rn.f32 %f12,%f12,0f3f800000;"""


def image(path):
    """Keep the following multiplication by t and the G4 sign selection."""
    code = g4_schedule.image(path)
    if path.stem not in UPDATES:
        return code
    expected = _SQRT + b"\n mul.rn.f32 %f12,%f12,%f0;"
    if code.count(expected) != 1 or code.count(_SQRT) != 1:
        raise ValueError(f"unexpected G4 positive regret update: {path.name}")
    return code.replace(_SQRT, _POWER, 1)


def cuda():
    """Fused updates compute the same numerator before discounting."""
    return g4_schedule.cuda() + """
#define G5_CONV 1
__device__ __forceinline__ float regret_power(float t) {
    return __fmul_rn(__fadd_rn(__fmul_rn(t, 0.0625f), 1.0f), t);
}
"""
