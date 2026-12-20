"""ART8 experiment: alternating DCFR(1.5, -1, 4) on all three streets."""
from g2_dcfr import image as _g2_image
from w3_discount import UPDATES

SCHEDULE = "alternating-dcfr-1.5-neg1-4"
ALGORITHM = SCHEDULE + "-f32-packed-e6m9-weyl/1"

# At the end of round t, store negative regret times t^-1/(1+t^-1)
# for the next round. Compute 1/(1+t) once outside the action loop.
_POSITIVE = b"div.rn.f32 %f12,%f12,%f13;"
_BOTH = _POSITIVE + b"""
 add.rn.f32 %f16,%f0,0f3f800000;
 div.rn.f32 %f16,0f3f800000,%f16;"""
_SELECT = b"selp.f32 %f15,%f12,0f3f000000,%nonneg;"


def image(path):
    """Keep G2's positive discount, quartic average and state format."""
    code = _g2_image(path)
    if path.stem not in UPDATES:
        return code
    if code.count(_POSITIVE) != 1 or code.count(_SELECT) != 1 or b"%f16" in code:
        raise ValueError(f"unexpected G2 regret update: {path.name}")
    return code.replace(_POSITIVE, _BOTH, 1).replace(
        _SELECT, b"selp.f32 %f15,%f12,%f16,%nonneg;", 1)
