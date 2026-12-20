"""ART8 G2 candidate. Change only G1's average strategy weight to t**4."""
from state import image as _g1_image
from w3_discount import BASE, CUBIC, SQUARE, UPDATES

SCHEDULE = "alternating-dcfr-1.5-0-4"
ALGORITHM = SCHEDULE + "-f32-packed-e6m9-weyl/1"

# Square (t-1)/t twice. This also clears the previous average at t=1.
_QUARTIC = BASE + b"\n " + SQUARE


def image(path):
    """Return G1 PTX with the same discount on the flop and packed streets."""
    code = _g1_image(path)
    if path.stem not in UPDATES:
        return code
    if code.count(CUBIC) != 1:
        raise ValueError(f"unexpected G1 average update: {path.name}")
    return code.replace(CUBIC, _QUARTIC, 1)
