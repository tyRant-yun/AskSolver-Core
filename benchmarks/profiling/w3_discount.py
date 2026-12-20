"""Experimental alternating DCFR(1.5, 0, 3) for an isolated worker.

With t the iteration count, replace the old average's ((t-1)/t)^2
multiplier by ((t-1)/t)^3. The new term, signed regrets, update order and
FP32 bank layout come unchanged from the bundled DCFR(1.5, 0, 2) image.
"""

from hashlib import sha256
from pathlib import Path
import sys

WORKER = Path(__file__).resolve().parents[2] / "cuda" / "worker"
if str(WORKER) not in sys.path:
    sys.path.insert(0, str(WORKER))

from discount import image as _baseline_image  # noqa: E402
from game import check  # noqa: E402


ALGORITHM = "alternating-dcfr-1.5-0-3-f32/1"
# Digests are of discount.image output, after its universal-newline decode.
UPDATES = {
    "packed": ("update_cfr_plus", "20b8ac76911457c8810f677c26328149463a62605e4b6be85e1435221009e36a"),
    "resident-river-cfr-plus": (
        "update_cfr_plus_counter", "c443d3fe4081bee3dbfaff318dbcee3a456b6e1b42a73bcfd01691670afb4f04",
    ),
}
DIV = b"div.rn.f32 %f14,%f14,%f0;"
SQUARE = b"mul.rn.f32 %f14,%f14,%f14;"
BASE = DIV + b"\n " + SQUARE
CUBIC = DIV + b"\n mov.f32 %f16,%f14;\n " + SQUARE + b"\n mul.rn.f32 %f14,%f14,%f16;"


def image(path):
    """Match discount.image(path): return PTX bytes for the named kernel file."""
    code = _baseline_image(path)
    if path.stem not in UPDATES:
        return code

    name, expected = UPDATES[path.stem]
    check(sha256(code).hexdigest() == expected, f"unrecognized DCFR image: {path.name}")
    entry = f".visible .entry {name}(".encode("ascii")
    check(code.count(entry) == code.count(BASE) == 1, f"unexpected update count: {path.name}")
    head, marker, body = code.partition(entry)
    update, next_entry, tail = body.partition(b".visible .entry ")
    check(update.count(BASE) == 1 and b".reg .f32 %f<18>;" in update
          and b"%f16" not in update, f"unexpected update instructions: {path.name}")
    return head + marker + update.replace(BASE, CUBIC, 1) + next_entry + tail
