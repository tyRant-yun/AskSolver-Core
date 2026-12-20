"""Isolated alternating DCFR(1.5, 0, 4) PTX image.

Square the existing ((t-1)/t)^2 factor. The resulting recurrence gives
the contribution from iteration i at iteration t a weight of (i/t)^4.
"""

from w3_discount import BASE, CUBIC, SQUARE, UPDATES, WORKER, image as _cubic_image
from game import check


ALGORITHM = "alternating-dcfr-1.5-0-4-f32/1"
QUARTIC = BASE + b"\n " + SQUARE


def image(path):
    """Return bytes using W3's pinned baseline and update-site validation."""
    code = _cubic_image(path)
    if path.stem not in UPDATES:
        return code

    kernel, _ = UPDATES[path.stem]
    entry = f".visible .entry {kernel}(".encode("ascii")
    check(code.count(entry) == code.count(CUBIC) == 1, f"unexpected update count: {path.name}")
    head, marker, body = code.partition(entry)
    update, next_entry, tail = body.partition(b".visible .entry ")
    check(update.count(CUBIC) == 1, f"unexpected update scope: {path.name}")
    return head + marker + update.replace(CUBIC, QUARTIC, 1) + next_entry + tail
