"""ART8 G3: register-local FP64 prefixes and one blocker list per thread."""
from pathlib import Path


def source(src):
    """Replace only the G2 scan, keeping the payout and low-mass retry intact."""
    begin = "        // Warp 0 scans"
    end = "        __syncthreads();\n\n        unsigned retry"
    if src.count(begin) != 1 or src.count(end) != 1:
        raise ValueError("unexpected ART8 river scan boundaries")
    scan = Path(__file__).with_suffix(".cu").read_text("ascii")
    return src[:src.index(begin)] + scan + src[src.index(end):]
