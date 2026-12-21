"""P1-W only. Preserve seat order, FP32 payoffs and FP64 scan arithmetic."""

from copy import copy
from hashlib import sha256
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORKER = HERE.parents[1] / "cuda/worker"
WIDE = HERE / "wide.cu"
IMAGE = HERE.parents[1] / "target/p1-wide-build/wide.ptx"
LIMIT = 1024


def identity(base, ptx):
    h = sha256((base + "/paired-wide/" + ptx).encode())
    h.update(Path(__file__).read_bytes())
    h.update(WIDE.read_bytes())
    return h.hexdigest()


def pack(widths, ranks):
    import numpy as np

    if min(widths) < 1 or max(widths) > LIMIT or len(widths) != 2:
        raise ValueError("unsupported physical width, no alternate backend")
    result = copy(ranks)
    result.lookup = []
    for seat, h in enumerate(widths):
        v = widths[1 - seat]
        ids, segments, queries = ranks.lookup[seat]
        stride = 3 * v + 53
        idx = np.frombuffer(ids, "<u4").reshape(1176, stride)
        lists = np.frombuffer(segments, "<u4").reshape(1176, 53, 2)
        coords = np.frombuffer(queries, "<u4").reshape(1176, h, 6)
        if (
            idx.max() >= v
            or coords.max() >= stride
            or np.max(lists.astype("<u8").sum(axis=2)) >= stride
        ):
            raise ValueError("incorrect rank coordinates")
        # Direction is the high bit-plane in each of three integral coordinates.
        lookup = (coords[:, :, :3] | (coords[:, :, 3:] << 16)).transpose(0, 2, 1)
        result.lookup.append([idx.astype("<u2").tobytes(), segments, lookup.tobytes()])
    return result


def install(image):
    import training

    class Packed(training.Engine):
        def __init__(self, g, ranks, monitor, d, dcfr=False):
            if not dcfr:
                raise ValueError("only DCFR is covered")
            super().__init__(g, pack(g.widths, ranks), monitor, d, dcfr=True)
            self.fused = d.function(d.module_data(image), "showdown")

        def showdown_scratch(self, width):
            # Per-block shared arrays replace the global two-direction scratch.
            return None

        def showdown_jobs(self, *args, **kwargs):
            return super().showdown_jobs(
                *args, **kwargs, backend="showdown", candidate=self.fused
            )

    training.Engine = Packed


def main():
    sys.path.insert(0, str(WORKER))
    import worker

    if sys.argv[1] == "solve":
        blob = IMAGE.read_bytes()
        ptx = sha256(blob).hexdigest()
        if ptx != os.environ["P1_WIDE_DIGEST"]:
            raise ValueError("PTX differs from differential")
        base = worker.build_hash()
        worker.build_hash = lambda: identity(base, ptx)
        install(blob)
    return worker.main()


if __name__ == "__main__":
    sys.exit(main())
