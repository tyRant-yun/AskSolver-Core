"""Dedicated comparison of two fused variants. Tracing is diagnostic only."""
from contextlib import nullcontext
from hashlib import sha256
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "cuda/worker"))
import worker


def variant(mode, widths):
    """Only the two measured orientations benefit from the specialized code."""
    if mode not in ("base", "new", "trace", "trace-new"):
        raise ValueError("unknown mode")
    if mode in ("new", "trace-new") and tuple(widths) in ((671, 451), (451, 671)):
        return "new"
    return "base"


def main():
    if sys.argv[1] != "solve":
        return worker.main()
    import training
    from timing import Timeline
    from check_showdown import kernel_images, ENTRY, WORKER, check

    mode = os.environ["W2_MODE"]
    traced = mode in ("trace", "trace-new")
    images = {"base": kernel_images(WORKER / "kernels")}
    if mode != "trace":
        images["new"] = (HERE.parents[2] / "target/w2-build/showdown.ptx").read_bytes()
    for name, image in images.items():
        check(sha256(image).hexdigest() == os.environ["W2_SHA_" + name], "image changed")
    from game import Game, loads
    selected = variant(mode, Game(loads(Path(sys.argv[2]).read_bytes())).widths)
    original = worker.build_hash

    def identity():
        data = original().encode() + Path(__file__).read_bytes() + mode.encode()
        return sha256(data + images[selected]).hexdigest()

    worker.build_hash = identity

    class FusedEngine(training.Engine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.active = variant(mode, self.widths)
            check(self.active == selected, "unsupported W2 comparison width")
            self.functions = {k: self.d.function(self.d.module_data(v), ENTRY)
                              for k, v in images.items()}

        def showdown_jobs(self, *args, **kwargs):
            return super().showdown_jobs(*args, **kwargs, backend="showdown",
                                         candidate=self.functions[self.active])

    training.Engine = FusedEngine
    timeline = Timeline()
    init = training.Solver.__init__

    def checked_init(solver, engine, *args, **kwargs):
        init(solver, engine, *args, **kwargs)
        functions = dict(engine.functions, parallel=engine.parallel, gather=engine.gather)
        entries = {}
        for label, fn in functions.items():
            sizes = [job[2] for job in solver.train if job[0].value == fn.value]
            if sizes:
                entries[label] = [len(sizes), sum(sizes)]
        check(entries == {selected: [882, 889056]}, "unexpected wide graph")
        timeline.schedule["entries"] = entries

    training.Solver.__init__ = checked_init
    folder = Path(sys.argv[3]).parent
    trace = nullcontext()
    if traced:
        from activity import Trace
        trace = Trace(folder)
    try:
        with trace:
            return worker.main()
    finally:
        timeline.write(folder / "timeline.json")


if __name__ == "__main__":
    sys.exit(main())
