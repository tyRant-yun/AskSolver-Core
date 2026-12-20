"""Isolated V-01 worker. Never change the installed training backend."""
from pathlib import Path
from hashlib import sha256
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "cuda/worker"))
import worker


def run():
    if sys.argv[1] != "solve":
        return worker.main()
    import training
    from timing import Timeline
    from check_showdown import kernel_images, ENTRY, WORKER

    mode = os.environ["V01_BACKEND"]
    image = kernel_images(WORKER / "kernels")
    if mode not in ("tile","showdown") or sha256(image).hexdigest() != os.environ["V01_SHA"]:
        raise ValueError("unverified candidate")
    original = worker.build_hash
    worker.build_hash = lambda: sha256((original()+mode).encode()+Path(__file__).read_bytes()).hexdigest()

    class MeasuredEngine(training.Engine):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            # Load both modules in either process, retain the original scratch budget.
            self.fused = self.d.function(self.d.module_data(image), ENTRY)

        def showdown_jobs(self,*args,**kwargs):
            if mode == "showdown":
                kwargs.update(backend=mode,candidate=self.fused)
            return super().showdown_jobs(*args,**kwargs)

    training.Engine = MeasuredEngine
    timeline = Timeline()
    original_init = training.Solver.__init__

    def checked_init(solver, engine, *args, **kwargs):
        original_init(solver, engine, *args, **kwargs)
        entries = {}
        for label, fn in (("parallel", engine.parallel), ("gather", engine.gather),
                          ("showdown", engine.fused)):
            sizes = [job[2] for job in solver.train if job[0].value == fn.value]
            if sizes:
                entries[label] = [len(sizes), sum(sizes)]
        expected = {"showdown"} if mode == "showdown" else {"parallel", "gather"}
        if set(entries) != expected or len(set(map(tuple, entries.values()))) != 1:
            raise ValueError("wrong showdown graph")
        timeline.schedule["entries"] = entries

    training.Solver.__init__ = checked_init
    try:
        return worker.main()
    finally:
        timeline.write(Path(sys.argv[3]).parent / "timeline.json")


if __name__ == "__main__":
    sys.exit(run())
