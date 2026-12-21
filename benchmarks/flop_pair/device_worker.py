"""Isolated event, CUPTI or DRAM instrumentation for the unchanged P1 worker."""

from contextlib import nullcontext
import ctypes as C
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROF = HERE.parent / "profiling"
MODES = {"events": 64, "kernels": 12, "dram": 12}


def identity(base, mode):
    h = sha256((base + "/P1/probe/" + mode).encode())
    for path in (
        Path(__file__),
        PROF / "timing.py",
        PROF / "activity.py",
        PROF / "activity.cpp",
        PROF / "bandwidth.cpp",
    ):
        h.update(path.read_bytes())
    return h.hexdigest()


def counter(path):
    """Observe device-wide DRAM bytes. Never create a solver in this process."""
    sys.path.insert(0, str(PROF))
    from activity import TOOLS, BIN

    if path.exists():
        raise FileExistsError(path)
    drv = C.WinDLL("nvcuda.dll")
    if drv.cuInit(0):
        raise RuntimeError("CUDA driver initialization for PM sampling")
    with os.add_dll_directory(str(BIN)):
        lib = C.WinDLL(str(TOOLS / "bandwidth.dll"))
    lib.pm_stop.argtypes = [C.c_wchar_p]
    for name in ("pm_setup", "pm_start", "pm_error_line", "pm_close"):
        getattr(lib, name).argtypes = []

    def call(name, *args):
        err = getattr(lib, name)(*args)
        if err:
            raise RuntimeError(f"CUPTI {name}: {err} at {lib.pm_error_line()}")

    call("pm_setup")
    try:
        call("pm_start")
        try:
            print("sampling", flush=True)
            if sys.stdin.readline().strip() != "stop":
                raise RuntimeError("counter interrupted")
        finally:
            call("pm_stop", str(path))
    finally:
        call("pm_close")


def install_pm(training, path):
    # The 8 MiB CUPTI hardware buffer counts as nonlocal memory on WDDM.
    # Run it in its own process. Do not change the worker's memory baseline.
    original = training.Solver._advance

    def sample(solver, until):
        if solver.rounds or path.exists() or until != MODES["dram"]:
            raise ValueError("one uninterrupted sample required")
        args = [sys.executable, "-B", __file__, "counter", str(path)]
        with subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as p:
            if p.stdout.readline().strip() != "sampling":
                raise RuntimeError("PM sampling did not start")
            try:
                return original(solver, until)
            finally:
                p.communicate("stop\n")
                if p.returncode:
                    raise RuntimeError(f"CUPTI PM sampling failed ({p.returncode})")

    training.Solver._advance = sample


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "counter":
        return counter(Path(sys.argv[2]))
    sys.path[:0] = [str(HERE.parents[1] / "cuda/worker"), str(PROF)]
    import worker

    if sys.argv[1] != "solve":
        return worker.main()
    import training
    from timing import Timeline

    folder = Path(sys.argv[3]).parent
    mode = folder.name
    if mode not in MODES:
        raise ValueError("unknown diagnostic")
    base = worker.build_hash()
    worker.build_hash = lambda: identity(base, mode)
    report = Timeline()
    trace = nullcontext()
    if mode == "kernels":
        from activity import Trace

        trace = Trace(folder)
    elif mode == "dram":
        install_pm(training, folder / "dram.csv")
    try:
        with trace:
            return worker.main()
    finally:
        report.write(folder / "timeline.json")


if __name__ == "__main__":
    sys.exit(main())
