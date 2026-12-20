"""Opt-in worker measurements. No extra training sync, warm-up or hidden runs.

Each submit's stop event immediately precedes the existing stream barrier.
CUDA intervals, host API calls and host sync waits overlap. The wall-time
ledger charges only the enclosing _advance interval, once.
"""

from collections import Counter
import ctypes as C
import json
from time import perf_counter as now

import audit
import driver
from driver import F, P, U, call
import game
import monitor
import training


class Events:
    def __init__(self):
        self.pair = (P(), P())
        for event in self.pair:
            call("cuEventCreate", [C.POINTER(P), U], C.byref(event), 0)

    def stamp(self, which, stream):
        call("cuEventRecord", [P, P], self.pair[which], stream)

    def duration(self):
        ms = F()
        call("cuEventElapsedTime", [C.POINTER(F), P, P], C.byref(ms), *self.pair)
        return ms.value / 1000

    def close(self):
        for event in self.pair:
            call("cuEventDestroy_v2", [P], event)


class Timeline:
    def __init__(self):
        self.start = now()
        self.elapsed = Counter()
        self.calls = Counter()
        self.frames = []
        self.eval = []
        self.train = None
        self.evaluating = False
        self.after_run = None
        self.clocks = []
        self.schedule = {}
        self.advancing = False
        self.install()

    def elapsed_wrapper(self, obj, attr, key):
        original = getattr(obj, attr)

        def measure(*args, **kwargs):
            start = now()
            if key == "training":
                self.advancing = True
            try:
                return original(*args, **kwargs)
            finally:
                if key == "training":
                    self.advancing = False
                self.elapsed[key] += now() - start
                self.calls[key] += 1

        setattr(obj, attr, measure)

    def tracked_call(self, name, sig, *args):
        key = None
        if name == "cuMemcpyHtoD_v2":
            key = "upload"
        elif name == "cuMemcpyDtoH_v2":
            key = (
                "eval_read"
                if self.evaluating
                else "counter_read"
                if self.advancing
                else "read"
            )
        elif name == "cuGraphLaunch":
            key = "submit"
        elif name == "cuStreamSynchronize" and self.train is not None:
            key = "wait"
            self.events.stamp(1, self.train)
        elif name == "cuLaunchKernel" and self.evaluating:
            key = "eval_launch"
        if not key:
            return call(name, sig, *args)
        t = now()
        call(name, sig, *args)
        self.elapsed[key] += now() - t
        self.calls[key] += 1

    def install(self):
        solver = training.Solver
        stream = driver.ScheduledStream
        init, close, submit = stream.__init__, stream.close, stream.submit
        evaluate, run, cleanup = solver.evaluate, solver.run, solver.close
        sample = monitor.Watch.sample

        def make(obj):
            init(obj)
            self.events = Events()

        def destroy(obj):
            try:
                self.events.close()
            finally:
                close(obj)

        def replay(obj, sequence, count, chunk):
            self.train = obj.stream
            wait = self.elapsed["wait"]
            dispatch = self.elapsed["submit"]
            t = now()
            self.events.stamp(0, obj.stream)
            try:
                submit(obj, sequence, count, chunk)
            finally:
                self.train = None
            seconds = self.events.duration()
            self.frames.append(
                (
                    t - self.start,
                    count,
                    now() - t,
                    seconds,
                    self.elapsed["submit"] - dispatch,
                    self.elapsed["wait"] - wait,
                )
            )

        def assess(obj):
            self.evaluating = True
            t = now()
            launches = self.calls["eval_launch"]
            self.events.stamp(0, None)
            try:
                row = evaluate(obj)
                # The final root pull is synchronous. This waits for its marker only.
                self.events.stamp(1, None)
                call("cuEventSynchronize", [P], self.events.pair[1])
                self.eval.append(
                    (
                        t - self.start,
                        obj.rounds,
                        now() - t,
                        self.events.duration(),
                        self.calls["eval_launch"] - launches,
                    )
                )
                return row
            finally:
                self.evaluating = False

        def advance(obj, until):
            record = run(obj, until)
            self.after_run = now()
            return record

        def finish(obj):
            if self.after_run is not None:
                self.elapsed["export"] = now() - self.after_run
            self.schedule.update(
                nodes_per_round=len(obj.train),
                graph_launches=obj.stream.host_submits,
                capture_ms=obj.stream.capture_ms,
                instantiate_ms=obj.stream.instantiate_ms,
            )
            cleanup(obj)

        def watch(obj):
            sample(obj)
            if obj.owned and len(obj.rows) % 8 == 0:
                rates = (U * 2)()
                sm, mem, power = U(), U(), U()
                lib, gpu = obj.lib, obj.gpu
                ok = (
                    lib.nvmlDeviceGetUtilizationRates(gpu, C.byref(rates)) == 0
                    and lib.nvmlDeviceGetClockInfo(gpu, 1, C.byref(sm)) == 0
                    and lib.nvmlDeviceGetClockInfo(gpu, 2, C.byref(mem)) == 0
                )
                watts = lib.nvmlDeviceGetPowerUsage(gpu, C.byref(power))
                if ok:
                    self.clocks.append(
                        (
                            now() - self.start,
                            rates[0],
                            rates[1],
                            sm.value,
                            mem.value,
                            power.value / 1000 if not watts else None,
                        )
                    )

        driver.call = training.call = self.tracked_call
        monitor.Watch.sample = watch
        stream.__init__, stream.close, stream.submit = make, destroy, replay
        solver.evaluate, solver.run, solver.close = assess, advance, finish
        for obj, attr, label in [
            (game.Game, "__init__", "input"),
            (game.Tree, "__init__", "tree"),
            (game.Tree, "layouts", "layouts"),
            (audit.Ranks, "__init__", "ranks"),
            (training.Engine, "__init__", "engine"),
            (solver, "__init__", "solver"),
            (solver, "_advance", "training"),
            (solver, "evaluate", "evaluation"),
            (monitor.Watch, "arm", "arm"),
            (audit, "verify", "validation"),
        ]:
            self.elapsed_wrapper(obj, attr, label)

    def write(self, path):
        result = dict(
            seconds=self.elapsed,
            calls=self.calls,
            graph=self.schedule,
            frames=self.frames,
            frameColumns="start_s rounds host_s stream_s launch_s sync_s",
            evaluation=self.eval,
            evalColumns="start_s rounds host_s stream_s kernels",
            nvml=self.clocks,
            nvmlColumns="start_s gpu_pct memory_busy_pct sm_mhz mem_mhz power_w",
        )
        with path.open("x", encoding="utf-8") as f:
            json.dump(result, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
