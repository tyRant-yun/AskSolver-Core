"""Windows process-local and non-local video memory, sampled throughout training."""

import ctypes as C
import gzip
import os
import threading
from pathlib import Path
from time import perf_counter_ns

from game import LIMIT, RESERVE, RUNTIME, check


def memory():
    k = C.WinDLL("kernel32")
    status = (C.c_uint64 * 8)()
    status[0] = 64
    check(k.GlobalMemoryStatusEx(C.byref(status)), "host stats")
    counters = (C.c_size_t * 10)()
    counters[0] = C.sizeof(counters)
    k.GetCurrentProcess.restype = C.c_void_p
    check(
        C.WinDLL("psapi").GetProcessMemoryInfo(
            C.c_void_p(k.GetCurrentProcess()), C.byref(counters), C.sizeof(counters)
        ),
        "peak host",
    )
    return dict(
        available=status[2],
        commit=status[4],
        worker_peak_ws=counters[1],
        peak_commit=counters[8],
    )


class Monitor:
    def __init__(self):
        self.lib = C.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvml.dll"))
        self.gpu = C.c_void_p()
        self.done = threading.Event()
        self.error = None
        check(
            self.lib.nvmlInit_v2() == 0
            and self.lib.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.gpu)) == 0,
            "NVML",
        )
        self.rows = []
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        try:
            while not self.done.wait(0.05):
                self.sample()
        except Exception as err:
            self.error = err

    def check(self):
        if self.error:
            raise self.error
        self.poll()

    def result(self):
        peak = max(r[1] for r in self.rows)
        return dict(
            open_free=self.rows[0][0],
            peak_used=peak,
            peak_increase=peak - self.rows[0][1],
            peak_temp=max(r[2] for r in self.rows),
            samples=len(self.rows),
            **memory(),
        )

    def close(self):
        self.done.set()
        self.thread.join()
        self.lib.nvmlShutdown()
        self.check()


class Item(C.Structure):
    _fields_ = [("name", C.c_wchar_p), ("status", C.c_uint32), ("value", C.c_int64)]


class Watch(Monitor):
    def __init__(self, poll):
        self.cap = LIMIT
        self.poll = poll
        self.p = C.WinDLL("pdh")
        self.query = C.c_void_p()
        check(not self.p.PdhOpenQueryW(None, 0, C.byref(self.query)), "PDH")
        self.keys = []
        for name in ("Local Usage", "Non Local Usage"):
            key = C.c_void_p()
            check(
                not self.p.PdhAddEnglishCounterW(
                    self.query, "\\GPU Process Memory(*)\\" + name, 0, C.byref(key)
                ),
                name,
            )
            self.keys.append(key)
        self.stats = []
        self.epoch = perf_counter_ns()
        self.elapsed_us = []
        self.owned = 0
        super().__init__()
        self.limit = min(LIMIT, self.rows[0][0] - RESERVE) - RUNTIME

    def counter(self, key):
        n, c = C.c_uint(), C.c_uint()
        fn = self.p.PdhGetFormattedCounterArrayW
        check(
            (fn(key, 1024, C.byref(n), C.byref(c), None) & 0xFFFFFFFF) == 0x800007D2,
            "PDH size",
        )
        n.value += 65536
        buf = C.create_string_buffer(n.value)
        check(not fn(key, 1024, C.byref(n), C.byref(c), buf), "PDH read")
        prefix = "pid_%d_" % os.getpid()
        return sum(
            x.value
            for x in (Item * c.value).from_buffer(buf)
            if x.name.lower().startswith(prefix) and x.status <= 1
        )

    def sample(self):
        stat = (C.c_uint64 * 3)()
        temp = C.c_uint()
        check(
            self.lib.nvmlDeviceGetMemoryInfo(self.gpu, C.byref(stat)) == 0
            and self.lib.nvmlDeviceGetTemperature(self.gpu, 0, C.byref(temp)) == 0,
            "monitor",
        )
        self.rows.append((stat[1], stat[2], temp.value))
        check(
            stat[1] > RESERVE
            and stat[2] - self.rows[0][1] < self.cap
            and temp.value < 83,
            "GPU stop",
        )
        check(not self.p.PdhCollectQueryData(self.query), "PDH collect")
        local, nonlocal_ = map(self.counter, self.keys)
        owned = self.owned
        self.stats.append((local, nonlocal_, owned))
        self.elapsed_us.append((perf_counter_ns() - self.epoch) // 1000)
        if owned:
            check(
                self.cap >= local >= owned and nonlocal_ <= self.baseline,
                ("WDDM residency", local, nonlocal_, owned, self.baseline),
            )

    def arm(self, owned):
        import time

        self.check()
        time.sleep(0.3)
        self.check()
        check(
            self.stats[-1][0] >= owned and self.stats[-1][1] <= self.baseline,
            ("allocation", self.stats[-3:], owned, self.baseline),
        )
        self.owned = owned

    def await_sample(self):
        # Allow an in-flight PDH collection to finish before requiring a fresh one.
        start = len(self.stats)
        while len(self.stats) < start + 2:
            self.check()
            self.done.wait(.01)
        self.check()

    def phase(self, owned):
        rows = [(local, remote) for local, remote, size in self.stats if size == owned]
        check(rows and owned > 0, "missing residency samples")
        return dict(owned=owned, samples=len(rows), localFloor=min(r[0] for r in rows),
                    localPeak=max(r[0] for r in rows), nonlocalPeak=max(r[1] for r in rows))

    def trace(self, file):
        """Stream raw NVML + PDH samples after shutdown, with no in-loop I/O."""
        check(self.done.is_set() and not self.thread.is_alive(), "monitor still running")
        with gzip.GzipFile(fileobj=file, mode="wb", mtime=0, compresslevel=3) as out:
            out.write(b"elapsed_us,free,used,temperature,local,nonlocal,owned\n")
            for t, nv, pdh in zip(self.elapsed_us, self.rows, self.stats, strict=True):
                out.write(("%d,%d,%d,%d,%d,%d,%d\n" % (t, *nv, *pdh)).encode())

    def close(self):
        try:
            super().close()
        finally:
            self.p.PdhCloseQuery(self.query)

    def result(self):
        return dict(
            **super().result(),
            local_peak=max(x[0] for x in self.stats),
            local_floor=min((x[0] for x in self.stats if x[2]), default=0),
            nonlocal_peak=max(x[1] for x in self.stats),
            nonlocal_base=getattr(self, "baseline", None),
            resident_samples=sum(bool(x[2]) for x in self.stats),
        )
