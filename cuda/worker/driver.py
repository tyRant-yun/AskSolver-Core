"""Driver API, device allocations and CUDA Graph replay. See SOURCES.md."""

import ctypes as C
from time import perf_counter

from game import MIB
from game import check as require

Int, U, Q, F, P, Z = C.c_int, C.c_uint, C.c_uint64, C.c_float, C.c_void_p, C.c_size_t
d = C.WinDLL("nvcuda.dll", winmode=0x800)


def call(name, sig, *args):
    fn = getattr(d, name)
    fn.argtypes, fn.restype = sig, Int
    code = fn(*args)
    if code:
        raise RuntimeError(f"{name} returned {code}")


class Driver:
    """Own buffers and modules; enqueue dependent stages on a single stream."""

    def __init__(self):
        self.device, self.context = Int(), P()
        self.buffers, self.modules = [], []
        self.bytes = dict(owned=0, upload=0, diagnostic_readback=0)
        call("cuInit", [U], 0)
        call("cuDeviceGet", [C.POINTER(Int), Int], C.byref(self.device), 0)
        call(
            "cuDevicePrimaryCtxRetain",
            [C.POINTER(P), Int],
            C.byref(self.context),
            self.device,
        )
        try:
            call("cuCtxSetCurrent", [P], self.context)
        except Exception:
            call("cuDevicePrimaryCtxRelease_v2", [Int], self.device)
            raise

    def close(self):
        try:
            self.sync()
        finally:
            try:
                for ptr in reversed(self.buffers):
                    call("cuMemFree_v2", [Q], ptr)
                for mod in reversed(self.modules):
                    call("cuModuleUnload", [P], mod)
            finally:
                call("cuCtxSetCurrent", [P], None)
                call("cuDevicePrimaryCtxRelease_v2", [Int], self.device)

    def check_context(self):
        current = P()
        call("cuCtxGetCurrent", [C.POINTER(P)], C.byref(current))
        require(current.value == self.context.value, "CUDA context changed")

    def module(self, path):
        return self.module_data(path.read_bytes())

    def module_data(self, data):
        mod = P()
        image = C.create_string_buffer(data)
        call("cuModuleLoadData", [C.POINTER(P), P], C.byref(mod), image)
        self.modules.append(mod)
        return mod

    def function(self, mod, name):
        fn = P()
        call(
            "cuModuleGetFunction",
            [C.POINTER(P), P, C.c_char_p],
            C.byref(fn),
            mod,
            name.encode("ascii"),
        )
        return fn

    def alloc(self, nbytes):
        ptr = Q()
        require(nbytes > 0, "empty allocation")
        call("cuMemAlloc_v2", [C.POINTER(Q), Z], C.byref(ptr), nbytes)
        self.buffers.append(ptr)
        self.bytes["owned"] += nbytes
        return ptr

    def write(self, kind, ptr, values):
        data = (kind * len(values))(*values)
        nbytes = C.sizeof(data)
        call("cuMemcpyHtoD_v2", [Q, P, Z], ptr, data, nbytes)
        self.bytes["upload"] += nbytes

    def upload(self, kind, values):
        ptr = self.alloc(C.sizeof(kind) * len(values))
        self.write(kind, ptr, values)
        return ptr

    def read(self, ptr, count):
        out = (F * count)()
        nbytes = C.sizeof(out)
        call("cuMemcpyDtoH_v2", [P, Q, Z], out, ptr, nbytes)
        self.bytes["diagnostic_readback"] += nbytes
        return list(out)

    @staticmethod
    def sync():
        call("cuCtxSynchronize", [])

    @staticmethod
    def invocation(fn, width, nrows, *args):
        require(1 <= nrows <= 65535, "invalid grid")
        params = (P * len(args))(*(C.addressof(x) for x in args))
        return fn, (width + 63) // 64, nrows, args, params

    @staticmethod
    def launch(job):
        fn, x, y, _, pointers = job
        call(
            "cuLaunchKernel",
            [P, U, U, U, U, U, U, U, P, P, P],
            fn,
            x,
            y,
            1,
            64,
            1,
            1,
            0,
            None,
            pointers,
            None,
        )


class BudgetedDriver(Driver):
    def __init__(self):
        super().__init__()
        try:
            free, total = Z(), Z()
            call(
                "cuMemGetInfo_v2",
                [C.POINTER(Z), C.POINTER(Z)],
                C.byref(free),
                C.byref(total),
            )
            self.free_at_start = free.value
            self.budget = free.value - 512 * MIB
            require(self.budget > 0, "not enough free VRAM for an isolated short run")
        except Exception:
            self.close()
            raise

    def alloc(self, nbytes):
        require(
            self.bytes["owned"] + nbytes <= self.budget, "research GPU budget exceeded"
        )
        return super().alloc(nbytes)

    def zeros(self, n):
        p = self.alloc(n * 4)
        call("cuMemsetD32_v2", [Q, U, Z], p, 0, n)
        return p


class ScheduledStream:
    """One ordered stream for both controls. The graph adds no parallel edges."""

    def __init__(self):
        self.stream = P()
        self.graph = P()
        self.exec = P()
        self.host_submits = 0
        self.capture_ms = 0.0
        self.instantiate_ms = 0.0
        call("cuStreamCreate", [C.POINTER(P), U], C.byref(self.stream), 1)

    def kernel(self, job, stream=None):
        fn, x, y, _, p = job
        call(
            "cuLaunchKernel",
            [P, U, U, U, U, U, U, U, P, P, P],
            fn,
            x,
            y,
            1,
            64,
            1,
            1,
            0,
            self.stream if stream is None else stream,
            p,
            None,
        )

    def capture(self, sequence, chunk):
        require(not self.graph and chunk >= 1, "invalid graph capture")
        t = perf_counter()
        call("cuStreamBeginCapture_v2", [P, U], self.stream, 0)
        try:
            for _ in range(chunk):
                for job in sequence:
                    self.kernel(job)
        finally:
            call(
                "cuStreamEndCapture",
                [P, C.POINTER(P)],
                self.stream,
                C.byref(self.graph),
            )
        self.capture_ms = (perf_counter() - t) * 1000
        t = perf_counter()
        call(
            "cuGraphInstantiateWithFlags",
            [C.POINTER(P), P, Q],
            C.byref(self.exec),
            self.graph,
            0,
        )
        self.instantiate_ms = (perf_counter() - t) * 1000

    def submit(self, sequence, count, chunk):
        full = count // chunk if self.exec else 0
        for _ in range(full):
            call("cuGraphLaunch", [P, P], self.exec, self.stream)
        tail = count - full * chunk
        for _ in range(tail):
            for job in sequence:
                self.kernel(job)
        self.host_submits += full + tail * len(sequence)
        call("cuStreamSynchronize", [P], self.stream)

    def close(self):
        try:
            call("cuStreamSynchronize", [P], self.stream)
        finally:
            try:
                if self.exec:
                    call("cuGraphExecDestroy", [P], self.exec)
                if self.graph:
                    call("cuGraphDestroy", [P], self.graph)
            finally:
                call("cuStreamDestroy_v2", [P], self.stream)
