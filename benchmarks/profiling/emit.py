"""Offline reproducibility check for the shipped PTX. Not imported at solve time."""

import argparse
import ctypes as C
from hashlib import sha256
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNELS = ROOT / "cuda/worker/kernels"
LIB = ROOT / "target/profile-nvrtc/nvidia/cuda_nvrtc/bin"
OPTIONS = (
    "--std=c++17",
    "--gpu-architecture=compute_52",
    "--fmad=false",
    "--ftz=false",
)
P, S, Int, Z = C.c_void_p, C.c_char_p, C.c_int, C.c_size_t


def compile_source(source, folder):
    with os.add_dll_directory(str(folder)):
        builtins = C.WinDLL(str(folder / "nvrtc-builtins64_129.dll"))
        lib = C.WinDLL(str(folder / "nvrtc64_120_0.dll"))

        def api(name, types, *args):
            fn = getattr(lib, "nvrtc" + name)
            fn.argtypes, fn.restype = types, Int
            code = fn(*args)
            if code:
                raise RuntimeError(f"nvrtc{name} returned {code}")

        def result(label):
            n = Z()
            api("Get" + label + "Size", [P, P], handle, C.byref(n))
            data = C.create_string_buffer(n.value)
            api("Get" + label, [P, P], handle, data)
            return data.value.decode("ascii").replace("\r\n", "\n")

        handle = P()
        api(
            "CreateProgram",
            [P, S, S, Int, P, P],
            C.byref(handle),
            source.encode("ascii"),
            b"showdown.cu",
            0,
            None,
            None,
        )
        try:
            opts = (S * len(OPTIONS))(*(s.encode("ascii") for s in OPTIONS))
            try:
                api("CompileProgram", [P, Int, P], handle, len(opts), opts)
            except RuntimeError as exc:
                raise RuntimeError(result("ProgramLog")) from exc
            code = result("PTX")
            if "V12.9.86" not in code:
                raise RuntimeError("use nvidia-cuda-nvrtc-cu12==12.9.86")
            return "\n".join(s.rstrip() for s in code.splitlines()).rstrip() + "\n"
        finally:
            api("DestroyProgram", [P], C.byref(handle))
            del builtins


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=Path, default=LIB)
    p.add_argument("--output", type=Path, help="write a fresh file instead of checking")
    a = p.parse_args()
    code = compile_source(
        (KERNELS / "showdown.cu").read_text(encoding="ascii"), a.bin.resolve()
    ).encode("ascii")
    if a.output:
        with a.output.open("xb") as fp:
            fp.write(code)
    elif (KERNELS / "showdown.ptx").read_bytes() != code:
        raise SystemExit("generated PTX differs")
    print(sha256(code).hexdigest())
