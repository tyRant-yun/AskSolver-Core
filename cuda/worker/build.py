"""Build the Windows x64 single-threaded table generator and policy validator."""

import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "target" / "resident"
DLL = BUILD / "resident.dll"
SOURCES = [HERE / "native.cpp"]


def digest():
    return hashlib.sha256(b"".join(p.read_bytes() for p in SOURCES)).hexdigest()


if __name__ == "__main__":
    BUILD.mkdir(exist_ok=True, parents=True)
    tmp = DLL.with_suffix(f".{os.getpid()}.dll")
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O3",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-static",
            "-shared",
            SOURCES[0],
            "-o",
            tmp,
        ],
        check=True,
    )
    tmp.replace(DLL)
    DLL.with_suffix(".sha256").write_text(
        digest() + " " + hashlib.sha256(DLL.read_bytes()).hexdigest()
    )
    print(DLL)
