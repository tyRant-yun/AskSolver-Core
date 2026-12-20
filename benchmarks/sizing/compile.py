"""Build the worker DLL and the separate read-only FP64 response evaluator."""

import os
import subprocess
import sys

from menus import HERE, ROOT, WORKER, digest

SRC = HERE / "response.cpp"
DLL = ROOT / "target" / "resident" / "response.dll"
STAMP = DLL.with_suffix(".sha256")
FLAGS = [
    "-std=c++20",
    "-O3",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-ffp-contract=off",
    "-static",
    "-shared",
]


USAGE = HERE / "usage.cpp"
FLOW = DLL.with_name("usage.dll")


def build_usage():
    tmp = FLOW.with_suffix(f".{os.getpid()}.dll")
    subprocess.run(["g++", *FLAGS, USAGE, "-o", tmp], check=True)
    tmp.replace(FLOW)
    FLOW.with_suffix(".sha256").write_text(" ".join(map(digest, (USAGE, SRC, FLOW))))
    print(FLOW)


def build():
    subprocess.run([sys.executable, "-B", WORKER / "build.py"], check=True)
    tmp = DLL.with_suffix(f".{os.getpid()}.dll")
    subprocess.run(["g++", *FLAGS, SRC, "-o", tmp], check=True)
    tmp.replace(DLL)
    STAMP.write_text(digest(SRC) + " " + digest(DLL))
    print(DLL)
    build_usage()


if __name__ == "__main__":
    build()
