"""Build optional CUPTI 12.9 helpers in target, without a machine-wide toolkit."""

from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
TARGET = HERE.parents[1] / "target"
TOOLS = TARGET / "profile-tools"
CUPTI = TOOLS / "nvidia/cuda_cupti"
RUNTIME = TARGET / "profile-runtime/nvidia/cuda_runtime"
COMPILER = TARGET / "profile-compiler/nvidia/cuda_nvcc"

if __name__ == "__main__":
    for name in ("activity", "bandwidth"):
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wno-attributes",
                "-static",
                "-shared",
                *[f"-I{root / 'include'}" for root in (CUPTI, RUNTIME, COMPILER)],
                HERE / (name + ".cpp"),
                CUPTI / "bin/cupti64_2025.2.1.dll",
                "-o",
                TOOLS / (name + ".dll"),
            ],
            check=True,
        )
