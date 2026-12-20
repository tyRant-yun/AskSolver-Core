"""Probe only. CUPTI runs are deliberately separate from wall-time comparisons."""

import ctypes as C
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "target" / "profile-tools"
BIN = TOOLS / "nvidia" / "cuda_cupti" / "bin"


class Trace:
    def __init__(self, folder):
        self.path = folder / "activity.csv"
        self.copies = folder / "transfers.csv"
        if self.path.exists() or self.copies.exists():
            raise FileExistsError(self.path)
        with os.add_dll_directory(str(BIN)):
            self.dll = C.WinDLL(str(TOOLS / "activity.dll"))
        self.dll.begin_trace.argtypes = [C.c_wchar_p, C.c_wchar_p]
        self.dll.end_trace.argtypes = []

    def __enter__(self):
        code = self.dll.begin_trace(str(self.path), str(self.copies))
        if code:
            raise RuntimeError(f"begin CUPTI {code}")
        return self

    def __exit__(self, *args):
        code = self.dll.end_trace()
        if code:
            raise RuntimeError(f"end CUPTI, invalid or dropped records {code}")
