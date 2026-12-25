"""Bounded, authenticated native-width physical CPU average handoff.

This is a producer transport, not an archive codec or a training checkpoint.
Decoded groups are exactly the legacy physical FP32 raw average codes.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from pathlib import Path
from stat import S_ISREG
from time import perf_counter

import numpy as np


FORMAT = "physical-average-native/1"
DATA = "policy.packed"
DESCRIPTOR = "policy.packed.json"
DTYPES = {8: ("u8", "u1"), 16: ("u16le", "<u2"), 32: ("f32le", "<f4")}
SCAN_WORDS = 1 << 18
MAX_DESCRIPTOR = 4096


def _unique_pairs(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate native policy descriptor field")
    return values


def _identity(path):
    s = path.lstat()
    if not S_ISREG(s.st_mode):
        raise ValueError("native policy source is not a regular file")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


@dataclass
class PackedPhysicalPolicy:
    folder: Path
    slots: int
    bits: int

    def __post_init__(self):
        if type(self.slots) is not int or self.slots <= 0 or self.bits not in DTYPES:
            raise ValueError("invalid native policy shape")
        self.path = self.folder / DATA
        self.descriptor = self.folder / DESCRIPTOR
        self.dtype = np.dtype(DTYPES[self.bits][1])
        self.metadata = {
            "format": FORMAT,
            "dtype": DTYPES[self.bits][0],
            "bits": self.bits,
            "slots": self.slots,
            "bytes": self.slots * self.dtype.itemsize,
            "order": "physical-average/2",
            "forcedCode": 1,
            "normalization": "positive-sum-uniform-zero/1",
        }
        self.initial = _identity(self.path)
        descriptor_identity = _identity(self.descriptor)
        if descriptor_identity[2] > MAX_DESCRIPTOR:
            raise ValueError("oversized native policy descriptor")
        raw = self.descriptor.read_bytes()
        meta = json.loads(raw, object_pairs_hook=_unique_pairs)
        if (len(raw) != descriptor_identity[2] or _identity(self.descriptor) != descriptor_identity
                or not isinstance(meta, dict) or set(meta) != set(self.metadata)
                or any(type(meta[k]) is not type(v) or meta[k] != v for k,v in self.metadata.items())
                or self.initial[2] != self.metadata["bytes"]):
            raise ValueError("invalid native policy descriptor or length")
        self.descriptor_identity = descriptor_identity
        self.descriptor_hash = sha256(raw).hexdigest()
        self.fp = None
        self.expected = None
        self.stats = dict(nativeSpoolBytes=self.metadata["bytes"], logicalSpoolBytes=self.slots*4,
                          captureSeconds=0., decodeSeconds=0., peakPackedBytes=0,
                          peakDecodedBytes=0, maxReadSlots=0, readPackedBytes=0)

    def __enter__(self):
        self.fp = self.path.open("rb")
        self.seek(0)
        return self

    def __exit__(self, *exc):
        self.fp.close()
        self.fp = None

    def fileno(self):
        return self.fp.fileno()

    def seek(self, offset):
        # Existing evaluators rewind to the root; arbitrary partial traversal
        # cannot satisfy the complete-source digest contract.
        if offset != 0:
            raise ValueError("native policy only supports sequential group scans")
        self.fp.seek(0)
        self.pos = 0
        self.raw_hash = sha256()
        self.logical_hash = sha256()

    def read(self, count):
        # Legacy evaluate_current uses a single EOF probe after reading all groups.
        if self.pos != self.slots:
            raise ValueError("native policy has unconsumed cells")
        return self.fp.read(count)

    def read_words(self, count):
        if type(count) is not int or count < 0 or count > self.slots-self.pos:
            raise ValueError("native policy read outside source")
        raw = np.fromfile(self.fp, self.dtype, count=count)
        if raw.size != count:
            raise ValueError("truncated native policy")
        self.pos += count
        self.raw_hash.update(raw)
        tick = perf_counter()
        logical = raw.astype("<f4", copy=False)
        self.stats["decodeSeconds"] += perf_counter()-tick
        self.stats["peakPackedBytes"] = max(self.stats["peakPackedBytes"], raw.nbytes)
        self.stats["peakDecodedBytes"] = max(self.stats["peakDecodedBytes"], logical.nbytes)
        self.stats["maxReadSlots"] = max(self.stats["maxReadSlots"], count)
        self.stats["readPackedBytes"] += raw.nbytes
        if not np.isfinite(logical).all() or np.any(logical < 0):
            raise ValueError("invalid native average cells")
        self.logical_hash.update(logical)
        return logical

    def _complete(self):
        if (self.pos != self.slots or self.fp.read(1) or _identity(self.path) != self.initial
                or _identity(self.descriptor) != self.descriptor_identity
                or sha256(self.descriptor.read_bytes()).hexdigest() != self.descriptor_hash):
            raise ValueError("native policy changed or incomplete")
        return dict(policySha256=self.logical_hash.hexdigest(),
                    nativePolicySha256=self.raw_hash.hexdigest(),
                    nativePolicyDescriptorSha256=self.descriptor_hash,
                    nativePolicy=self.metadata.copy())

    def capture(self, cancel=None):
        """Capture authenticated raw+logical identities before publication."""
        tick = perf_counter()
        self.seek(0)
        while self.pos < self.slots:
            if cancel and cancel():
                raise InterruptedError("native policy capture cancelled")
            self.read_words(min(SCAN_WORDS, self.slots-self.pos))
        self.expected = self._complete()
        self.stats["captureSeconds"] += perf_counter()-tick
        self.seek(0)
        return dict(self.expected,nativePolicy=self.metadata.copy())

    def bind_expected(self, pins):
        """Bind an already captured source; finish authenticates consumed bytes.

        The receipt's raw and logical hashes are not re-read up front. The
        actual reader must still consume and authenticate every word before
        publication. Descriptor metadata/digest must match immediately.
        """
        names = ("policySha256", "nativePolicySha256", "nativePolicyDescriptorSha256", "nativePolicy")
        if any(name not in pins for name in names):
            raise ValueError("incomplete native policy source pin")
        expected = {name:pins[name] for name in names}
        for name in names[:3]:
            if not isinstance(expected[name], str) or not re.fullmatch(r"[a-f0-9]{64}", expected[name]):
                raise ValueError("invalid native policy source pin")
        if (expected["nativePolicyDescriptorSha256"] != self.descriptor_hash or
                expected["nativePolicy"] != self.metadata):
            raise ValueError("native policy descriptor pin mismatch")
        self.expected = dict(expected, nativePolicy=self.metadata.copy())
        self.seek(0)
        return dict(self.expected,nativePolicy=self.metadata.copy())

    def finish(self):
        """Require exact raw+decoded bytes consumed in deck order."""
        actual = self._complete()
        if self.expected is None or actual != self.expected:
            raise ValueError("native policy digest mismatch")
        return actual
