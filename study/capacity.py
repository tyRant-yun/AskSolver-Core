"""Whole-study quotas and exclusive, crash-recoverable S3 publication."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from shutil import disk_usage
from tempfile import NamedTemporaryFile
from time import perf_counter
import re

from .store import _check, _encode, _decode

MIB = 1 << 20
LIMITS = {"compact": 512*MIB, "standard": 1024*MIB, "full": 3072*MIB}
MAGIC = b"RLSTUDY3"
FORMAT = "riverline-study/3"
MAX_INDEX = 64*MIB
MAX_PHYSICAL_BLOCK_BYTES = 128*MIB


def check_physical_block_size(length):
    _check(type(length) is int and 0 < length <= MAX_PHYSICAL_BLOCK_BYTES,
           "physical block exceeds size contract")


@dataclass(frozen=True)
class Budget:
    library: Path | None = None
    library_bytes: int = 50*1024*MIB
    study_bytes: int | None = None
    # S3 does not create persistent caches. Reserve existing associated bytes
    # within the study quota. All library files are counted independently.
    cache_bytes: int = 0
    global_cache_bytes: int = 0
    checkpoint_bytes: int = 0

    def plan(self, path, mode, estimate):
        path = Path(path).resolve()
        root = Path(self.library or path.parent).resolve()
        _check(path.is_relative_to(root) and root.is_dir(), "output outside library")
        _check(mode in LIMITS, "invalid storage mode")
        cap = self.library_bytes if self.study_bytes is None else self.study_bytes
        _check(all(type(n) is int and n >= 0 for n in (
            estimate, self.library_bytes, cap, self.cache_bytes, self.global_cache_bytes,
            self.checkpoint_bytes)), "invalid budget")
        used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        free = disk_usage(path.parent).free
        remaining = min(cap-self.cache_bytes, self.library_bytes-used, free)
        reasons = []
        if self.cache_bytes > 128*MIB or self.global_cache_bytes > 2048*MIB:
            reasons.append("persistent cache limit")
            remaining = -1
        if self.study_bytes is not None and estimate + self.cache_bytes > cap:
            reasons.append("study byte limit")
        if estimate + used > self.library_bytes:
            reasons.append("library byte limit")
        if estimate > free:
            reasons.append("insufficient free disk")
        return dict(mode=mode, limitBytes=cap, explicitLimit=self.study_bytes,
                    targetBytes=LIMITS[mode], aboveTarget=estimate+self.cache_bytes > LIMITS[mode], availableBytes=free, libraryBytes=used,
                    libraryLimitBytes=self.library_bytes, estimatedFileBytes=estimate,
                    estimatedTotalBytes=estimate+self.cache_bytes, temporaryPeakBytes=estimate,
                    checkpointBytes=self.checkpoint_bytes, cacheBytes=self.cache_bytes,
                    alternatives={k: v for k, v in LIMITS.items() if k != mode},
                    writableBytes=remaining, reasons=reasons)


class Sink:
    def __init__(self, fp, plan, cancel):
        self.fp, self.plan, self.cancel = fp, plan, cancel

    def tell(self):
        return self.fp.tell()

    def check(self):
        if self.cancel and self.cancel():
            raise InterruptedError("study write cancelled")

    def write(self, data):
        self.check()
        if self.tell() + len(data) > self.plan["writableBytes"]:
            raise ValueError("study, library or disk capacity exceeded during write")
        if self.fp.write(data) != len(data):
            raise OSError("short study write")

    def write_block(self, data):
        check_physical_block_size(len(data))
        self.write(data)

    def finish(self, manifest, *, timings=None):
        tick = perf_counter() if timings is not None else None
        data = _encode(dict(manifest, format=FORMAT))
        _check(len(data) <= MAX_INDEX, "index exceeds format limit")
        digest = sha256(data).digest()
        if timings is not None:
            timings["manifest_encode_hash_wall_s"] = perf_counter()-tick
            tick = perf_counter()
        self.write(data)
        self.write(digest + len(data).to_bytes(8, "little") + MAGIC)
        if timings is not None:
            timings["manifest_write_wall_s"] = perf_counter()-tick
            tick = perf_counter()
        self.fp.flush()
        if timings is not None:
            timings["flush_wall_s"] = perf_counter()-tick
            tick = perf_counter()
        os.fsync(self.fp.fileno())
        if timings is not None:
            timings["fsync_wall_s"] = perf_counter()-tick
        return digest.hex()


@contextmanager
def publish(path, mode, estimate, budget, cancel=None):
    """All cooperating writers in a library use the same exclusive lease."""
    path = Path(path)
    if os.path.lexists(path):
        raise FileExistsError(path)
    root = Path(budget.library or path.parent)
    lock = root / ".study-save.lock"
    with lock.open("x", encoding="utf8") as lease:
        tmp = None
        try:
            _exclude(lease)
            plan = budget.plan(path, mode, estimate)
            if plan["reasons"]:
                raise ValueError(", ".join(plan["reasons"]))
            tmp = NamedTemporaryFile(dir=path.parent, prefix=".study-", suffix=".partial", delete=False)
            with tmp:
                lease.write(_encode(str(Path(tmp.name).resolve())).decode())
                lease.flush()
                sink = Sink(tmp, plan, cancel)
                sink.write(MAGIC)
                yield sink
                sink.check()
            # A non-cooperating process may have grown the library during evaluation.
            current = budget.plan(path, mode, 0)
            if current["libraryBytes"] - lock.stat().st_size > budget.library_bytes:
                raise ValueError("library capacity changed during save")
            if os.name == "nt":
                os.rename(tmp.name, path)
            else:
                os.link(tmp.name, path)
        finally:
            lease.close()
            if tmp:
                Path(tmp.name).unlink(missing_ok=True)
            lock.unlink(missing_ok=True)


def _exclude(lease):
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def recover(library):
    """Explicit recovery only. Never inspect or unlink a published filename."""
    root = Path(library).resolve()
    lock = root / ".study-save.lock"
    if not lock.exists():
        return False
    with lock.open("r+b") as fp:
        _exclude(fp)
        raw = fp.read(65536)
        if raw:
            path = Path(_decode(raw))
            _check(path.is_absolute() and path.resolve().is_relative_to(root)
                   and not path.is_symlink() and re.fullmatch(r"\.study-[a-z0-9_]{8}\.partial", path.name),
                   "unrecognized partial, preserve for manual inspection")
            path.unlink(missing_ok=True)
    lock.unlink()
    return True


def directory(fp, digest=None):
    length = fp.seek(0, 2)
    _check(length >= 56, "missing S3 footer")
    fp.seek(0)
    _check(fp.read(8) == MAGIC, "invalid S3 header")
    fp.seek(-48, 2)
    stored = fp.read(32).hex()
    size = int.from_bytes(fp.read(8), "little")
    _check(fp.read(8) == MAGIC and 0 < size <= min(MAX_INDEX, length-56), "bad S3 footer")
    fp.seek(-48-size, 2)
    data = fp.read(size)
    _check(sha256(data).hexdigest() == stored and (digest is None or digest == stored),
           "unexpected S3 digest")
    obj = _decode(data)
    _check(type(obj) is dict and obj.get("format") == FORMAT and
           obj.get("storageMode") in LIMITS, "invalid S3 version or mode")
    return obj, length-size-48, stored
