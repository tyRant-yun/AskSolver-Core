"""Explicit, paired CPU research on a pinned, immutable physical strategy."""
from .contract import prepare


def preview(db, plan, *, memory_bytes=1 << 30, cancel=None):
    return prepare(db, plan, memory_bytes, cancel)[0]


def run(db, plan, *, memory_bytes=1 << 30, cancel=None):
    selection = prepare(db, plan, memory_bytes, cancel)
    from .experiment import compare
    return compare(db, selection, cancel)
