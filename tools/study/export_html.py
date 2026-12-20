"""Export a complete, verified Study window as a self-contained HTML report.

Run from the repository root with Python 3.11+. The output contains both
physical ranges and per-hand strategies. Share only as permitted for the inputs.
"""
from __future__ import annotations

import argparse
from base64 import b64encode
from hashlib import sha256
import json
import os
from collections import deque
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from study.store import Study


MAX_ARCHIVE = 64 << 20
MAX_NODES = 512
MAX_ROWS = 150_000  # per file, both seats together
MAX_ACTIONS = 64
MAX_PAYLOAD = 32 << 20  # encoded bytes per file
MARKER = "__STUDY_DATA__"
TREE = ("path", "board", "kind", "actor", "actions", "potBb")
SUMMARY = TREE + ("absoluteReach", "frequencies", "ev", "eq")
ROW = ("combo", "jointMass", "ev", "eq", "strategy", "actionEv")
TARGET = ("path", "action", "reference", "target", "onReference", "achieved")


def encode(value):
    # Data sits in a non-executable script element. Escape the HTML parser's
    # delimiter even inside JSON strings, including case-insensitive end tags.
    return json.dumps(value, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c").encode()


def window(db):
    todo = deque([db.summary([])])
    nodes = []
    width = sum(db.page([], seat)["total"] for seat in (0, 1))
    while todo:
        node = todo.popleft()
        if len(node["actions"]) > MAX_ACTIONS:
            raise ValueError(f"too many actions for HTML (max {MAX_ACTIONS})")
        nodes.append({k: node[k] for k in SUMMARY})
        todo.extend(db.children(node["path"]))
        count = len(nodes) + len(todo)
        if count > MAX_NODES or count * width > MAX_ROWS:
            raise ValueError(f"HTML limit per study: {MAX_NODES} nodes, {MAX_ROWS} rows")
    return nodes


def read_rows(db, path, seat):
    rows = []
    while True:
        page = db.page(path, seat, len(rows))
        if not page["rows"]:
            raise ValueError("incomplete hand page")
        rows.extend([row[k] for k in ROW] for row in page["rows"])
        if len(rows) == page["total"]:
            return rows
        if len(rows) > page["total"]:
            raise ValueError("invalid hand count")


def check_pair(first, second):
    game = first.meta.get("gameId")
    if not isinstance(game, str) or not game or game != second.meta.get("gameId"):
        raise ValueError("comparison requires the same gameId")
    for field in ("game", "units"):
        if first.meta.get(field) != second.meta.get(field):
            raise ValueError(f"different {field}")
    for seat in (0, 1):
        a, b = (read_rows(db, [], seat) for db in (first, second))
        if [r[0] for r in a] != [r[0] for r in b]:
            raise ValueError("different hand order")


def payload(db, digest, nodes):
    if db.meta.get("currency", "bb") != "bb":
        raise ValueError("expected bb")
    if db.verify() is not True:
        raise ValueError("archive verification failed")
    quality = db.meta.get("quality", {})
    stats = quality.get("solution") or quality.get("reference") or {}
    targets = [{k: t[k] for k in TARGET} for t in stats.get("targets", [])]
    info = dict(digest=digest, mode=db.meta.get("mode"), targets=targets,
                restricted=stats.get("restricted", {}).get("halfNashConvBb"),
                unlocked=stats.get("unlocked", {}).get("halfNashConvBb"))
    data = bytearray(encode(info)[:-1])
    data.extend(b',"nodes":[')
    for i, node in enumerate(nodes):
        if i:
            data.extend(b",")
        rows = [read_rows(db, node["path"], seat) for seat in (0, 1)]
        data.extend(encode(dict(node, rows=rows)))
        if len(data) + 2 > MAX_PAYLOAD:
            raise ValueError("HTML data exceeds 32 MiB per study")
    data.extend(b"]}")
    return data


def export(archive, digest, output, other=None):
    output = Path(output)
    if output.suffix.lower() != ".html":
        raise ValueError("expected an .html destination")
    if os.path.lexists(output):
        raise FileExistsError("output exists, choose a new path")
    template = Path(__file__).with_name("preview.html").read_bytes()
    # Hash the trusted script with the same newline normalization as HTML.
    script = template.split(b"<script>")[1].split(b"</script>")[0].replace(b"\r\n", b"\n")
    template = template.replace(b"__SCRIPT_HASH__", b64encode(sha256(script).digest()))
    before, after = template.split(MARKER.encode())
    sources = [(archive, digest)]
    if other:
        sources.append(other)
    with ExitStack() as stack:
        studies, trees = [], []
        for path, fingerprint in sources:
            if Path(path).stat().st_size > MAX_ARCHIVE:
                raise ValueError("HTML input exceeds 64 MiB per study")
            db = stack.enter_context(Study(path, fingerprint))
            studies.append(db)
            trees.append(window(db))
        if other:
            check_pair(*studies)
            for a, b in zip(*trees, strict=True):
                if any(a[k] != b[k] for k in TREE):
                    raise ValueError("different public trees")
        data = [payload(db, fingerprint, tree)
                for db, (_, fingerprint), tree in zip(studies, sources, trees)]

    # Publish only a complete file, even if a competing exporter wins the race.
    tmp = NamedTemporaryFile(dir=output.parent, delete=False)
    try:
        with tmp:
            tmp.write(before)
            tmp.write(b"[")
            for i, part in enumerate(data):
                if i:
                    tmp.write(b",")
                tmp.write(part)
            tmp.write(b"]")
            tmp.write(after)
        if os.name == "nt":
            os.rename(tmp.name, output)
        else:
            os.link(tmp.name, output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return len(trees[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive")
    parser.add_argument("digest")
    parser.add_argument("output")
    parser.add_argument("--other", nargs=2, metavar=("SECOND_ARCHIVE", "DIGEST"))
    args = parser.parse_args()
    try:
        count = export(args.archive, args.digest, args.output, args.other)
    except (OSError, ValueError, TypeError, LookupError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"Exported {count} nodes per study. HTML includes both ranges and strategies.")


if __name__ == "__main__":
    main()
