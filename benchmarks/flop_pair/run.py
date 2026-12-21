"""Reproduce P1. Paid arms are cold. Counterfactual screening audits are isolated."""

from time import perf_counter as now
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

from measure import (
    ARMS,
    DEV,
    HERE,
    HOLDOUT,
    PIN,
    TRIALS,
    check,
    digest,
    launch,
    read,
    reference,
    safe_home,
    settings,
    solve_one,
    write,
)


def joint(home, source, board):
    # Include process start and teardown; charge this shared comparison in full
    # to each arm, once only in physical resource accounting.
    cfg = settings()
    start = now()
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(HERE / "union.py"),
            str(home),
            str(source),
            board,
            "--start",
            repr(start),
        ],
        check=True,
    )
    elapsed = now() - start
    folder = home / board
    raw = read(folder / "common" / "comparison.json")
    wall = {k: read(folder / (k + "-clock.json"))["seconds"] for k in ARMS}
    charges = {k: t + elapsed for k, t in wall.items()}
    ok = (
        elapsed <= cfg["commonSeconds"]
        and max(charges.values()) <= cfg["budgetSeconds"]
        and wall["fixed"] <= cfg["validationSeconds"]
    )
    write(
        folder / "complete.json",
        dict(
            settings=PIN,
            ok=ok,
            arms_s=wall,
            common_s=elapsed,
            charges_s=charges,
            physical_s=sum(wall.values()) + elapsed,
            manifests=raw["manifests"],
            comparison=digest(folder / "common" / "comparison.json"),
        ),
    )
    check(ok, "end-to-end budget exceeded")


def pool(folder):
    """Unique tried pairs in an order independent of their payoff."""
    done = read(folder / "complete.json")
    check(
        done["settings"] == PIN
        and done["ok"]
        and done["comparison"] == digest(folder / "common" / "comparison.json"),
        "seal main benchmark before held-out diagnostics",
    )
    seen = {}
    for k in ARMS[1:]:
        for i in range(TRIALS):
            d = folder / k / f"probe-{i + 1:02}"
            item = read(d / "result.json")
            seen.setdefault(tuple(item["pair"]), []).append(d)
    completed = {}
    for k, m in zip(ARMS, done["manifests"], strict=True):
        d = folder / k / "final"
        row = read(d / "result.json")
        check(m == row["manifest"], "changed finalist")
        completed.setdefault(tuple(row["pair"]), d)
    return seen, completed


def retain(directory, into, board):
    """Optional private secondary disk. Verify the copy before releasing local scratch."""
    out = into / board / directory.name
    out.mkdir(parents=True, exist_ok=False)
    f = directory / "policy.rlp"
    check(
        f.stat().st_size == read(directory / "bank-digests.json")["bytes"], "bank seal"
    )
    check(
        shutil.disk_usage(out).free > f.stat().st_size + (4 << 30), "archive disk space"
    )
    dest = out / f.name
    h = hashlib.sha256()
    with f.open("rb") as src, dest.open("xb") as dst:
        for part in iter(lambda: src.read(4 << 20), b""):
            h.update(part)
            dst.write(part)
    check(digest(dest) == h.hexdigest(), "private archive copy mismatch")
    write(
        directory / "external.json",
        dict(
            archiveSha256=h.hexdigest(),
            bytes=f.stat().st_size,
            relative=f"{board}/{directory.name}/policy.rlp",
        ),
    )
    f.unlink()


def audit(home, source, board, archive=None, max_jobs=None):
    start = now()
    cfg = settings()
    spot, _ = reference(source, board)
    folder = home / board
    seen, finals = pool(folder)
    todo = sorted(set(seen) - set(finals))
    dest = folder / "audit"
    spec = dict(
        settings=PIN,
        board=board,
        source=cfg["source"],
        todo=list(map(list, todo)),
        anchor=digest(folder / "complete.json"),
    )
    if not dest.exists():
        dest.mkdir()
        write(dest / "queue.json", spec)
    else:
        check(read(dest / "queue.json") == spec, "audit queue changed")
    produced = 0
    # A completed audit can be resumed at a job boundary. Never train over
    # a partial path or pick a new object based on a previously seen score.
    for a, b in todo:
        d = dest / f"{a}-{b}"
        if (d / "done.json").exists():
            check(
                read(d / "done.json")["sha"] == digest(d / "result.json"),
                "changed audit",
            )
            continue
        if max_jobs is not None and produced >= max_jobs:
            break
        tick = now()
        check(not d.exists(), "partial job requires investigation")
        result = solve_one(
            d,
            spot,
            (a, b),
            cfg,
            "holdback",
            home / "STOP",
            tick + cfg["validationSeconds"],
        )
        for p in seen[a, b]:
            prefix = read(p / "result.json")
            check(
                result["input"] == prefix["input"]
                and result["build"] == prefix["build"]
                and abs(result["score"] - prefix["score"]) < 1e-7,
                "audit prefix disagreement",
            )
        if archive is not None:
            retain(d, archive, board)
        write(
            d / "done.json", dict(sha=digest(d / "result.json"), seconds=now() - tick)
        )
        produced += 1
    print(board, "new audits", produced, "elapsed", now() - start, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "joint", "audit", "all"])
    p.add_argument("home", type=safe_home)
    p.add_argument("source", type=Path)
    p.add_argument("--board", choices=[DEV, HOLDOUT])
    p.add_argument(
        "--archive",
        type=Path,
        help="optional new private directory for excluded policies",
    )
    p.add_argument("--max-jobs", type=int, help="audit mode only, per board")
    a = p.parse_args()
    check(a.max_jobs is None or (a.mode == "audit" and a.max_jobs >= 1), "wrong budget")
    boards = [a.board] if a.board else (DEV, HOLDOUT)
    if a.mode in ("run", "joint", "all"):
        for board in boards:
            if a.mode != "joint":
                launch(a.home, a.source, board)
            joint(a.home, a.source, board)
    if a.mode in ("audit", "all"):
        for board in boards:
            audit(a.home, a.source, board, a.archive, a.max_jobs)


if __name__ == "__main__":
    main()
