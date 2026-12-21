"""Optional replay of the range-orientation bug. Never enters the search."""

import argparse
from pathlib import Path
import shutil
import subprocess

from measure import safe_home
from spot import BASE, CAP, DEV, FIXED, ROOT, check, game, profile, read, reference
from menus import WORKER, build_input, write
from runner import Rejected, solve, worker
from flow import checked


def old_worker(directory):
    """Export only tracked upstream worker files into new private target scratch."""
    tree = directory.resolve() / "baseline"
    tree.mkdir()
    entries = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", BASE, "--", "cuda/worker"],
        cwd=ROOT,
        text=True,
    ).splitlines()
    for name in entries:
        p = tree / name
        check(
            p.resolve().is_relative_to(tree) and name.startswith("cuda/worker/"),
            "bad git path",
        )
        p.parent.mkdir(exist_ok=True, parents=True)
        with p.open("xb") as out:
            subprocess.run(
                ["git", "show", f"{BASE}:{name}"], cwd=ROOT, stdout=out, check=True
            )
    # Pin the identical already built native helper on both sides. No driver or
    # DLL copy from an older worktree.
    for filename in ("native.cpp", "build.py"):
        check(
            (tree / "cuda/worker" / filename).read_bytes()
            == (WORKER / filename).read_bytes(),
            "native helper changed",
        )
    cache = tree / "target/resident"
    cache.mkdir(parents=True)
    for filename in ("resident.dll", "resident.sha256"):
        shutil.copyfile(ROOT / "target/resident" / filename, cache / filename)
    return tree / "cuda/worker/worker.py"


def original_order(source):
    spot, _ = reference(source, DEV)
    nodes = read(source)["nodes"]
    (op,) = [a for a in nodes["root"]["actions"] if a["id"] == "raise-to-2.5"]
    (ca,) = [a for a in nodes[op["next"]]["actions"] if a["id"] == "call"]
    cards = spot["board"]
    raw = [
        {
            h: w / 10000
            for h, w in act["weights"].items()
            if h[:2] not in cards and h[2:] not in cards
        }
        for act in (ca, op)
    ]
    orig = dict(spot, ranges=raw)
    x = game(spot, FIXED)[0]
    y = game(orig, FIXED)[0]
    check(
        x.masks == y.masks and x.weights == y.weights,
        "range order changed physical game",
    )
    return orig


def replay(home, source):
    home.mkdir(parents=True, exist_ok=False)
    script = old_worker(home)

    def invoke(args, receipt, timeout=120):
        return worker(args, receipt, timeout, script=script)

    spot = original_order(source)
    for depth in (100, 40, 30):
        spec = build_input(dict(spot, stack=depth * 100 - 250), profile(FIXED))
        req = home / f"{depth}bb.json"
        write(req, spec)
        pre = home / f"{depth}bb-pre.json"
        try:
            invoke(["preflight", req, "--cap", CAP], pre)
        except Rejected:
            check(read(pre)["code"] == "gpu-out-of-memory", "unexpected rejection")
    for name, call in (("cal30", invoke), ("fixed256", worker)):
        p = home / name
        plan = ["--dcfr", "--rounds", "256", "--checkpoints", "32,48,64,96,128,192"]
        solve(
            p,
            spot,
            profile(FIXED),
            plan,
            cap=CAP,
            timeout=600,
            exploratory=True,
            call_worker=call,
        )
        note = {}
        with (p / "policy.rlp").open("rb") as fp:
            checked(note, True)(fp, read(p / "receipt.json")["manifestSha256"])
        write(p / "flow.json", note)
        check(note["passed"] == (name == "fixed256"), "unexpected conservation")
        print(name, note["max_relative"], read(p / "audit.json")["half_pct"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=safe_home)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    replay(a.home, a.source)
