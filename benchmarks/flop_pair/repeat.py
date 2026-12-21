"""Strictly compare a standalone replay with a sealed P1 finalist or search.

Run only after recommend.py has exited successfully. No training or scoring
decision depends on this comparison. A different GPU can give different
floating-point results. Report the first disagreement instead of retrying it.
"""

import argparse
from contextlib import redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from evidence import collect, safe_json
from measure import ARMS, DEV, HERE, HOLDOUT, TRIALS, settings
from search import choose, propose
from seal import record
from spot import check, digest, profile, read
from verify_pair import close, job, verify

VALUES = ("bb_ev", "sb_ev", "bb_br", "sb_br")


def compare(observed, reference):
    """Compare outcomes, never driver, timings or the build-dependent manifest."""
    name = reference["label"]
    got, ref = observed["result"], reference["result"]
    for key in ("phase", "pair", "input", "shape", "ticks"):
        check(got[key] == ref[key], f"{name}: {key} differs")
    curve, baseline = [x["receipt"]["schedule"]["curve"] for x in (observed, reference)]
    delta = max(
        abs(u[k] - v[k]) for u, v in zip(curve, baseline, strict=True) for k in VALUES
    )
    fp64 = max(abs(got["ev"][k] - ref["ev"][k]) for k in VALUES)
    matched = sum(
        a == b
        for a, b in zip(
            observed["banks"]["banks"], reference["banks"]["banks"], strict=True
        )
    )
    check(
        matched == 50 and delta == 0 and fp64 == 0,
        f"{name}: matching policy banks {matched}/50, max GPU diff {delta}, FP64 diff {fp64}",
    )
    return dict(
        label=name,
        pair=got["pair"],
        input=got["input"],
        matched_banks=matched,
        checkpoints=len(curve),
        gpu_max_diff=delta,
        fp64_max_diff=fp64,
        active_samples=observed["coverage"]["active"],
        process_peak_bytes=got["local_peak"],
        wall_s=got["wall_s"],
    )


def replay(home):
    request = read(home / "request.json")
    board = "".join(request["board"])
    check(board in (DEV, HOLDOUT), "P1 compares only its original two boards")
    check(request["mode"] in ("discover", "solve"), "not a completed solve")
    discovery = request["mode"] == "discover"
    anchor = HERE / "results/evidence"
    check(
        digest(anchor / "sha256.json")
        == read(HERE / "results-index.json")["evidence/sha256.json"],
        "reference dataset changed",
    )
    with redirect_stdout(sys.stderr):
        _, baseline = verify(anchor, (board,))[board]

    history, rows = [], []
    devices, builds = set(), set()
    cfg = settings()
    n = TRIALS if discovery else 0
    check(
        {f.name for f in home.glob("probe-*")}
        == {f"probe-{i + 1:02}" for i in range(n)},
        "wrong probe count",
    )
    # collect only copies the small, already saved traces. The final RLP is
    # read again below. There are no private strategy files for the probes.
    with TemporaryDirectory() as out:
        for i in range(n):
            pair, why = propose("adaptive", history)
            proposal = read(home / f"proposal-{i + 1:02}.json")
            check(
                proposal["pair"] == list(pair)
                and proposal["how"]["rule"] == why["rule"],
                f"proposal {i + 1} drift",
            )
            for k, value in why.items():
                if k != "rule":
                    close(proposal["how"][k], value)
            label = f"adaptive/probe-{i + 1:02}"
            actual = collect(home / f"probe-{i + 1:02}", Path(out), label, devices)
            job(Path(out), actual, cfg, board)
            check(actual["result"]["pair"] == list(pair), "price not executed")
            history.append(actual["result"])
            builds.add(history[-1]["build"])
            rows.append(compare(actual, baseline[label]))

        answer = read(home / "answer.json")
        selected = list(choose(history)) if discovery else answer["pair"]
        arms = [k for k in ARMS if baseline[k + "/final"]["result"]["pair"] == selected]
        check(
            len(arms) == 1 and (not discovery or arms == ["adaptive"]),
            "not a P1 finalist",
        )
        label = arms[0] + "/final"
        final = collect(home / "final", Path(out), label, devices)
        job(Path(out), final, cfg, board)
        result = final["result"]
        builds.add(result["build"])
        check(len(builds) == len(devices) == 1, "mixed local workers or GPUs")
        check(
            answer["pair"] == selected == result["pair"]
            and answer["pct"] == result["shape"]["pct"]
            and answer["replies"] == result["shape"]["replies"]
            and answer["manifest"] == result["manifest"]
            and answer["own_ev"] == result["ev"]["sb_ev"]
            and answer["interval"] == [result["lower"], result["upper"]]
            and answer["half_pct"] == result["ev"]["half_pct"]
            and answer["before_solve_s"] >= sum(x["wall_s"] for x in history)
            and answer["elapsed_s"] >= answer["before_solve_s"] + result["wall_s"]
            and read(home / "menu.profile.json") == profile(selected)
            and read(home / "shape.json") == result["shape"],
            "standalone result disagrees with local receipts",
        )
        check(
            record(home / "final", again=True) == final["banks"],
            "changed final strategy",
        )
        rows.append(compare(final, baseline[label]))
    return dict(
        board=board,
        mode=request["mode"],
        local_build=result["build"],
        measured_build=baseline[label]["result"]["build"],
        jobs=rows,
        matched_banks=sum(x["matched_banks"] for x in rows),
        checkpoints=sum(x["checkpoints"] for x in rows),
        active_samples=sum(x["active_samples"] for x in rows),
        process_peak_MiB=max(x["process_peak_bytes"] for x in rows) / 2**20,
        elapsed_s=answer["elapsed_s"],
        selected=selected,
        interval=answer["interval"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path, help="completed recommend.py output")
    print(safe_json(replay(parser.parse_args().home)))
