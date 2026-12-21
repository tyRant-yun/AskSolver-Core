"""One fresh timed arm per subprocess. Serial GPU jobs and immutable decisions."""

from time import perf_counter as now
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from math import floor

from spot import (
    BASE,
    CAP,
    DEV,
    FIXED,
    HERE,
    HOLDOUT,
    REFERENCE,
    ROOT,
    check,
    describe,
    digest,
    profile,
    read,
    reference,
)
from menus import build_input, write
from game import DCFR
from protocol import schedule
from runner import env, solve, validate
from seal import record
from telemetry import confirm

env()
from flow import checked  # noqa: E402
from search import PREFIX, TRIALS, choose, design, propose, score  # noqa: E402

SETTINGS = HERE / "settings-v1.json"
PIN = "777a14adde54d8b296b0ff26d1bbb4a81c7fa959cca2ee829b34a5a459ad4c9a"
SCRIPTS = ("spot.py", "flow.py", "measure.py", "search.py")
ARMS = ("fixed", "locked", "adaptive")


def settings():
    check(digest(SETTINGS) == PIN, "changed settings")
    cfg = read(SETTINGS)
    check(
        cfg["base"] == BASE
        and cfg["algorithm"] == DCFR
        and cfg["source"] == REFERENCE
        and cfg["fixed"] == list(FIXED)
        and cfg["capMiB"] << 20 == CAP
        and cfg["prefix"] == PREFIX
        and len(cfg["design"]) == TRIALS
        and cfg["development"] == DEV
        and cfg["holdout"] == HOLDOUT
        and cfg["budgetSeconds"]
        == sum(cfg[k + "Seconds"] for k in ("screen", "validation", "common")),
        "contract mismatch",
    )
    return cfg


def amounts(history):
    return [tuple(h["pair"]) for h in history]


def remaining(stop, until):
    check(not stop.exists(), "cancelled")
    left = floor(until - now())
    check(left > 0, "wall budget exhausted")
    return left


def solve_one(folder, spot, prices, cfg, phase, stop, until):
    start = now()
    trial = phase == "screen"
    shape = describe(spot, prices)
    check(
        shutil.disk_usage(folder.parent).free > 4 * (1 << 30),
        "insufficient local scratch",
    )
    checkpoints = cfg["screen" if trial else "validation"]
    plan = schedule(checkpoints[-1], checkpoints[:-1])
    chosen = profile(prices)
    audit, _, status = solve(
        folder,
        spot,
        chosen,
        plan,
        cap=CAP,
        timeout=remaining(stop, until),
        cancel=stop,
        workers=cfg["workers"],
        exploratory=trial,
    )
    validate(folder, spot, chosen, plan, exploratory=trial)
    note = {}
    seal = record(folder, read_metadata=checked(note, not trial))
    write(folder / "flow.json", note)
    check(note["passed"], "realization weights are inconsistent")
    r = read(folder / "receipt.json")
    curve = r["schedule"]["curve"]
    check(
        r["algorithm"] == DCFR
        and shape["hands"] == r["handCounts"]
        and shape["nodes"] == r["publicNodes"]
        and shape["estimated"] == r["estimatedGpuBufferBytes"]
        and r["limitBytes"] == CAP
        and r["stopReason"] == "iteration-limit"
        and [x["rounds"] for x in curve] == checkpoints
        and curve[-1] == r["gpu"]
        and read(folder / "input.json") == build_input(spot, chosen),
        "changed game or stop",
    )
    cover = confirm(r, folder / "residency.csv.gz")
    m = r["memory"]
    v = {
        k: audit[k]
        for k in (
            "sb_ev",
            "bb_ev",
            "bb_br",
            "sb_br",
            "half_pct",
            "zero_sum",
            "gpu_max_delta",
        )
    }
    if not trial:
        check(v["half_pct"] <= cfg["maxAcceptableHalfPct"], "validation missed guard")
    output = dict(
        phase=phase,
        pair=list(prices),
        shape=shape,
        ticks=checkpoints,
        score=score(curve),
        ev=v,
        lower=-v["bb_br"],
        upper=v["sb_br"],
        pre_s=status["preflight_s"],
        subprocess_s=status["worker_s"],
        train_s=r["gpu"]["train_s"],
        checkpoint_s=sum(y["eval_s"] for y in curve),
        validation_s=r["validationSeconds"],
        fp64_s=audit["audit_s"],
        seal_flow_s=note["seconds_with_rehash"],
        local_peak=m["local_peak"],
        device_peak=m["peak_used"],
        coverage=cover,
        flow_error=note["max_relative"],
        strategy=seal["strategySha256"],
        input=r["inputSha256"],
        build=r["buildSha256"],
        manifest=r["manifestSha256"],
        stop=r["stopReason"],
        retained=not trial,
    )
    if trial:
        # This invocation created the folder exclusively. Discard only its own
        # transient two-GB scout file after the audit, seal and flow check.
        scratch = folder / "policy.rlp"
        check(
            folder.name.startswith("probe-")
            and scratch.stat().st_size == seal["bytes"],
            "unexpected probe archive",
        )
        scratch.unlink()
    output["wall_s"] = now() - start
    write(folder / "result.json", output)
    print(
        folder.name,
        prices,
        "score",
        round(output["score"], 7),
        "full EV",
        round(v["sb_ev"], 7),
        "bounds",
        round(output["lower"], 7),
        round(output["upper"], 7),
        "s",
        round(output["wall_s"], 2),
        flush=True,
    )
    remaining(stop, until)
    return output


def run_arm(home, source, board, arm, start):
    path = home / board / arm
    path.mkdir(parents=True, exist_ok=False)
    stop = home / "STOP"
    cfg = settings()
    spot, info = reference(source, board)
    check(arm in ARMS and board in cfg["order"], "unknown job")
    locked = arm == "locked"
    search = arm != "fixed"
    if search:
        check(list(map(list, design())) == cfg["design"], "locked design drift")
    write(
        path / "launch.json",
        dict(
            board=board,
            arm=arm,
            settings=PIN,
            base=BASE,
            sources={n: digest(HERE / n) for n in SCRIPTS},
            ranges=info,
            reference=REFERENCE,
            design=cfg["design"]
            if locked
            else cfg["design"][:PREFIX]
            if search
            else [],
        ),
    )
    history = []
    if search:
        for k in range(TRIALS):
            prices, how = propose(arm, history)
            check(prices not in amounts(history), "repeated probe")
            job = path / f"probe-{k + 1:02}"
            write(
                path / f"proposal-{k + 1:02}.json",
                dict(
                    pair=list(prices),
                    how=how,
                    previous=[dict(pair=h["pair"], score=h["score"]) for h in history],
                ),
            )
            h = solve_one(
                job, spot, prices, cfg, "screen", stop, start + cfg["screenSeconds"]
            )
            history.append(h)
    selected = choose(history) if search else FIXED
    write(
        path / "selection.json",
        dict(pair=list(selected), scores=[h["score"] for h in history]),
    )
    frozen = now()
    check(not search or frozen - start <= cfg["screenSeconds"], "screen cap")
    final = solve_one(
        path / "final",
        spot,
        selected,
        cfg,
        "validation",
        stop,
        (frozen if search else start) + cfg["validationSeconds"],
    )
    if search:
        source_job = history[amounts(history).index(selected)]
        check(
            final["input"] == source_job["input"]
            and final["build"] == source_job["build"]
            and abs(final["score"] - source_job["score"]) < 1e-7,
            "fresh prefix disagreement",
        )
    write(
        path / "arm.json",
        dict(
            arm=arm,
            selected=list(selected),
            screen_s=frozen - start if search else 0.0,
            validation_s=now() - (frozen if search else start),
            realized_s=now() - start,
            inputs=[h["input"] for h in history],
            manifest=final["manifest"],
        ),
    )


def launch(home, source, board):
    cfg = settings()
    folder = home / board
    folder.mkdir(parents=True, exist_ok=False)
    for arm in cfg["order"][board]:
        print(board, arm, flush=True)
        begin = now()
        subprocess.run(
            [
                sys.executable,
                "-B",
                __file__,
                "arm",
                str(home),
                str(source),
                board,
                arm,
                "--start",
                repr(begin),
            ],
            check=True,
        )
        elapsed = now() - begin
        write(folder / (arm + "-clock.json"), dict(seconds=elapsed))
        check(
            elapsed < cfg["budgetSeconds"] - cfg["commonSeconds"],
            "pre-comparison budget",
        )


def safe_home(path):
    p = Path(path).resolve()
    check(
        p.is_relative_to((ROOT / "target").resolve())
        and p != (ROOT / "target").resolve(),
        "output must be a fresh subdirectory of target",
    )
    return p


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["launch", "arm"])
    p.add_argument("home", type=safe_home)
    p.add_argument("source", type=Path)
    p.add_argument("board", choices=[DEV, HOLDOUT])
    p.add_argument("arm", choices=ARMS, nargs="?")
    p.add_argument("--start", type=float)
    a = p.parse_args()
    if a.mode == "launch":
        launch(a.home, a.source, a.board)
    else:
        run_arm(
            a.home, a.source, a.board, a.arm, a.start if a.start is not None else now()
        )
