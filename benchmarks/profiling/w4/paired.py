"""Two public boards. Lock order, checkpoints and W2 backend before timing."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "w3"))
import tts
from framework.experiment_config import DEFAULT, cli_config, load, w4_checkpoints
from framework.tts_run import ABBA
from menus import check, digest, read, write

ORDER = {label: 2 if label.startswith("A") else 3 for label in ABBA}


def batch(root, config=None):
    config = load() if config is None else config
    root.mkdir(exist_ok=False)
    pinned = root / "experiment.json"
    write(pinned, config)
    plan = dict(boards=config["boards"], order=list(ORDER.items()), points=w4_checkpoints(config),
                target_pct=config["comparison_target_pct"], budget_s=config["budget_s"],
                budget_rounds=config["budget_rounds"], runner=digest(Path(__file__)),
                backend="W2", training=digest(Path(tts.__file__)), config_sha256=digest(pinned))
    write(root / "plan.json", plan)
    for board in config["boards"]:
        for label in ORDER:
            job = f"{board}-{label}"
            out = root / job
            check(not (root / "STOP").exists() and not out.exists(), "cancelled or reused path")
            check(digest(pinned) == plan["config_sha256"], "batch config changed")
            with (root / (job + ".log")).open("xb") as stream:
                result = subprocess.run(
                    [sys.executable, "-B", __file__, str(root), "--job", job, "--config", str(pinned)],
                    stdout=stream, stderr=subprocess.STDOUT,
                )
            if result.returncode:
                if not (out / "tts.json").is_file() or read(out / "tts.json")["passed"] is not False:
                    raise RuntimeError(f"inspect {job}.log before continuing")
            r = read(out / "tts.json")
            print(job, r["rounds"], r["passed"], r["tts_s"], flush=True)


def one(root, job, config=None):
    config = load() if config is None else config
    name, label = job.split("-")
    tts.run(root / job, config["comparison_target_pct"], ORDER[label],
            config=config, board_name=name, points=w4_checkpoints(config))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--job", metavar="BOARD-LABEL")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    config = cli_config(parser, args.config)
    if args.job:
        jobs = [f"{board}-{label}" for board in config["boards"] for label in ORDER]
        if args.job not in jobs:
            parser.error(f"--job must be one of {', '.join(jobs)}")
        one(args.root, args.job, config)
    else:
        batch(args.root, config)
