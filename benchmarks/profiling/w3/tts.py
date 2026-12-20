"""Cold, single-job time to verified solution on a synthetic public flop."""
import argparse
from math import isfinite
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from framework.tts_run import PROFILING, prepare_host, run_job, snapshot, w2_backend
from framework.experiment_config import DEFAULT, cli_config, load
from game import DCFR, check
from menus import digest, write


def check_root(root, manifest):
    page = root["page"]
    check(root["manifestSha256"] == manifest and page["kind"] == "decision"
          and page["actor"] == 0 and len(page["rows"]) == 100, "missing root")
    for i, row in enumerate(page["rows"]):
        p = row["strategy"]
        check(i == row["index"] and len(p) == len(page["actions"])
              and all(isfinite(v) and 0 <= v <= 1 for v in p) and abs(sum(p) - 1) < 1e-6,
              "invalid root")


def run(out, target, gamma=2, *, config=None, board_name=None, points=None):
    config = load() if config is None else config
    name = config["primary_board"] if board_name is None else board_name
    points = config["base_checkpoints"] if points is None else points
    check(target in config["targets_pct"], "unsupported target")
    check(name in config["boards"], "unknown board")
    check(gamma in (2, 3), "unsupported discount")
    if gamma == 3:
        from w3_discount import ALGORITHM
        algorithm, script = ALGORITHM, HERE / "worker.py"
    else:
        algorithm, script = DCFR, PROFILING / "w2/worker.py"
    timings = prepare_host()
    image, env = w2_backend()
    job = run_job(out, config, config["boards"][name], points, target, script, env,
                  algorithm, check_root=check_root)
    audit, s, r, t = job.audit, job.status, job.receipt, job.timeline
    curve = r["schedule"]["curve"]
    check(r["algorithm"] == algorithm and t["graph"]["entries"] == {"new": [882, 889056]}
          and [x["rounds"] for x in curve] == points[:len(curve)]
          and all(c["half_pct"] > target for c in curve[:-1]), "backend or schedule")
    hit = 0 <= curve[-1]["half_pct"] <= target
    check((hit and s["stop"] == "gpu-checkpoint-target") or
          (not hit and s["stop"] == "iteration-limit" and s["iterations"] == points[-1]), "stop")
    passed = hit and 0 <= audit["half_pct"] <= target
    metrics = dict(target_pct=target, solve_s=s["end_to_end_s"], query_s=job.query_s,
                   tts_s=job.tts_s, passed=passed, train_s=r["gpu"]["train_s"],
                   rounds=s["iterations"], half_pct=audit["half_pct"],
                   strategy=job.signature["strategySha256"], pre=job.before, post=snapshot(),
                   peak_MiB=s["localPeak"]/2**20, peak_C=r["memory"]["peak_temp"],
                   stop=s["stop"], algorithm=r["algorithm"], input_sha256=s["inputSha256"],
                   kernel=image, launcher=digest(Path(__file__)), worker=digest(script),
                   phases=timings(dict(status=s, receipt=r, audit=audit), t))
    write(out / "tts.json", metrics)
    print(metrics, flush=True)
    if not passed:
        raise SystemExit("quality target not verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--target", type=float, required=True)
    p.add_argument("--gamma", type=int, choices=[2, 3], default=2)
    p.add_argument("--config", type=Path, default=DEFAULT)
    a = p.parse_args()
    config = cli_config(p, a.config)
    if a.target not in config["targets_pct"]:
        p.error(f"--target must be one of {config['targets_pct']}")
    run(a.out, a.target, a.gamma, config=config)
