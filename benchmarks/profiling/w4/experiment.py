"""Run isolated W4 pilots. Fixed-work equivalence is required before full reach TTS."""
import argparse
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from framework.tts_run import ABBA, PROFILING, TARGET, prepare_host, run_job, snapshot, w2_backend
from framework.experiment_config import DEFAULT, cli_config, load, w4_checkpoints
from game import DCFR, check
from menus import digest, read, write
from verify_tts import first_hit, quality, query, timing, timeline


def configure(mode):
    check(mode in ("base", "quartic", "reach", "reach-cubic"), "unknown experiment")
    new, env = w2_backend()
    env["W4_MODE"] = mode
    script = PROFILING / "w2/worker.py" if mode == "base" else HERE / "worker.py"
    algorithm = DCFR
    if mode.startswith("reach"):
        from differential import PTX, SOURCE, REFERENCE, image, sha256, ARITIES
        p = read(TARGET/"w4-proof.json")
        check(p["reference"] == sha256(image(REFERENCE)).hexdigest()
              and p["candidate"] == digest(PTX) and p["source"] == digest(SOURCE)
              and p["arities"] == ARITIES and [c["width"] for c in p["cases"]] == [451,671]
              and all(c["matched"] == c["width"]*72 and c["parents"]==18 for c in p["cases"]),
              "unverified reach differential")
        env["W4_REACH_SHA"] = p["candidate"]
    if mode == "quartic":
        from w4_discount import ALGORITHM
        algorithm = ALGORITHM
    elif mode == "reach-cubic":
        from w3_discount import ALGORITHM
        algorithm = ALGORITHM
    return new, script, env, algorithm


def run(folder, mode, fixed, config=None):
    config = load() if config is None else config
    timings = prepare_host()
    new, script, env, algorithm = configure(mode)
    cards = config["boards"][config["primary_board"]]
    points = config["fixed_checkpoints"] if fixed else w4_checkpoints(config)
    target = None if fixed else config["comparison_target_pct"]

    def check_root(page, manifest):
        query(page, manifest, (folder / "input.json").read_bytes(), board=cards)

    job = run_job(folder, config, cards, points, target, script, env, algorithm,
                  check_root=None if fixed else check_root)
    audit, s, r, t, sig = job.audit, job.status, job.receipt, job.timeline, job.signature
    curve = r["schedule"]["curve"]
    rounds = [x["rounds"] for x in curve]
    check(t["graph"]["entries"] == {"new":[882,889056]} and r["algorithm"] == algorithm
          and r["gpu"] == curve[-1] and s["iterations"] == rounds[-1]
          and s["stop"] == r["stopReason"], "backend, schedule or final receipt")
    timeline(t, rounds, r)
    fp64 = quality(audit, curve[-1])
    row = dict(mode=mode, train_s=r["gpu"]["train_s"], rounds=s["iterations"],
               half_pct=audit["half_pct"], strategy=sig["strategySha256"], pre=job.before,
               post=snapshot(), peak_MiB=s["localPeak"]/2**20, peak_C=r["memory"]["peak_temp"],
               stop=s["stop"], algorithm=algorithm, input_sha256=s["inputSha256"],
               kernel=new, launcher=digest(Path(__file__)), worker=digest(script),
               build=r["buildSha256"], solve_s=s["end_to_end_s"],
               phases=timings(dict(status=s, receipt=r, audit=audit), t))
    if mode.startswith("reach"):
        row["reach"] = read(folder/"reach.json")
        check(row["reach"]["sha256"] == env["W4_REACH_SHA"], "unbound reach graph")
    if fixed:
        check(rounds==points and s["stop"]=="iteration-limit", "fixed-work schedule")
        write(folder/"metrics.json",row)
    else:
        hit = first_hit(curve, target, s["stop"], points)
        row.update(target_pct=target, query_s=job.query_s, tts_s=job.tts_s,
                   passed=hit is not None and fp64 <= target)
        timing(row,s,audit)
        write(folder/"tts.json",row)
        if not row["passed"]:
            raise SystemExit("target missed")
    print(row["rounds"], row["half_pct"], row["train_s"], row.get("tts_s"), flush=True)
    return row, r, audit, sig


def fixed_work(out, config=None):
    config = load() if config is None else config
    out.mkdir(exist_ok=False)
    rows = []
    for name in ABBA:
        row,r,audit,sig = run(out/name, "base" if name[0]=="A" else "reach", True, config)
        values = [[x[k] for k in ("bb_ev","sb_ev","bb_br","sb_br","half_pct")]
                  for x in [*r["schedule"]["curve"],audit]]
        key = (row["input_sha256"], r["device"]["uuid"], row["algorithm"], sig["banks"], values)
        if not rows:
            reference = key
        check(reference == key, "policy or value differential failed")
        rows.append(row)
    a,b,c,d = rows
    check(a["build"]==d["build"]!=b["build"]==c["build"], "variant identity")
    saved = 100*(1-mean((b["train_s"],c["train_s"]))/mean((a["train_s"],d["train_s"])))
    write(out/"summary.json",dict(rows=rows, saved_pct=saved))
    print("fixed work train saved %", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["quartic","fixed","reach","reach-cubic"])
    p.add_argument("out", type=Path)
    p.add_argument("--proof", type=Path)
    p.add_argument("--config", type=Path, default=DEFAULT)
    a = p.parse_args()
    config = cli_config(p, a.config)
    if a.mode == "fixed":
        fixed_work(a.out, config)
    else:
        if a.mode.startswith("reach"):
            from w4_reach import PTX
            check(a.proof, "requires a winning reach comparison")
            proof = read(a.proof)
            check(proof["saved_pct"] > 0 and
                  all(proof["rows"][i]["reach"]["sha256"] == digest(PTX) for i in (1, 2)),
                  "requires a winning reach comparison")
        run(a.out, a.mode, False, config)
