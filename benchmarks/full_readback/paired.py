"""Paired persisted Full reader test, no solving/GPU/API. See README."""
import argparse
import json
import os
from pathlib import Path
import random
from itertools import combinations
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

def fixture(directory, widths):
    from cuda.worker.game import DECK
    from study.test_evaluate import spot
    from study.test_stream_eval import fixture as freeze
    from study.parallel_full import save
    spec = spot("jam")
    for street in ("flop", "turn"):
        spec["streetMenus"][street][0]["bet"] = "50%"
    combos = [a+b for a, b in combinations([c for c in DECK if c not in spec["board"]], 2)]
    rng = random.Random(501)
    spec["ranges"] = [{hand: 1 for hand in rng.sample(combos, n)} for n in widths]
    raw, archive = directory/"frozen.rlp", directory/"full.rls"
    receipt = save(raw, freeze(raw, spec), archive, workers=1)
    return archive, receipt

def run(base, candidate, directory, widths, repeats):
    archive, receipt = fixture(directory, widths)
    digest = receipt["manifestSha256"]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    ts = {"base": [], "candidate": []}
    outputs = []
    for i in range(repeats+1):
        order = (("base", base), ("candidate", candidate))
        for label, root in (order if i % 2 == 0 else reversed(order)):
            t = perf_counter()
            result = subprocess.check_output(
                [sys.executable, "-B", "-m", "study.view", str(archive), digest, "evaluate"],
                cwd=root, env=env, timeout=60)
            elapsed = perf_counter()-t
            outputs.append(json.loads(result))
            if i:
                ts[label].append(round(elapsed, 6))
    if not all(r == outputs[0] for r in outputs):
        raise ValueError("different EV, BR or NashConv; reject speed claim")
    verify = subprocess.check_output(
        [sys.executable, "-B", "-m", "study.storage", "verify", str(archive), digest, "--semantic"],
        cwd=candidate, env=env, timeout=60)
    return dict(widths=widths, publicNodes=receipt["nodes"], archiveBytes=archive.stat().st_size,
                manifestSha256=digest, freshProcessSeconds=ts,
                medianSeconds={k: median(v) for k, v in ts.items()}, result=outputs[0],
                verification=json.loads(verify))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("--repeats", default=7, type=int, choices=range(3, 13))
    args = p.parse_args()
    candidate = Path(__file__).resolve().parents[2]
    baseline = args.baseline.resolve()
    if candidate == baseline or not (baseline/"study"/"view.py").is_file():
        p.error("pass an independent baseline checkout")
    sys.path.insert(0, str(candidate))
    with TemporaryDirectory() as tmp:
        results = []
        for widths in ((20, 24), (80, 96)):
            out = Path(tmp)/str(widths[0])
            out.mkdir()
            results.append(run(baseline, candidate, out, widths, args.repeats))
    print(json.dumps(results, indent=2, allow_nan=False))
