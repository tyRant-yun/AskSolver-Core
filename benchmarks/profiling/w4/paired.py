"""Two public boards. Lock order, checkpoints and W2 backend before timing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "w3"))
import tts

BOARDS = {"Qs9s4h": ["Qs", "9s", "4h"], "8h7d2c": ["8h", "7d", "2c"]}
POINTS = [64,96,128,160,192,224,256,288,320,352,384,416,448,464,480,496,512,544,576,640,704,768]
ORDER = {"A1":2, "B1":3, "B2":3, "A2":2}


def batch(root):
    root.mkdir(exist_ok=False)
    plan = dict(boards=BOARDS, order=list(ORDER.items()), points=POINTS, target_pct=0.1,
                budget_s=90, budget_rounds=384, runner=sha256(Path(__file__).read_bytes()).hexdigest(),
                backend="W2", training=tts.digest(Path(tts.__file__)))
    tts.write(root/"plan.json", plan)
    for board in BOARDS:
        for label, gamma in ORDER.items():
            job = f"{board}-{label}"
            out = root/job
            tts.check(not (root/"STOP").exists() and not out.exists(), "cancelled or reused path")
            with (root/(job+".log")).open("xb") as stream:
                result = subprocess.run([sys.executable, "-B", __file__, str(root), "--job", job],
                                        stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                if not (out/"tts.json").is_file() or tts.read(out/"tts.json")["passed"] is not False:
                    raise RuntimeError(f"inspect {job}.log before continuing")
            r = tts.read(out/"tts.json")
            print(job, r["rounds"], r["passed"], r["tts_s"], flush=True)


def one(root, job):
    name, label = job.split("-")
    tts.POINTS = POINTS
    original = tts.board()
    tts.board = lambda: dict(original, board=BOARDS[name])
    tts.run(root/job, 0.1, ORDER[label])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--job", choices=[f"{b}-{k}" for b in BOARDS for k in ORDER])
    args = parser.parse_args()
    if args.job:
        one(args.root, args.job)
    else:
        batch(args.root)
