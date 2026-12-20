"""Rebuild the separate W2 image and compare with tile, including both dispatch boundaries."""
import argparse
from pathlib import Path
import sys
from hashlib import sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v01"))
from compare import verified
from check_showdown import WORKER, check, spots, run, public_spot, synthetic, write, TILE_SHA256
from emit import LIB, compile_source
from menus import digest

TARGET = HERE.parents[2] / "target"
IMAGE = TARGET / "w2-build/showdown.ptx"
SOURCE = WORKER / "kernels/showdown_w2.cu"


def board():
    return dict(public_spot(), board=["Qs", "9s", "4h"])


def build():
    data = compile_source(SOURCE.read_text(encoding="ascii"), LIB).encode("ascii")
    IMAGE.parent.mkdir(exist_ok=True)
    if not IMAGE.exists():
        with IMAGE.open("xb") as f:
            f.write(data)
    check(IMAGE.read_bytes() == data, "stale W2 image")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--proof", required=True, type=Path)
    args = p.parse_args()
    check(not args.out.exists(), "choose fresh output")
    base = verified(args.proof)
    data = build()
    panel = list(spots(None)) + [synthetic(board(), a, b) for a,b in
                                 ((671,451), (671,672), (512,513), (1176,1176))]
    cases = []
    for cfg in panel:
        rows = run(cfg, data)
        cases.extend(rows)
        print(cfg["board"], rows[0]["hero"], rows[0]["opponent"], "OK", flush=True)
    write(args.out, dict(reference=TILE_SHA256, base=base, source=digest(SOURCE),
                         new=sha256(data).hexdigest(), cases=cases))
