"""Compare fused versions at dispatch boundaries and at full width."""
import argparse
from pathlib import Path
from bench import check_proof
from check import board, synthetic, IMAGE, verified, write, WORKER, check
from compare import snapshot
from check_showdown import kernel_images
from micro import run
from hashlib import sha256

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    check(not args.out.exists(), "fresh destination required")
    base = verified(args.proof)
    new = check_proof(args.candidate, base)
    ref = kernel_images(WORKER/"kernels")
    img = IMAGE.read_bytes()
    check(sha256(ref).hexdigest() == base and sha256(img).hexdigest() == new, "image changed")
    before = snapshot()
    cases = []
    for h,v in [(671,451), (671,672), (1176,1176)]:
        cases.extend(run(synthetic(board(), h, v), img, ref))
    write(args.out, dict(base=base, new=new, before=before, after=snapshot(), cases=cases))
