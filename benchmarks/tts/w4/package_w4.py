"""Build the W4 source supplement from an explicit allowlist. Never bundle raw receipts."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from package import source_items, write_bundle

SOURCES = """w4_discount.py test_w4_discount.py w4_pairs.py test_w4_pairs.py
w4_reach.py test_w4_reach.py w4/experiment.py w4/paired.py w4/differential.py
w4/worker.py""".split()
FILES = """README.md paper.zh-CN.md verify.py export.py analyze.py test_w4.py plot.py results/elapsed.svg
root_review.py research.zh-CN.md
package_w4.py results/measurements.json results/Qs9s4h.json results/8h7d2c.json""".split()


def make(src, dest):
    contents = source_items(src)
    names=["benchmarks/profiling/"+k for k in SOURCES]+[
        "cuda/worker/kernels/propagate_w4.cu", "cuda/worker/kernels/propagate_w4.ptx"
    ]
    contents.update({n:(src/n).read_bytes() for n in names})
    contents.update({"benchmarks/tts/w4/"+n:(src/"benchmarks/tts/w4"/n).read_bytes() for n in FILES})
    write_bundle(contents, dest)
    with ZipFile(dest) as z:
        for line in z.read("SHA256SUMS").decode().splitlines():
            expected,name=line.split("  ",1)
            if sha256(z.read(name)).hexdigest()!=expected:
                raise ValueError("archive mismatch")
    print("W4",len(contents) + 1,sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    make(args.source,args.destination)
