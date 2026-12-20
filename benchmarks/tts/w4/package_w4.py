"""Build the W4 source supplement from an explicit allowlist. Never bundle raw receipts."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from package import bundle

SOURCES = """w4_discount.py test_w4_discount.py w4_pairs.py test_w4_pairs.py
w4_reach.py test_w4_reach.py w4/experiment.py w4/paired.py w4/differential.py
w4/worker.py""".split()
FILES = """README.md paper.zh-CN.md verify.py export.py analyze.py test_w4.py plot.py results/elapsed.svg
root_review.py research.zh-CN.md
package_w4.py results/measurements.json results/Qs9s4h.json results/8h7d2c.json""".split()


def make(src, dest):
    with TemporaryDirectory() as tmp:
        base=Path(tmp)/"base.zip"
        bundle(src,base)
        with ZipFile(base) as z:
            contents={n:z.read(n) for n in z.namelist() if n!="SHA256SUMS"}
    names=["benchmarks/profiling/"+k for k in SOURCES]+[
        "cuda/worker/kernels/propagate_w4.cu", "cuda/worker/kernels/propagate_w4.ptx"
    ]
    contents.update({n:(src/n).read_bytes() for n in names})
    contents.update({"benchmarks/tts/w4/"+n:(HERE/n).read_bytes() for n in FILES})
    contents["SHA256SUMS"]="".join(f"{sha256(data).hexdigest()}  {name}\n"
                        for name,data in sorted(contents.items())).encode()
    with ZipFile(dest,"x",compression=ZIP_DEFLATED) as z:
        for name,data in sorted(contents.items()):
            data.decode("utf-8")
            z.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)
    with ZipFile(dest) as z:
        for line in z.read("SHA256SUMS").decode().splitlines():
            expected,name=line.split("  ",1)
            if sha256(z.read(name)).hexdigest()!=expected:
                raise ValueError("archive mismatch")
    print("W4",len(contents),sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    make(args.source,args.destination)
