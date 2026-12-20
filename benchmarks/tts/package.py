"""Make a deterministic text-only source supplement from the W3 integration tree."""
from hashlib import sha256
import argparse
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

FILES = {
    "benchmarks/compact_menu": "source.json",
    "cuda/worker": """audit.py build.py discount.py driver.py fixtures.py game.py monitor.py
        native.cpp reader.py training.py worker.py SOURCES.md PROTOCOL.md""",
    "cuda/worker/kernels": """audit.ptx fold.ptx packed.ptx resident-flop-fixed.ptx
        resident-river-cfr-plus.ptx resident-river-traverse.ptx resident-turn-traverse.ptx
        tile.ptx showdown.cu showdown.ptx showdown_w2.cu showdown_w3.cu""",
    "benchmarks/sizing": """cases.py compile.py evaluate.py menus.py protocol.py runner.py
        seal.py selection.py telemetry.py values.py verify.py response.cpp usage.cpp
        examples/8h7d2c.profile.json""",
    "benchmarks/profiling": """check_showdown.py emit.py kernels.py ledger.py timing.py
        verify_tts.py verify_wide.py test_verify_tts.py w3_discount.py test_w3_discount.py
        v01/compare.py v01/micro.py v01/worker.py w2/bench.py w2/check.py w2/worker.py
        w3/tts.py w3/probe.py w3/worker.py w3/refine.py""",
}


def bundle(source, dest):
    items = {f"{d}/{name}": (source/d/name).read_bytes()
             for d,names in FILES.items() for name in names.split()}
    # The three gamma=2 runs preceded the new optional --gamma flag.
    original = source/"benchmarks/profiling/w3/tts_initial.py"
    if original.is_file():
        items["benchmarks/profiling/w3/tts_initial.py"] = original.read_bytes()
    for name in ("verify.py","test_verify.py","export.py","README.md","paper.zh-CN.md","package.py",
                 "plot.py","results/convergence.svg","results/input.json","results/measurements.json"):
        items["benchmarks/tts/"+name]=(Path(__file__).parent/name).read_bytes()
    items["SHA256SUMS"] = "".join(f"{sha256(data).hexdigest()}  {name}\n"
        for name,data in sorted(items.items())).encode()
    with ZipFile(dest,"x",compression=ZIP_DEFLATED) as archive:
        for name,data in sorted(items.items()):
            data.decode("utf-8")
            archive.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)
    print(len(items),sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    bundle(a.source,a.destination)
