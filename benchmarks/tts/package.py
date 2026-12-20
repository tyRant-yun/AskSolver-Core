"""Make a deterministic text-only source supplement from the W3 integration tree."""
from hashlib import sha256
import argparse
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

FILES = {
    "benchmarks/compact_menu": "source.json",
    "benchmarks/framework": "experiment_config.py tts_run.py test_tts_config.py",
    "configs": "tts-v1.json README.md",
    "cuda/worker": """audit.py build.py discount.py driver.py fixtures.py game.py monitor.py
        native.cpp reader.py training.py worker.py SOURCES.md PROTOCOL.md""",
    "cuda/worker/kernels": """audit.ptx fold.ptx packed.ptx resident-flop-fixed.ptx
        resident-river-cfr-plus.ptx resident-river-traverse.ptx resident-turn-traverse.ptx
        tile.ptx showdown.cu showdown.ptx showdown_w2.cu showdown_w3.cu""",
    "benchmarks/sizing": """adaptation.py cases.py complete.py compile.py evaluate.py
        menus.py protocol.py runner.py
        seal.py selection.py telemetry.py usage.py values.py verify.py response.cpp usage.cpp
        examples/8h7d2c.profile.json""",
    "benchmarks/profiling": """activity.cpp activity.py bandwidth.cpp build_tools.py
        check_showdown.py emit.py kernels.py ledger.py timing.py
        verify_tts.py verify_wide.py test_verify_tts.py w3_discount.py test_w3_discount.py
        v01/compare.py v01/micro.py v01/worker.py w2/bench.py w2/check.py w2/events.py w2/worker.py
        w3/tts.py w3/probe.py w3/worker.py w3/refine.py w3/tts_initial.py""",
}


def source_items(source):
    items = {f"{d}/{name}": (source/d/name).read_bytes()
             for d,names in FILES.items() for name in names.split()}
    for name in ("verify.py","test_verify.py","export.py","README.md","paper.zh-CN.md","package.py",
                 "plot.py","results/convergence.svg","results/input.json","results/measurements.json"):
        items["benchmarks/tts/"+name]=(source/"benchmarks/tts"/name).read_bytes()
    return items


def write_bundle(items, dest):
    items = dict(items)
    items["SHA256SUMS"] = "".join(f"{sha256(data).hexdigest()}  {name}\n"
        for name,data in sorted(items.items())).encode()
    with ZipFile(dest,"x",compression=ZIP_DEFLATED) as archive:
        for name,data in sorted(items.items()):
            data.decode("utf-8")
            archive.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)


def bundle(source, dest):
    items = source_items(source)
    write_bundle(items, dest)
    print(len(items) + 1, sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    bundle(a.source,a.destination)
