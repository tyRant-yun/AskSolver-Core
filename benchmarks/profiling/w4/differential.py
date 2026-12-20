"""GPU differential against the actual discounted packed image, including padded lanes."""
import argparse
from array import array
from contextlib import closing
from ctypes import c_uint16
from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]/"cuda/worker"))
from game import check
from driver import BudgetedDriver, F, U
from monitor import Watch
from discount import image
from w4_reach import PTX, SOURCE, ENTRY
import json

ARITIES = [1, 2, 3, 4, 5, 9]
REFERENCE = SOURCE.with_name("packed.ptx")


def case(d, reference, candidate, width):
    rng = Random(width)
    edges, starts, reach, regrets, mapping, inverse = [], [], [], [], [], []
    parents = len(ARITIES)*3
    cursor = parents*width
    for arity in ARITIES:
        for mode in ("copy","all-negative","mixed"):
            slot = len(starts)
            starts.append(len(edges)//5)
            reach.extend(rng.random() for _ in range(width))
            valid = [h for h in range(width) if (h+slot)%7]
            pitch = len(valid)
            live = {h:i for i,h in enumerate(reversed(valid))}
            inverse.extend(live.get(h,65535) for h in range(width))
            mapping.extend([len(regrets), pitch | (slot<<16)])
            for action in range(arity):
                edges.extend([slot*width, cursor, 0xffffffff if mode=="copy" else action,
                              0, arity | (slot<<8)])
                cursor += width
                for h in range(pitch):
                    x = rng.uniform(-1, 2)
                    regrets.append(-abs(x) if mode=="all-negative" else x)
    # Sentinels catch over-writes even at the tail. A missing child leaves -7.
    reach += [-7.]*(cursor-len(reach)) + [-11.]*64
    old, new = (d.upload(F, reach) for _ in range(2))
    e, r, inv, m = d.upload(U,edges), d.upload(F,regrets), d.upload(c_uint16,inverse), d.upload(U,mapping)
    d.launch(d.invocation(reference,width,len(edges)//5,old,e,r,U(width),U(1),inv,m,U(0)))
    d.launch(d.invocation(candidate,width,parents,new,e,r,U(width),inv,m,d.upload(U,starts)))
    d.sync()
    a, b = (array("f",d.read(p,len(reach))) for p in (old,new))
    check(a.tobytes()==b.tobytes() and a[-64:]==array("f",[-11.]*64)
          and a[:parents*width]==array("f",reach[:parents*width])
          and all(isfinite(v) and 0<=v<=1 for v in a[parents*width:cursor]),"child differential")
    return dict(width=width, parents=parents, children=len(edges)//5, matched=(cursor-parents*width),
                digest=sha256(a.tobytes()).hexdigest())


def run(out):
    check(not out.exists(), "fresh proof required")
    start = perf_counter()
    def poll():
        check(perf_counter()-start<90, "timeout")
    old, new = image(REFERENCE), PTX.read_bytes()
    with closing(Watch(poll)) as watch, closing(BudgetedDriver()) as d:
        d.budget = min(d.budget, watch.limit)
        ref = d.function(d.module_data(old), "propagate")
        trial = d.function(d.module_data(new), ENTRY)
        rows = [case(d,ref,trial,width) for width in (451,671)]
        watch.check()
    result = dict(reference=sha256(old).hexdigest(), candidate=sha256(new).hexdigest(),
                  source=sha256(SOURCE.read_bytes()).hexdigest(), arities=ARITIES, cases=rows)
    with out.open("x", encoding="utf-8") as fp:
        json.dump(result,fp,indent=2)
    print(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
