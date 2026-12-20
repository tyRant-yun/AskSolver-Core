"""Check the universal W3 candidate against tile before paired GPU microtiming."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "w2"))
from bench import verified, check_proof, TARGET, board, synthetic, write, check, digest
from compare import read, snapshot
from check import IMAGE, WORKER, LIB, compile_source, run, spots
from check_showdown import kernel_images
from micro import run as measure

SOURCE = WORKER/"kernels/showdown_w3.cu"


def build():
    data = compile_source(SOURCE.read_text(encoding="ascii"), LIB).encode("ascii")
    check(sha256(data).hexdigest()=="8f33040d46298163cc03d24827616e1426d45bae46744ea5d6400e00ed3120f6",
          "unexpected W3 build")
    return data


def main(out):
    base = verified(TARGET/"v01-checked.json")
    w2 = check_proof(TARGET/"w2-proof.json",base)
    code = build()
    refs = {"V01":kernel_images(WORKER/"kernels"), "W2":IMAGE.read_bytes()}
    check(sha256(refs["V01"]).hexdigest()==base and sha256(refs["W2"]).hexdigest()==w2, "PTX drift")
    out.mkdir(parents=True,exist_ok=False)
    panel = list(spots(None)) + [synthetic(board(), a,b) for a,b in
                                 ((671,451),(671,672),(512,513),(1176,1176))]
    cases = []
    for spot in panel:
        pair = run(spot, code)
        print("equal",pair[0]["hero"],pair[0]["opponent"],flush=True)
        cases.extend(pair)
    check(cases==read(TARGET/"w2-proof.json")["cases"], "changed outputs")
    write(out/"proof.json",dict(cases=cases,source=digest(SOURCE),measured=sha256(code).hexdigest(),
                                base=base,w2=w2))
    before = snapshot()
    results = []
    for i in (0,8,9,11):
        label = "W2" if i==8 else "V01"
        for c in measure(panel[i],code,refs[label]):
            check(c["sha256"]==cases[2*i+c["seat"]]["sha256"],"timing output changed")
            c["reference"] = label
            c["reference_us"] = c.pop("v01_us")
            c["candidate_us"] = c.pop("w2_us")
            results.append(c)
    write(out/"events.json",dict(before=before,after=snapshot(),cases=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
