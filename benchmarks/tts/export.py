"""Export a public-only W3 benchmark after checking local receipts."""
import argparse
from pathlib import Path
import sys
from hashlib import sha256

JOBS = [("standard",.1,2),("explore",.5,2),("deep",.03,2),("gamma3",.1,3),
        ("refined3",.1,3),("refined2",.1,2)]


def export(src, out):
    sys.path.insert(0,str(src/"benchmarks/profiling"))
    from verify_tts import verify, expected_input
    from menus import digest, read, write, check
    root = src/"target"
    jobs = []
    device = None
    for name, pct, gamma in JOBS:
        path = root/("w3-"+name)
        refined = name.startswith("refined")
        result = verify(path, gamma, refined)
        receipt = read(path/"receipt.json")
        tts = read(path/"tts.json")
        audit = read(path/"audit.json")
        check(result["target_pct"]==pct and tts["algorithm"]==receipt["algorithm"],"job assignment")
        device = device or receipt["device"]["uuid"]
        check(device == receipt["device"]["uuid"], "different devices")
        metrics = ("bb_ev","sb_ev","bb_br","sb_br","half_pct")
        curve = [{key:c[key] for key in (*metrics,"rounds","train_s")}
                 for c in receipt["schedule"]["curve"]]
        public = {k:tts[k] for k in ("algorithm","strategy","train_s","solve_s","query_s","tts_s",
                  "peak_C","peak_MiB","target_pct","passed","kernel","launcher","worker","phases","stop")}
        public.update(name=name, gamma=gamma, curve=curve, root_rows=result["root_query_rows"],
                      refinement=digest(src/"benchmarks/profiling/w3/refine.py") if refined else None,
                      build=receipt["buildSha256"], nodes=receipt["publicNodes"],
                      audit={k:audit[k] for k in metrics}, input_sha256=sha256(expected_input()).hexdigest(),
                      root_page_sha256=digest(path/"root.json"))
        jobs.append(public)
    p = root/"w3-probe"
    proof,events = read(p/"proof.json"),read(p/"events.json")
    check(proof["cases"] == read(root/"w2-proof.json")["cases"],"differential")
    for case in events["cases"]:
        check(any(all(c[k]==case[k] for k in ("hero","opponent","seat","sha256"))
                  for c in proof["cases"]), "unverified timing")
    data = dict(format="riverline-tts/1", jobs=jobs, proof=proof, events=events["cases"])
    out.mkdir(exist_ok=False,parents=True)
    (out/"input.json").write_bytes(expected_input())
    write(out/"measurements.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="W3 integration tree")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    export(a.source.resolve(), a.out)
