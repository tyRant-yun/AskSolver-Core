"""Recompute W4 quality, repeated times and a separate fixed-work comparison offline."""
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
POINTS = [64,96,128,160,192,224,256,288,320,352,384,416,448,464,480,496,512,544,576,640,704,768]
ORDER = ["A1","B1","B2","A2"]
INPUTS = {"Qs9s4h":"15c2931cb7fdecc143ad19c45ffe5f760b2caaa42e829fe8cccbf7fbff3c7835",
          "8h7d2c":"ece4b04eba379687d50eece9f9f5695870b365ffa5427c5ed306e08b8cf36178"}
W2 = "22e254b6b6ec01c920cec8ea11876a50f3e0c987a7f72aa857d7fa33f008a3a9"
REACH = "616c823c28732d14c04ab2a82c32917fee183bfc0b22996147d34b4ba138cbda"
FIELDS = ("bb_br","sb_br","bb_ev","sb_ev")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def quality(values):
    require(all(isfinite(values[k]) for k in FIELDS), "finite payoffs")
    require(abs(values["bb_ev"] + values["sb_ev"]) < 5e-4, "zero sum")
    pct = (values["bb_br"] + values["sb_br"]) * 50 / 20
    require(0 <= pct and abs(values["half_pct"] - pct) < 1e-12, "half NashConv")
    return pct


def inspect(row, board, gamma, reach=False, fixed=False):
    require(row["input_sha256"] == INPUTS[board] and row["kernel"] == W2
            and row["algorithm"] == f"alternating-dcfr-1.5-0-{gamma}-f32/1"
            and row["nodes"] == 1150908, "experiment identity")
    require(0 < row["peak_MiB"] <= 10240 and row["peak_C"] < 83, "device limit")
    if reach:
        require(row["reach"] == dict(sha256=REACH, descriptor_bytes=34864,
                old_launches=1568, launches=1568, parent_rows=1708336, edge_rows=3913728),
                "reach coverage")
    else:
        require("reach" not in row, "unexpected reach variant")
    curve, audit = row["curve"], row["audit"]
    points = [16,32] if fixed else POINTS
    require(curve and [c["rounds"] for c in curve] == points[:len(curve)], "checkpoint order")
    elapsed = 0
    for c in curve:
        require(elapsed < c["train_s"], "cumulative train time")
        elapsed = c["train_s"]
        if quality(c) <= .1 and not fixed:
            require(c is curve[-1], "late stop")
    last = curve[-1]
    gap = quality(audit)
    require(abs(audit["bb_ev"]+audit["sb_ev"]) < 1e-7 and
            all(abs(audit[k]-last[k]) < 2e-4 for k in FIELDS), "independent FP64 audit")
    require(row["rounds"] == last["rounds"] and row["train_s"] == elapsed
            and row["half_pct"] == audit["half_pct"], "final point")
    require(0 < row["device_ms_per_round_median"] and elapsed <= row["phases"]["training_s"]
            and all(isfinite(v) and v >= 0 for v in row["phases"].values())
            and isclose(sum(row["phases"].values()), row["solve_s"]), "phase accounting")
    if fixed:
        require(row["rounds"] == 32 and row["stop"] == "iteration-limit" and "tts_s" not in row,
                "fixed work cannot establish TTS")
        return
    hit = quality(last) <= .1
    require(row["target_pct"] == .1 and row["root_rows"] == 100 and
            row["stop"] == ("gpu-checkpoint-target" if hit else "iteration-limit") and
            (hit or row["rounds"] == points[-1]) and row["passed"] is (hit and gap <= .1),
            "stop or quality")
    require(0 < row["query_s"] and -1e-6 <= row["tts_s"]-row["solve_s"]-row["query_s"] < .1,
            "first query clock")


def reduction(rows, field):
    a,b,c,d = [r[field] for r in rows]
    old,new = mean([a,d]),mean([b,c])
    return old,new,100*(1-new/old)


def paired(rows, board, fixed=False):
    require([r["label"] for r in rows] == ORDER, "ABBA")
    for i,r in enumerate(rows):
        b = i in (1,2)
        inspect(r, board, 2 if fixed or not b else 3, fixed and b, fixed)
    a,b,c,d = rows
    require(a["build"] == d["build"] != b["build"] == c["build"], "build identity")
    if fixed:
        require(all(r["strategy"]==a["strategy"] and r["audit"]==a["audit"]
                    and [tuple(c[k] for k in FIELDS) for c in r["curve"]] ==
                        [tuple(c[k] for k in FIELDS) for c in a["curve"]] for r in rows),
                "policy or payoff changed")
    elif not all(r["passed"] for r in rows):
        return None
    else:
        for first,second in ((a,d),(b,c)):
            require(first["strategy"]==second["strategy"] and first["rounds"]==second["rounds"]
                    and first["audit"]==second["audit"], "repeatability")
    return reduction(rows, "train_s" if fixed else "tts_s")


def verify(folder, *, interrupted_only=False):
    data = json.loads((folder/"measurements.json").read_bytes())
    require(data["format"]=="riverline-w4/1" and data["points"] == POINTS
            and set(data["panel"])==set(INPUTS), "panel plan")
    first = data["interrupted"]
    require([r["label"] for r in first]==ORDER and first[-1]["failure"]=="free memory guard"
            and first[-1]["spent_s"]>0 and "tts_s" not in first[-1],"interrupted panel")
    for r in first[:3]:
        inspect(r,"Qs9s4h",2 if r["label"]=="A1" else 3)
    require(first[1]["strategy"] == first[2]["strategy"] and first[1]["audit"] == first[2]["audit"]
            and first[1]["build"] == first[2]["build"], "pilot repeatability")
    p = data["differential"]
    require(p["candidate"] == REACH and p["arities"]==[1,2,3,4,5,9] and
            p["reference"] == "20b8ac76911457c8810f677c26328149463a62605e4b6be85e1435221009e36a"
            and [c["width"] for c in p["cases"]]==[451,671] and all(
            c["parents"]==18 and c["children"]==72 and c["matched"]==72*c["width"]
            for c in p["cases"]), "differential")
    for board,h in INPUTS.items():
        require(sha256((folder/(board+".json")).read_bytes()).hexdigest()==h, "input")
    if interrupted_only:
        print("Verified three complete runs, one rejection and the device differential. No paired mean.")
        return data
    for board in INPUTS:
        rows = data["panel"][board]
        stats = paired(rows,board)
        root = data["root_review"][board]
        a,b = root["gamma2"],root["gamma3"]
        require(root["hands"]==671 and root["joint"]==278548 and all(
                len(p)==3 and min(p)>=0 and isclose(sum(p),1,abs_tol=1e-12) for p in [a,b])
                and isclose(sum(abs(x-y) for x,y in zip(a,b))/2,root["aggregate_tv"])
                and 0 <= root["aggregate_tv"] <= root["weighted_hand_tv"] <= root["max_hand_tv"] <= 1,
                "invalid root aggregate")
        print(board, "means A s, B s, reduction %", stats)
        for r in rows:
            print(r["label"], r["rounds"], round(r["tts_s"],3), r["passed"])
    print("fixed work train A s, B s, reduction %", paired(data["fixed"],"Qs9s4h",True))
    require("quartic" in data["pilots"], "missing pilot")
    for name, row in data["pilots"].items():
        gamma = {"quartic":4,"reach":2,"reach-cubic":3}[name]
        inspect(row,"Qs9s4h",gamma,name.startswith("reach"))
        if name.startswith("reach"):
            base = data["panel"]["Qs9s4h"][gamma-2]
            require(row["strategy"] == base["strategy"] and row["audit"] == base["audit"],
                    "full solve changed policy")
        print(name, row["rounds"], row["tts_s"], row["passed"])
    print("Public W4 checks passed")
    return data


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path,nargs="?",default=HERE/"results")
    p.add_argument("--interrupted-only",action="store_true")
    args=p.parse_args()
    verify(args.path,interrupted_only=args.interrupted_only)
