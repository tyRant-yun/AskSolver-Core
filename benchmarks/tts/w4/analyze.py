"""Exact arithmetic attribution for two repeated runs, not a causal estimate."""
from statistics import mean
from math import fsum
from verify import HERE, verify


def weights(t, start_gamma, horizon=None):
    """Time coefficients only. Actual strategy mass also depends on own reach."""
    if horizon is not None and not 0 < t <= horizon:
        raise ValueError("schedule horizon")
    w = [1.0] * t
    for i in range(t-1,0,-1):
        gamma = start_gamma if horizon is None else start_gamma - 5*i/horizon
        w[i-1] = w[i] * (i/(i+1))**gamma
    total=fsum(w)
    return [x/total for x in w]


def swing(row):
    def contributions(point):
        # Cbb are converted before export. Root pot = 20 bb.
        return [(point[s+"_br"]-point[s+"_ev"])*50/20 for s in ("bb","sb")]
    points = {p["rounds"]:p for p in row["curve"]}
    prev,now = map(contributions,(points[192],points[224]))
    return dict(before=prev,after=now,delta=[b-a for a,b in zip(prev,now)])


def attribution(rows):
    if not all(r["passed"] for r in rows):
        return None

    def summarize(pair):
        n = mean(r["rounds"] for r in pair)
        train = mean(r["train_s"] for r in pair)
        tts = mean(r["tts_s"] for r in pair)
        return n, train/n, tts-train, tts

    a,b,c,d = rows
    n0,u0,o0,t0 = summarize((a,d))
    n1,u1,o1,t1 = summarize((b,c))
    by_rounds = (n0-n1)*(u0+u1)/2
    by_rate = (u0-u1)*(n0+n1)/2
    by_other = o0-o1
    if abs(t0-t1-by_rounds-by_rate-by_other) > 1e-8:
        raise ArithmeticError("inconsistent decomposition")
    return dict(old_rounds=n0,new_rounds=n1,old_ms=1000*u0,new_ms=1000*u1,
                rounds_s=by_rounds, rate_s=by_rate, other_s=by_other,total_s=t0-t1)


if __name__=="__main__":
    data = verify(HERE/"results")
    for board,rows in data["panel"].items():
        stats = attribution(rows)
        print(board, stats)
        for r in rows[:2]:
            print(board, r["label"], swing(r))
        if stats:
            candidate = [rows[1],rows[2]]
            train = mean(r["train_s"] for r in candidate)
            other = mean(r["tts_s"] for r in candidate)-train
            print("nontraining s",other,"round budget at 30s",
                  (30-other)*1000/stats["new_ms"])
            print("mean phases s", {k:mean(r["phases"][k] for r in candidate)
                                     for k in candidate[0]["phases"]})
    print("quartic",swing(data["pilots"]["quartic"]))
    for start,n in [(2,None),(3,None),(4,None),(15,768),(30,768)]:
        w=weights(224,start,n)
        print("gamma start",start,"horizon",n,"mass 193-224",fsum(w[192:]))
