"""Read public-fixture archives locally. Export aggregate strategy distances only."""
from hashlib import sha256
from math import fsum
from statistics import median
import json
from pathlib import Path
import sys


def compare(old, new, masses):
    if not len(old)==len(new)==len(masses)>0 or min(masses)<0 or not fsum(masses):
        raise ValueError("root dimensions")
    def weighted(seq):
        return fsum(w*x for w,x in zip(masses,seq,strict=True))/fsum(masses)
    def aggregate(rows):
        return [weighted(col) for col in zip(*rows,strict=True)]
    def distance(a,b):
        return fsum(abs(x-y) for x,y in zip(a,b,strict=True))/2
    a,b=aggregate(old),aggregate(new)
    per_hand=[distance(x,y) for x,y in zip(old,new,strict=True)]
    return dict(hands=len(masses),joint=fsum(masses),gamma2=a,gamma3=b,
                aggregate_tv=distance(a,b),weighted_hand_tv=weighted(per_hand),
                median_hand_tv=median(per_hand),hands_over_10pp=sum(x>.10 for x in per_hand),
                max_hand_tv=max(per_hand))


def inspect(src):
    sys.path.insert(0,str(src/"benchmarks/profiling"))
    import w4_pairs as qa
    from reader import strategy
    from game import Game, Tree, compatible, check
    result={}
    for board in qa.BOARDS:
        game=Game(qa.spec(board))
        tree=Tree(game)
        masses=[w*m for w,m in zip(game.weights[0],
                compatible(*game.masks,game.weights[1]),strict=True)]
        data=[]
        for label in qa.LABELS:
            job=src/"target/w4-confirm"/f"{board}-{label}"
            _,evidence=qa.inspect(job,board,label)
            check(evidence["passed"],"unverified root")
            with (job/"policy.rlp").open("rb") as f:
                bank=qa.read(job/"bank-digests.json")
                check(sha256(f.read(tree.units[0]*4)).hexdigest()==bank["banks"][0],
                      "trunk checksum")
                check(sha256(bytes.fromhex("".join(bank["banks"]))).hexdigest()
                      ==qa.read(job/"tts.json")["strategy"],"unbound root bank")
                rows=strategy(f,tree,[0],0,0,tree.trunk[0])
            page=qa.read(job/"root.json")["page"]["rows"]
            check(rows[:100]==[r["strategy"] for r in page],"root page mismatch")
            data.append(rows)
        a,b,c,d=data
        check(a==d and b==c,"unstable root")
        result[board]=compare(a,b,masses)
    return result


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]).resolve()), indent=2,allow_nan=False))
