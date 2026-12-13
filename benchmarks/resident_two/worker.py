from watch import *
from rules import Tree,inputs,WIDTH,GIB
import kernels,time
from verify import verify


def train(folder,e,t,solver,rounds,tag,start):
    records=[]
    for r in sorted(set([x for x in (8,64,128,192) if x<rounds]+[rounds])):
        if r==rounds and not (t.bb==t.sb=='U'):
            from hands import Hands
            solver.hands=Hands(e,solver)
        rec=solver.run(r)
        if hasattr(solver,'hands'):solver.hands.restore()
        print(r,*[round(rec[k],7) for k in ('bb_ev','half_pct','train_s','eval_s')],flush=True)
        records.append(rec)
    write(folder/'curve.csv',records)
    a=now()
    verify(e,t,solver,rec,folder,tag)
    rec.update(audit_s=now()-a,end_s=now()-start)
    print('verified',rec['fp64_ev'],rec['fp64_pct'],rec['max_delta'],rec['end_s'])
    write(folder/'result.json',rec)


def main(folder):
    start=now()
    bb,sb,half,rounds,tag=folder.name.split('-')
    t=Tree(bb,sb,int(half))
    rounds=int(rounds)
    board,masks,w=inputs()
    check(board==[26,21,0],'board')
    t.layouts(masks,[c for c in range(52) if c not in board])
    kernels.generate(folder/'packed.ptx')
    import bind
    m=Watch(folder/'packed.ptx')
    try:
        plan=t.count(m.rows[0][0])
        write(folder/'plan.json',plan)
        print(folder.name,'need/free-cap/spare GiB',*[round(plan[k]/GIB,4) for k in ('needed','available','spare')])
        if not plan['admit']:return
        e=bind.Engine(folder.parent.parent/'compact-v1/rb',False,m)
        try:
            time.sleep(.25)
            m.check()
            m.baseline=m.stats[-1][1]
            print('static',e.static,'WDDM',m.stats[-1])
            solver=bind.Solver(e,t,e.initial)
            try:
                print('actual',e.d.bytes,'WDDM',m.stats[-1])
                m.arm(e.d.bytes['owned'])
                time.sleep(.16)
                m.check()
                write(folder/'allocated.json',dict(**e.d.bytes,pre_s=now()-start))
                if rounds:
                    train(folder,e,t,solver,rounds,tag,start)
                m.check()
            finally:
                m.owned=0
                solver.close()
        finally:e.d.close()
    finally:
        try:m.close()
        finally:write(folder/'monitor.json',m.result())


if __name__=='__main__':main(Path(sys.argv[1]))
