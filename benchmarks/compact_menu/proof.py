from pathlib import Path
import sys
from shape import *
from guard import Monitor,write
from resident import Engine,Solver
from time import perf_counter as now


from judge import Judge

def solve(e,tree,w,counts,turn=None,river=None):
    print('plan',tree.nodes,tree.state,tree.workspace,tree.estimate,tree.raises,flush=True)
    s = Solver(e,tree,w,turn,river)
    try:
        for t in counts:
            r=s.run(t)
            print(r,flush=True)
        print(Judge(e).audit(s,r,direct=tree.street==2),flush=True)
    finally:s.close()


def main(folder):
    m = Monitor()
    try:
        e = Engine(folder.parent/'rb',False,m)
        try:
            w = block(e.masks,condition(e.masks,e.initial,'XX'),42)
            r = block(e.masks,w,38)
            solve(e,Tree(e.widths,lambda *args: WIDE,2),r,[1,32,128],42,38)
            solve(e,Tree(e.widths,lambda st,s,l: WIDE if st==1 else BASE,1),w,[1,32,128],42)
            solve(e,Tree(e.widths,lambda st,s,l: BASE,0),e.initial,[1,4])
        finally:e.d.close()
    finally:
        m.close()
        write(folder/'monitor.json',m.result())


if __name__=='__main__': main(Path(sys.argv[1]))
