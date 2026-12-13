"""Independent FP64 physical reach, root/exploitability and conditional line verifier."""
from array import array
import ctypes as C
from math import fsum
from pathlib import Path
import subprocess

from shape import HERE, block, check, compatible, joint


def build(path):
    subprocess.run(['g++','-std=c++20','-O3','-Wall','-Wextra','-Werror','-ffp-contract=off',
                    '-static','-shared',HERE/'judge.cpp','-o',path],check=True,timeout=45)


def policy(n,avg,width):
    rows = [avg[n.offset+a*width:n.offset+(a+1)*width] for a in range(len(n.edges))]
    total = list(map(fsum,zip(*rows)))
    return [[x/t if t else 1/len(rows) for x,t in zip(r,total)] for r in rows]


def forward(t,weights,avg):
    seen = {0:weights}
    for i,n in enumerate(t.trunk):
        if n.kind!='d':continue
        seat = n.seat
        for (_,child),mix in zip(n.edges,policy(n,avg,t.widths[seat]),strict=True):
            w = seen[i].copy()
            w[seat] = [x*y for x,y in zip(w[seat],mix)]
            seen[child] = w
    return seen


def rollback(t,masks,seat,weights,avg,frontier):
    v = 1-seat
    def visit(i):
        n = t.trunk[i]
        if n.kind=='c':return frontier[i]
        if n.kind=='f':
            a = n.amount*(-1 if n.seat==seat else 1)
            row = [a*x for x in compatible(masks[seat],masks[v],weights[i][v])]
            return row,row
        ev,br = zip(*(visit(j) for _,j in n.edges))
        if n.seat!=seat:
            return list(map(fsum,zip(*ev))),list(map(fsum,zip(*br)))
        mix = policy(n,avg,t.widths[seat])
        return ([fsum(x*y for x,y in zip(vals,q)) for vals,q in zip(zip(*ev),zip(*mix))],
                list(map(max,zip(*br))))
    return visit(0)


class Judge:
    def __init__(self,engine):
        self.lib = C.CDLL(str((engine.cache.parent/'audit.dll').resolve()))
        self.lib.audit.argtypes = [C.c_int]*6+[C.c_void_p]*13
        self.lib.audit.restype = C.c_int
        rank = array('I',(engine.cache/'rank.bin').read_bytes())
        cut = engine.widths[0]*1176
        self.ranks = [rank[:cut],rank[cut:]]
        self.masks = [array('Q',x) for x in engine.masks]

    def audit(self,solver,record,direct=False,detail=None):
        e,t = solver.e,solver.tree
        shift = len(t.trunk)
        meta,children = array('i'),array('i')
        for n in t.group:
            kind = {'c':-3,'s':-2,'f':-1,'d':n.seat}[n.kind]
            base = n.seat if n.kind=='f' else n.offset
            meta.extend((kind,base,len(n.edges),n.card,n.amount,len(children)))
            children.extend(j-shift for _,j in n.edges)
        top = e.pull(solver.avg[0],t.units[0]) if shift else None
        reach = forward(t,solver.w,top)
        starts = [i for i,_,_ in t.frontier] if shift else [0]
        roots = array('i',[t.trunk[i].edges[0][1]-shift for i in starts] if shift else [0])
        front = [{i:[[0.]*h for _ in range(2)] for i in starts} for h in t.widths]
        case = {}
        for g,c in enumerate(e.cards if shift else [solver.turn],1):
            cards = [solver.river] if t.street==2 else [r for r in e.cards if r!=c]
            pairs = array('i',(e.pair[tuple(sorted((c,r)))] for r in cards))
            dead = array('Q',[1<<c]+[(1<<c)|(1<<r) for r in cards])
            avg = e.pull(solver.avg[g],t.units[1])
            for s in (0,1):
                v = 1-s
                h,b = t.widths[s],t.widths[v]
                weights = array('d',(x for i in starts for x in reach[i][v]))
                ev,br = [array('d',[0])*(len(roots)*h) for _ in (0,1)]
                buffers = [self.masks[s],self.masks[v],dead,self.ranks[s],self.ranks[v],pairs,
                           meta,children,avg,roots,weights,ev,br]
                res = self.lib.audit(h,b,s,len(cards),len(roots),int(direct),
                                     *(x.buffer_info()[0] for x in buffers))
                check(res==0,'invalid strategy')
                for j,i in enumerate(starts):
                    for k,a in enumerate([ev,br]):
                        part = a[j*h:(j+1)*h]
                        dest = front[s][i][k]
                        for z,x in enumerate(part):dest[z]+=x/(45 if shift else 1)
                    if shift and c==42:
                        case[i,s] = ev[j*h:(j+1)*h]
        answer = []
        for s in (0,1):
            pair = rollback(t,e.masks,s,reach,top,front[s]) if shift else front[s][0]
            answer += [fsum(x*y for x,y in zip(solver.w[s],a))/solver.joint/100 for a in pair]
        check(abs(answer[0]+answer[2])<1e-7 and min(answer[1]-answer[0],answer[3]-answer[2])>-1e-8,
              'FP64 zero sum or BR')
        delta = max(abs(x-record[k]) for x,k in zip(answer,['bb_ev','bb_br','sb_ev','sb_br']))
        check(delta<.0002,('independent root mismatch',answer,delta))
        if detail is not None:
            for line,(i,_,pot) in t.line.items():
                if (line,0) not in solver.detail:continue
                w = block(e.masks,reach[i],42)
                total = joint(e.masks,w)
                if total<=0:continue
                entry = dict(line='/'.join('X' if not x else str(x/100) for x in line),
                             pot_bb=pot/100,reach_pct_qh=100*total/joint(e.masks,block(e.masks,solver.w,42)),
                             joint_pct=100*total/45/solver.joint)
                for s,name in enumerate(('BB','SB')):
                    ref = case[i,s]
                    gpu,raw = solver.detail[line,s]
                    check(max(abs(x-y) for x,y in zip(raw,w[1-s]))<1e-6,'turn physical reach')
                    cond = fsum(x*y for x,y in zip(w[s],ref))/total/100
                    gpu_ev = fsum(x*y*45 for x,y in zip(w[s],gpu))/total/100
                    check(abs(cond-gpu_ev)<.0005,'turn EV')
                    entry.update({name+'_positive':sum(x>0 for x in w[s]),name+'_weight':fsum(w[s]),
                                  name+'_ev':cond,name+'_delta':abs(cond-gpu_ev)})
                check(abs(entry['BB_ev']+entry['SB_ev'])<1e-7,'line zero sum')
                detail.append(entry)
        return dict(fp64_ev=answer[0],fp64_bb_br=answer[1],fp64_sb_br=answer[3],max_delta=delta)
