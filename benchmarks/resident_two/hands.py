"""Reach-weighted numerical audit. Return aggregate error only, never private hands."""
from rules import shape,check
from math import fsum
import judge


class Hands:
    def __init__(self,e,solver):
        self.gpu=[]
        self.rows=[]
        self.pull=e.pull
        self.e=e
        self.solver=solver
        def pull(p,n):
            data=self.pull(p,n)
            if p.value==solver.val.value:self.gpu.append(data)
            return data
        e.pull=pull

    def restore(self):
        self.e.pull=self.pull
        check(len(self.gpu)==4,'two seats by EV / BR')

    def compare(self,t,masks,seat,weights,avg,frontier):
        pair=self.rollback(t,masks,seat,weights,avg,frontier)
        masses=shape.compatible(masks[seat],masks[1-seat],self.solver.w[1-seat])
        for k,values in enumerate(pair):
            item=[]
            for raw,y,w,m in zip(self.gpu[2*k+seat],values,self.solver.w[seat],masses,strict=True):
                if m*w:item.append((abs(raw-y)/m/100,w*m/self.solver.joint,y/m/100))
            item.sort()
            check(abs(fsum(z[1] for z in item)-1)<1e-8,'root probability')
            acc=0.
            for p99,w,_ in item:
                acc+=w
                if acc>=.99:break
            check(item[-1][0]<.001,'hand-level audit')
            self.rows.append(dict(seat=['BB','SB'][seat],metric=['ev','br'][k],n=len(item),
                                  weighted_ev_bb=fsum(w*y for _,w,y in item),
                                  weighted_mae_bb=fsum(w*x for x,w,_ in item),
                                  weighted_p99_bb=p99,max_error_bb=item[-1][0]))
        return pair

    def run(self,audit,record,lines):
        scope=getattr(audit,'scope',vars(judge))
        self.rollback=scope['rollback']
        scope['rollback']=self.compare
        try:return audit.audit(self.solver,record,detail=lines)
        finally:scope['rollback']=self.rollback
