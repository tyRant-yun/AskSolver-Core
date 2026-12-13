"""Dense two-bank CFR+ on pinned CUDA kernels. Descriptors, ranks and both banks stay on GPU."""
from array import array
import ctypes as C
from itertools import combinations
import json
import math
import struct
import sys
from time import perf_counter as now

from shape import LAB, SRC, MIB, check, inputs, joint, sha, verify

verify()
sys.path.insert(0,str(SRC/'benchmarks'))
from gpu_river_cfr_plus import BudgetedDriver
from gpu_river_resident import call,P,U,Q,F,Z
from gpu_river_graph import ScheduledStream


def ptr(p, b):
    return Q(p.value+b)


def ints(values):
    return array('I',values).tobytes()


class Engine:
    def __init__(self, cache, mono, monitor):
        self.monitor = monitor
        self.board,self.masks,self.initial = inputs(mono)
        self.widths = list(map(len,self.masks))
        self.cards = [c for c in range(52) if c not in self.board]
        self.pair = {pair:k for k,pair in enumerate(combinations(self.cards,2))}
        proof = json.loads((cache/'proof.json').read_bytes())
        check(proof['board']==self.board and proof['index']==sha(cache/'index.bin') and
              proof['rank']==sha(cache/'rank.bin'), 'lookup identity')
        self.cache = cache
        self.d = d = BudgetedDriver()
        d.budget = min(9*1024*MIB, d.free_at_start-1536*MIB,monitor.limit)
        check(d.budget>1024*MIB,'headroom')
        mods = {}
        for file,names in [('resident-river-traverse','propagate reduce_level'),
                           ('resident-river-cfr-plus','tick_round update_cfr_plus_counter'),
                           ('resident-turn-traverse','forward_cards'),
                           ('resident-flop-fixed','reduce_flop_cards'),
                           ('fold','fold_block'),('tile','parallel gather'),('audit','audit_br')]:
            path = (SRC/'cuda' if file.startswith('resident') else LAB)/(file+'.ptx')
            mods[file] = d.module(path)
            for name in names.split():
                setattr(self,name,d.function(mods[file],name))
        self.hand = [d.upload(Q,ms) for ms in self.masks]
        self.lookup = []
        self.fold_args = []
        with (cache/'index.bin').open('rb') as f:
            for s in (0,1):
                cols = []
                for _ in range(3):
                    n, = struct.unpack('<I',f.read(4))
                    cols.append(self.upload(f.read(n)))
                self.lookup.append(cols)
                a,b = self.masks[s], self.masks[1-s]
                pos = {m:i for i,m in enumerate(b)}
                index,offset,hero = [],[0],[]
                for i in range(52):
                    index.extend(j for j,m in enumerate(b) if m&(1<<i))
                    offset.append(len(index))
                for m in a:
                    hero.extend([(m&-m).bit_length()-1,m.bit_length()-1,pos.get(m,len(b))])
                self.fold_args.append([self.upload(ints(x)) for x in (hero,offset,index)])
            check(not f.read(),'extra rank bytes')
        self.static = d.bytes.copy()
        self.base = len(d.buffers)

    def upload(self, data):
        n = len(data)
        p = self.d.alloc(n)
        call('cuMemcpyHtoD_v2',[Q,P,Z],p,C.c_char_p(data),n)
        self.d.bytes['upload'] += n
        return p

    def pull(self, p, n):
        out = array('f',[0])*n
        call('cuMemcpyDtoH_v2',[P,Q,Z],P(out.buffer_info()[0]),p,n*4)
        self.d.bytes['diagnostic_readback'] += n*4
        return out

    def free(self):
        d = self.d
        d.sync()
        while len(d.buffers)>self.base:
            call('cuMemFree_v2',[Q],d.buffers.pop())
        d.bytes = self.static.copy()

    def sample(self):
        free,allmem = Z(),Z()
        call('cuMemGetInfo_v2',[C.POINTER(Z),C.POINTER(Z)],C.byref(free),C.byref(allmem))
        self.monitor.check()
        delta = self.d.free_at_start-free.value
        check(delta<10*1024*MIB and free.value>900*MIB,'free memory guard')
        return delta


class Solver:
    def __init__(self, e, tree, weights, turn=None, river=None):
        self.e,self.tree,self.w = e,tree,weights
        self.joint = joint(e.masks,weights)
        self.d = d = e.d
        self.turn,self.river = turn,river
        check(self.joint>0 and tree.widths==e.widths and (tree.street==0)==(turn is None),
              'input mismatch')
        check(tree.estimate<d.budget,'preflight budget exceeded')
        self.start = now()
        self.rounds = 0
        self.train_s = 0.
        self.stream = None
        self.peak = 0
        self.reg,self.avg = [],[]
        self.opp,self.own = [],[]
        self.ctr = d.zeros(1)
        for n in [tree.units[0]]+[tree.units[1]]*tree.groups:
            self.reg.append(d.zeros(n) if n else None)
            self.avg.append(d.zeros(n) if n else None)
        for s,n in enumerate(e.widths):
            x,y = d.zeros(tree.n*n),d.zeros(tree.n*n)
            d.write(F,x,weights[s])
            d.write(F,y,[1.]*n)
            self.opp.append(x)
            self.own.append(y)
        h = max(e.widths)
        self.val = d.zeros(tree.n*h)
        self.scratch = d.zeros(1024*(3*h+53)*4)
        self.train = [d.invocation(e.tick_round,1,1,self.ctr)]
        self.frozen = []
        for s in (0,1):
            # Descriptors common to all cards. Only blocker, payout and chance descriptors change.
            self.shared = {}
            trunk = self.part(s,0,tree.trunk,None) if tree.trunk else ([],[],[],[],[])
            groups = []
            for k,c in enumerate(e.cards if tree.trunk else [turn]):
                groups.append(self.part(s,k+1,tree.group,c))
            fw,own,terms,back,upd = trunk
            seq = fw+own+terms
            audit = [(fw+terms,back,0)]
            for k,(f,o,t,b,u) in enumerate(groups):
                seq.extend(f+o+t+b+u)
                audit.append((f+t,b,k+1))
            seq.extend(back+upd)
            self.train.extend(seq)
            self.frozen.append(audit)
        d.sync()
        check(d.bytes['owned']<=tree.estimate,'descriptor bound')
        self.peak = e.sample()
        self.stream = ScheduledStream()
        self.chunk = 1 if tree.trunk else 4
        self.stream.capture(self.train,self.chunk)
        self.peak = max(self.peak,e.sample())
        self.init = now()-self.start

    def part(self,s,g,nodes,c):
        e,d,t = self.e,self.d,self.tree
        a,b = e.widths[s],e.widths[1-s]
        val,opp,own = self.val,self.opp[1-s],self.own[s]
        reg,avg = self.reg[g],self.avg[g]
        h,v = e.hand[s],e.hand[1-s]
        start = len(t.trunk) if g else 0
        cards = ([self.river] if t.street==2 else [z for z in e.cards if z!=c]) if g else []
        ranks = [e.pair[tuple(sorted((c,r)))] for r in cards]
        # Encode the public chance factors once at each leaf, including early folds.
        denom = 45 if g and t.street==0 else 1
        inv = d.invocation
        cache = self.shared
        key = bool(g)
        if key not in cache:
            levels = {}
            edges,up,kids = [],[],[]
            for i,n in enumerate(nodes,start):
                if n.kind not in 'dc' or (n.kind=='c' and not g): continue
                fw,ow,reduce,deal,collect = levels.setdefault(n.depth,([],[],[],[],[]))
                if n.kind=='c':
                    collect.extend([i,*[k for r,k in n.edges],0])
                    deal.extend((i,k,r) for r,k in n.edges)
                    continue
                arity = len(n.edges)
                mine = n.seat==s
                reduce.extend([i*a,len(edges)//2,arity,int(mine)])
                if mine:
                    up.extend([i*a,len(kids),arity,n.offset])
                for k,(_,j) in enumerate(n.edges):
                    index = n.offset+k*e.widths[n.seat]
                    edges.extend([j*a,index])
                    fw.extend([i*b,j*b,0xffffffff if mine else index,n.offset,arity])
                    ow.extend([i*a,j*a,index if mine else 0xffffffff,n.offset,arity])
                    if mine:
                        kids.append(j*a)
            def block(z):
                return e.upload(ints(z)) if z else None
            layers = []
            for depth in sorted(levels):
                f,o,r,ch,re = levels[depth]
                layers.append((block(f),block(o),block(r),ch,block(re),len(f)//5,len(r)//4,len(re)//50))
            cache[key] = (block(edges),block(up),block(kids),len(up)//4,layers)
        edge,info,kids,count,layers = cache[key]
        fw,ow,bw,terms,upd = [],[],[],[],[]
        def jobs(dest,fn,width,rows,desc,stride,make):
            for lo in range(0,rows,60000):
                dest.append(inv(fn,width,min(60000,rows-lo),*make(ptr(desc,lo*stride*4))))
        def chance(rows):
            if not rows:return
            desc = e.upload(ints(x for triple in rows for x in triple))
            jobs(fw,e.forward_cards,b,len(rows),desc,3,lambda q:(opp,v,q,U(b)))
            jobs(ow,e.forward_cards,a,len(rows),desc,3,lambda q:(own,h,q,U(a)))
        if g and t.trunk:
            chance([(i,t.trunk[i].edges[0][1],c) for i,_,_ in t.frontier])
        for f,o,r,ch,re,ne,nr,nc in layers:
            rev = []
            jobs(fw,e.propagate,b,ne,f,5,lambda q:(opp,q,reg,U(b),U(1)))
            jobs(ow,e.propagate,a,ne,o,5,lambda q:(own,q,reg,U(a),U(1)))
            chance([(i,j,cards[k]) for i,j,k in ch])
            jobs(rev,e.reduce_level,a,nr,r,4,lambda q:(val,Q(0),q,edge,reg,U(a),U(0),U(1)))
            jobs(rev,e.reduce_flop_cards,a,nc,re,50,lambda q:(val,q,U(a),U(0),U(48),U(0)))
            bw = rev+bw
        if g and t.trunk:
            # Same local slots per turn group. First group clears each flop frontier.
            rows = ints(x for i,_,_ in t.frontier for x in [i]+[t.trunk[i].edges[0][1]]*49)
            bw.append(inv(e.reduce_flop_cards,a,len(t.frontier),val,e.upload(rows),U(a),U(g-1),U(1),U(0)))
        folds,shows = bytearray(),bytearray()
        for i,n in enumerate(nodes,start):
            if n.kind not in 'fs':continue
            factor = denom*(44 if n.card>=0 and t.street<2 else 1)
            z = n.amount/factor
            if n.kind=='s':
                shows.extend(struct.pack('<IIf',i,ranks[n.card],z))
            else:
                dead = (1<<c if g else 0) | (1<<cards[n.card] if n.card>=0 else 0)
                folds.extend(struct.pack('<IIIfQ',i,0,0,-z if n.seat==s else z,dead))
        if folds:
            jobs(terms,e.fold_block,64,len(folds)//24,e.upload(bytes(folds)),6,
                 lambda q:(val,opp,q,h,v,*e.fold_args[s],U(a),U(b)))
        if shows:
            desc = e.upload(bytes(shows))
            I,L,M = e.lookup[s]
            for lo in range(0,len(shows)//12,1024):
                size = min(1024,len(shows)//12-lo)
                p = ptr(desc,lo*12)
                stride = U(3*b+53)
                terms.extend([inv(e.parallel,256,size,self.scratch,opp,I,L,U(b),stride,p),
                              inv(e.gather,a,size,val,self.scratch,M,U(a),stride,p)])
        jobs(upd,e.update_cfr_plus_counter,a,count,info,4,
             lambda q:(reg,avg,reg,val,own,q,kids,U(a),self.ctr,U(1)))
        return fw,ow,terms,bw,upd

    def run(self, until):
        check(until>self.rounds,'rounds')
        while self.rounds<until:
            n = min(until-self.rounds, 4 if self.tree.trunk else 64)
            t = now()
            self.stream.submit(self.train,n,self.chunk)
            self.train_s += now()-t
            self.rounds += n
            self.peak = max(self.peak,self.e.sample())
        tick, = self.d.read(self.ctr,1)
        check(struct.unpack('<I',struct.pack('<f',tick))[0]==until,'counter')
        return self.evaluate()

    def evaluate(self):
        e,d = self.e,self.d
        start = now()
        out = []
        self.detail = {}
        for best in (False,True):
            root = []
            for s in (0,1):
                a,b = e.widths[s],e.widths[1-s]
                def run(jobs,g):
                    for job in jobs:
                        fn,_,count,args,_ = job
                        if fn is e.propagate:
                            job = d.invocation(fn,b,count,args[0],args[1],self.avg[g],*args[3:])
                        elif fn is e.reduce_level:
                            if best:
                                job = d.invocation(e.audit_br,a,count,self.val,args[2],args[3],U(a))
                            else:
                                job = d.invocation(fn,a,count,*args[:4],self.avg[g],*args[5:])
                        d.launch(job)
                top,*groups = self.frozen[s]
                run(top[0],0)
                for forward,rev,g in groups:
                    run(forward,g)
                    run(rev,g)
                    if not best and self.tree.trunk and e.cards[g-1]==42:
                        for line,(_,slot,_) in self.tree.line.items():
                            if line in [(0,0),(1500,1500),(400,400),(660,660),(1000,1000),(2000,2000),(2400,2400)]:
                                self.detail[line,s] = (e.pull(ptr(self.val,4*a*slot),a),
                                                      e.pull(ptr(self.opp[1-s],4*b*slot),b))
                run(top[1],0)
                z = e.pull(self.val,a)
                root.append(math.fsum(x*y for x,y in zip(z,self.w[s]))/self.joint/100)
            out.append(root)
        (ev,ip),(br,ib) = out
        check(abs(ev+ip)<.0005 and min(br-ev,ib-ip)>-.0005, f'EV/BR {out}')
        self.peak = max(self.peak,e.sample())
        return dict(nodes=self.tree.nodes,rounds=self.rounds,bb_ev=ev,sb_ev=ip,bb_br=br,sb_br=ib,
                    half_pct=(br+ib)*5000/(self.tree.trunk or self.tree.group)[0].amount,
                    state_bytes=self.tree.state,arena_bytes=self.tree.workspace,
                    owned=d.bytes['owned'],cuda_delta=self.peak,
                    h2d=d.bytes['upload'],d2h=d.bytes['diagnostic_readback'],
                    init_s=self.init,train_s=self.train_s,eval_s=now()-start,wall_s=now()-self.start)

    def close(self):
        if self.stream:
            self.stream.close()
        self.e.free()
