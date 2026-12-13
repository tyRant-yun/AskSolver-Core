"""Single ordinary raise, exact physical-combo storage, complete 49 x 48 runouts."""
from array import array
from pathlib import Path
import sys
import struct
from types import FunctionType
from itertools import combinations

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'compact_menu'
sys.path.insert(0,str(BASE))
import shape
from shape import check,sha,LAB,MIB,inputs,Node
GIB=1024*MIB
RULES={'75':(33,75),'100':(33,100),'120':(33,120),'U':(33,75,100,120),'S':(75,100)}
RUNTIME=384*MIB
RESERVE=512*MIB
LIMIT=10*GIB
WIDTH=(671,451)


def legal(menu,pot,high=0,last=100,raises=0):
    check(menu[1]==(60,),'single fixed raise')
    return shape.target(menu,pot,high,last,2 if raises else 0)


class Tree(shape.Tree):
    # Localize the cap to this version, without changing any previous profile.
    build=FunctionType(shape.Tree.__init__.__code__,dict(vars(shape),target=legal),
                       'build',shape.Tree.__init__.__defaults__)

    def __init__(self,bb,sb,half):
        def sizes(st,s,history):
            return ((33,75),(50,75),RULES[(bb,sb)[s]])[st],(60,)
        self.build(list(WIDTH),sizes)
        check(self.raises[1:]==[0,0] and self.nodes>0,'extra raise')
        self.bb,self.sb,self.half=bb,sb,half
        self.original_n=self.n
        self.original_state=self.state
        self.ntrunk=len(self.trunk)
        self.pad=(3*self.ntrunk*max(WIDTH)+min(WIDTH)-1)//min(WIDTH)
        self.n+=self.pad
        # Wide reference needs less transient space. A tile always contains
        # complete disjoint flop continuations, through the last river action.
        self.cuts=[0,1,8,len(self.frontier)] if bb==sb=='U' else [0,len(self.frontier)]
        roots=[self.trunk[i].edges[0][1] for i,_,_ in self.frontier]+[self.original_n]
        self.n=self.pad+self.ntrunk+max(roots[b]-roots[a] for a,b in zip(self.cuts,self.cuts[1:]))
        self.slots=[[],[]]
        self.dec=[]
        self.keys={}
        self.widths=list(WIDTH)
        self.turn,self.river=0,0
        self.turn_width=[0,0]
        self.river_width=[0,0]
        for i,n in enumerate(self.group):
            if n.kind!='d':continue
            slot=len(self.slots[n.seat])
            self.slots[n.seat].append((n.card+1,len(n.edges),n.offset))
            self.keys[i+self.ntrunk+self.pad]=slot
            self.dec.append((n.seat,slot,n.card+1,len(n.edges),n.offset))
            if n.card<0:
                self.turn+=len(n.edges)*WIDTH[n.seat]
                self.turn_width[n.seat]+=len(n.edges)
            else:
                self.river+=len(n.edges)*WIDTH[n.seat]
                self.river_width[n.seat]+=len(n.edges)
        check(self.turn+self.river==self.units[1] and self.river%48==0,'sizing')
        self.turn_cells=self.units[0]+47*self.turn
        self.river_cells=self.river//48*47*46
        self.state=self.turn_cells*8+self.river_cells*(6 if half else 8)
        # Peak of one reused forward arena plus values. Four prefixes never overlap.
        self.reach_words=self.n*max(WIDTH)+3*max(WIDTH)*self.ntrunk
        self.workspace=4*(self.reach_words+self.n*max(WIDTH)+1024*(3*max(WIDTH)+53)*4+1)
        self.static=49028704
        self.map_bytes=49*(8*len(self.dec)+2*49*sum(WIDTH))
        self.descriptors=0
        for nodes,mult in [(self.trunk,1),(self.group,49)]:
            for n in nodes:
                if n.kind=='d':
                    k=len(n.edges)
                    self.descriptors+=2*(k*48+16)+16+4*k
                elif n.kind=='c' and mult==49:
                    self.descriptors+=2*(200+48*12*49)
                elif n.kind in 'fs':
                    self.descriptors+=mult*(24 if n.kind=='f' else 12)*2
        self.descriptors+=2*len(self.trunk and self.frontier)*49*(12+200)
        self.estimate=self.workspace+self.static+self.descriptors+self.map_bytes+self.state
        self.infos=[]

    def geometry(self,add):
        # All four reach roots get a separate prefix. Overlap is only used
        # after the previous pass has consumed its final group variable.
        z=self.pad if add else -self.pad
        if not add:self.group=self.group[self.pad:]
        for n in self.group+[self.trunk[i] for i,_,_ in self.frontier]:
            if n.edges:n.edges=tuple((move,j+z) for move,j in n.edges)
        if add:self.group=[Node('x',0,0,0,0)]*self.pad+self.group

    def tiles(self):
        from dataclasses import replace
        start=self.pad+self.ntrunk
        roots=[self.trunk[i].edges[0][1] for i,_,_ in self.frontier]+[self.original_n+self.pad]
        self.sections=[]
        for lo,hi in zip(self.cuts,self.cuts[1:]):
            shift=roots[lo]-start
            chunk=self.frontier[lo:hi]
            nodes=self.group[self.pad+shift:roots[hi]-self.ntrunk]
            check(all(roots[lo]<=j<roots[hi] for n in nodes for _,j in n.edges),'cross tile')
            if shift:
                nodes=[replace(n,edges=tuple((m,j-shift) for m,j in n.edges)) for n in nodes]
            self.sections.append((self.group[:self.pad]+nodes,chunk,shift))
        check(sum(len(ns)-self.pad for ns,_,_ in self.sections)==len(self.group)-self.pad,'tiles')

    def count(self,free):
        cap=min(LIMIT,free-RESERVE)
        return dict(bb=self.bb,sb=self.sb,half=int(self.half),nodes=self.nodes,
                    prefix_slots=self.turn_cells,river_slots=self.river_cells,
                    original_bytes=self.original_state,regret=(self.river_cells+self.turn_cells)*4,
                    average=self.state-(self.river_cells+self.turn_cells)*4,
                    static=self.static,descriptors=self.descriptors,maps=self.map_bytes,
                    workspace=self.workspace,explicit=self.estimate,runtime_margin=RUNTIME,
                    free_start=free,available=cap,needed=self.estimate+RUNTIME,
                    spare=cap-self.estimate-RUNTIME,admit=int(self.estimate+RUNTIME<=cap))

    def layouts(self,masks,cards):
        # Card-local inverse maps count the identical hand once and never
        # collapse distinct histories, even when they reach the same pot.
        self.infos=[]
        for c in cards:
            dead=[1<<c]+[(1<<c)|(1<<r) for r in cards if c!=r]
            inv,pitches=[],[]
            for ms in masks:
                lookup=array('H')
                live=[]
                for mask in dead:
                    n=0
                    for h in ms:
                        lookup.append(65535 if h&mask else n)
                        n+=int(not h&mask)
                    live.append(n)
                inv.append(lookup)
                pitches.append(live)
            # Allocate river first, prefix second. 16-bit mode changes only average storage.
            indices=[array('I',[0])*(2*len(side)) for side in self.slots]
            pos=0
            for river in (True,False):
                for s,k,ord_,arity,_ in self.dec:
                    if bool(ord_)!=river:continue
                    pitch=pitches[s][ord_]
                    indices[s][2*k]=pos
                    indices[s][2*k+1]=(ord_<<16)|pitch
                    pos+=arity*pitch
                if river:split=pos
            self.infos.append((pos,split,indices,inv))
        check(sum(r[1] for r in self.infos)==self.river_cells and
              sum(r[0]-r[1] for r in self.infos)+self.units[0]==self.turn_cells,
              'live count mismatch')


def plans():
    for name in ['75','100','120','U']:
        for half in (False,True):yield Tree(name,name,half)
    for roles in [('75','S'),('U','S')]:
        for half in (False,True):yield Tree(*roles,half)
    for name in ['75','100','120']:
        for roles in [(name,'U'),('U',name)]:yield Tree(*roles,True)


if __name__=='__main__':
    import csv,subprocess
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']))*MIB
    rows=[t.count(free) for t in plans()]
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r['bb'],r['sb'],r['half'],r['nodes'],*(round(r[k]/GIB,4) for k in
            ['regret','average','static','descriptors','maps','workspace','needed','available','spare']))
