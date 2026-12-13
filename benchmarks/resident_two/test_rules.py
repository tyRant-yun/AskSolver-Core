"""No private inputs or CUDA necessary. Independent action reconstruction and traversal checks."""
from rules import *
from decimal import Decimal,ROUND_HALF_UP


def oracle(opens,p,high,last,raises):
    cap=10000-p//2
    if cap<=high:return []
    stack=cap-high
    matched=p+2*high
    moves=[]
    if Decimal(stack)/matched<=Decimal('1.5'):moves.append(cap)
    choices=opens if high==0 else [] if raises else [60]
    for size in choices:
        step=int((Decimal(size)*matched/100).quantize(1,ROUND_HALF_UP))
        if step>=stack:moves.append(cap)
        elif step>=last:moves.append(high+step)
    return sorted(set(moves))


def inspect(t):
    # Compare every action set in the three-street template. Check that no
    # two public paths alias and each decision has its own row.
    all_nodes=t.trunk+t.group
    seen=set()
    def walk(i,st,p,actor=0,high=0,last=100,raised=0,own=0):
        n=all_nodes[i]
        check(i not in seen,'alias')
        seen.add(i)
        if n.kind=='c':
            check(st<=1 and n.amount==p and len(n.edges)==(1 if st==0 else 48),'deal')
            for _,j in n.edges:walk(j,st+1,p)
        elif n.kind=='s':
            check(st==2 and n.amount==p//2,'showdown')
        else:
            check(n.kind=='d' and p<20000 and n.seat==actor and n.amount==p,'decision')
            choices=((33,75),(50,75),RULES[(t.bb,t.sb)[actor]])[st]
            expected=([-2,-1] if high else [0])+oracle(choices,p,high,last,raised)
            check([x for x,_ in n.edges]==expected,'actions')
            for a,j in n.edges:
                if a==-2:
                    f=all_nodes[j]
                    check(f.kind=='f' and f.seat==actor and f.amount==p//2+own and j not in seen,'fold')
                    seen.add(j)
                elif a==-1 or (a==0 and actor==1):walk(j,st,p+2*high)
                elif a==0:walk(j,st,p,1)
                else:
                    normal=high>0 and 2*a+p<20000
                    check(raised+normal<=1,'re-raise')
                    walk(j,st,p,1-actor,a,a-high,raised+normal,high)
    walk(0,0,2000)
    check(len(seen)==len(all_nodes),'coverage')
    t.geometry(True)
    t.tiles()
    for nodes,_,_ in t.sections:
        check(len(nodes)+t.ntrunk<=t.n,'arena capacity')
    t.geometry(False)


def test():
    for name,count in zip(RULES,[2679708,2566812,2453916,3357084]):
        t=Tree(name,name,True)
        check(t.nodes==count,'nodes')
        inspect(t)
    for name in list(RULES)[:3]:
        for sides in [(name,'U'),('U',name)]:inspect(Tree(*sides,True))
    for sides in [('U','S'),('75','S')]:inspect(Tree(*sides,True))
    menu=((33,75),(60,))
    check(legal(menu,2000)==[660,1500] and legal(menu,2000,660,660)==[2652] and
          legal(menu,2000,2652,1992,1)==[9000] and not legal(menu,2000,9000,6348,1),'raise-to')
    check(legal(menu,5000)==[1650,3750,7500] and legal(menu,4998)==[1649,3749],'SPR threshold')
    check(legal(menu,15000)==[2500] and legal(menu,2000,1500,1500)==[4500,9000],'jam dedup')
    print('12 topologies, all actions and tile boundaries OK')


if __name__=='__main__':test()
