"""Selected audit pages from native resident FP32 banks. Never CPU-re-solves."""
from array import array
from math import fsum, isfinite
from shape import DECK, joint, compatible, check

def pages(e, tree, base):
    out = []
    root_joint = joint(e.masks,e.initial)
    check(root_joint > 0, 'root compatible support')
    combos=[]
    for masks in e.masks:
        combos.append([''.join(DECK[i] for i in range(52) if mask & (1<<i)) for mask in masks])

    def node(group, i):
        return tree.trunk[i] if group==0 else tree.group[i-tree.ntrunk]

    def read(group, i, weights):
        n=node(group,i)
        check(n.kind=='d','not a decision')
        width=tree.widths[n.seat]
        if group==0:
            start,pitch,inverse=n.offset,width,range(width)
        else:
            _, _, pairs, inv=tree.infos[group-1]
            index=tree.keys[i+tree.pad]
            start, packed=pairs[n.seat][2*index:2*index+2]
            pitch,ordinal=packed&65535,packed>>16
            inverse=inv[n.seat][ordinal*width:(ordinal+1)*width]
        arity=len(n.edges)
        with (base/f'bank-{group:02}.f32').open('rb') as fp:
            fp.seek(start*4)
            words=array('f')
            words.fromfile(fp,arity*pitch)
        matrix=[]
        for j in inverse:
            if j==65535:
                matrix.append(None)
                continue
            entries=[float(words[a*pitch+j]) for a in range(arity)]
            check(all(isfinite(x) and x>=0 for x in entries),'invalid action accumulator')
            total=fsum(entries)
            matrix.append([x/total for x in entries] if total else [1.0/arity]*arity)
        return n,matrix

    def decision(state, key):
        group,i,weights,path=state
        n,m=read(group,i,weights)
        a,child=next((a,j) for a,(move,j) in enumerate(n.edges) if move==key)
        w=weights.copy()
        w[n.seat]=[x*row[a] if row is not None else 0.0 for x,row in zip(w[n.seat],m,strict=True)]
        return group,child,w,path+[key]

    def deal(state, card):
        group,i,weights,path=state
        n=node(group,i)
        check(n.kind=='c','not chance')
        if group==0:
            new_group=e.cards.index(card)+1
            child,=([j for _,j in n.edges])
        else:
            new_group=group
            position=[c for c in e.cards if c!=e.cards[group-1]].index(card)
            child,=([j for move,j in n.edges if move==position])
        w=[[x if not mask&(1<<card) else 0.0 for mask,x in zip(e.masks[s],weights[s],strict=True)] for s in (0,1)]
        return new_group,child,w,path+[DECK[card]]

    def emit(state):
        group,i,w,path=state
        n,m=read(group,i,w)
        v=1-n.seat
        compat=compatible(e.masks[n.seat],e.masks[v],w[v])
        den=joint(e.masks,w)
        check(den>0,'page no compatible reach')
        f=[fsum(w[n.seat][j]*compat[j]*row[a] for j,row in enumerate(m) if row is not None)/den
           for a in range(len(n.edges))]
        check(abs(fsum(f)-1)<1e-7,'aggregate normalization')
        prior=0 if group==0 else 1+int(n.card>=0)
        factor=(1,45,45*44)[prior]
        out.append(dict(path=path,actingSeat=n.seat,actions=[a for a,_ in n.edges],
                        frequencies=f,absoluteReach=den/root_joint/factor,
                        combos=[dict(hand=h,reach=w[n.seat][j],strategy=m[j]) for j,h in enumerate(combos[n.seat])
                                if m[j] is not None and w[n.seat][j]>0]))

    root=(0,0,list(e.initial),[])
    bet=decision(root,660)
    qh=DECK.index('Qh')
    jc=DECK.index('Jc')
    emit(root)
    emit(bet)
    for flop in [decision(decision(root,0),0),decision(bet,-1)]:
        turn=deal(flop,qh)
        emit(turn)
        emit(deal(decision(decision(turn,0),0),jc))
    check(len(out)==6,'review page count')
    return dict(protocol='riverline-resident-review-pages/1',pages=out)
