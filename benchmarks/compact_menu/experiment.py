"""Run the measured phases. Launch via guard.py so time is charged even on failure."""
import csv
from math import fsum
from pathlib import Path
import sys
from time import perf_counter as now

from shape import (BASE,WIDE,DECK,SIZES,Tree,block,check,condition,joint)
from guard import Monitor,write,memory
from resident import Engine,Solver
from judge import Judge,policy


def label(bets):
    return '+'.join(map(str,bets))


def parse(text):
    return tuple(map(int,text.split('+')))


def solve(e,judge,menu,w,street,pot,rounds,independent=False,detail=None,river_source=None):
    start = now()
    tree = Tree(e.widths,menu,street,pot)
    s = Solver(e,tree,w,42 if street else None,38 if street==2 else None)
    try:
        r = s.run(rounds)
        r.update(fp64_ev=None,fp64_bb_br=None,fp64_sb_br=None,max_delta=None)
        if independent:
            r.update(judge.audit(s,r,direct=(street==2 and rounds==128),detail=detail))
        if river_source is not None:
            # Both turn checks taken under this new wide solve, not under a different flop line.
            avg = e.pull(s.avg[1],tree.units[1])
            hands = [x[:] for x in w]
            i = 0
            for seat in range(2):
                n = tree.group[i]
                check(n.kind=='d' and n.seat==seat and n.edges[0][0]==0,'XX continuation')
                mix = policy(n,avg,e.widths[seat])[0]
                hands[seat] = [x*y for x,y in zip(hands[seat],mix)]
                i = n.edges[0][1]
            river_source.extend(block(e.masks,hands,38))
        r.update(estimate=tree.estimate,turn_template_n=tree.n,raise2_template=tree.raises[1],
                 jam_after2_template=tree.raises[2],d2h=e.d.bytes['diagnostic_readback'],
                 host_peak_ws=memory()['worker_peak_ws'])
    finally:
        s.close()
    r['end_to_end_s'] = now()-start
    return r


def diff(ref,x,seat):
    def bounds(z):
        return (-z['sb_br'],z['bb_br']) if z['fp64_ev'] is None else (-z['fp64_sb_br'],z['fp64_bb_br'])
    a,b = (ref,x) if seat==0 else (x,ref)
    lo,hi = bounds(a)
    u,v = bounds(b)
    margin = .0004 if a['fp64_ev'] is None or b['fp64_ev'] is None else 1e-7
    check(hi-u+margin>=0,'contradicts nested menus')
    return dict(loss_point_bb=a['bb_ev']-b['bb_ev'],loss_lo_bb=max(0.,lo-v-margin),
                loss_hi_bb=max(0.,hi-u+margin),numeric_pad=margin)


def screen(e,j,folder):
    rows = []
    total = joint(e.masks,e.initial)
    for st in [1,2]:
        refs = {}
        for line,pot in [('XX',2000),('B15C',5000)]:
            if st==1:
                w = block(e.masks,condition(e.masks,e.initial,line),42)
                nextw = []
            else:
                w = rivers[line]
                nextw = None
            def run(mode,seat,opening,raise_pct,count):
                spec = (opening,(raise_pct,))
                def menu(street,p,path):
                    if street!=st:return BASE
                    return spec if p==seat else WIDE
                r = solve(e,j,menu,w,st,pot,count,mode!='short',river_source=nextw if mode=='wide' else None)
                r.update(stage=mode,street=st,line=line,seat=seat,open=label(opening),
                         raise_pct=raise_pct,entry_pct=100*joint(e.masks,w)/(total*45*(44 if st==2 else 1)),
                         bb_mass=fsum(w[0]),sb_mass=fsum(w[1]),
                         bb_live=sum(x>0 for x in w[0]),sb_live=sum(x>0 for x in w[1]))
                r.update(diff(refs[line],r,seat) if seat>=0 else
                         dict(loss_point_bb=None,loss_lo_bb=None,loss_hi_bb=None,numeric_pad=None))
                rows.append(r)
                return r
            if st==1 and line=='XX':rivers = {}
            refs[line] = run('wide',-1,WIDE[0],0,640 if st==1 else 1536)
            if st==1:rivers[line] = nextw
            print('wide',st,line,refs[line]['bb_ev'],refs[line]['half_pct'],flush=True)
            for seat in (0,1):
                group = [run('short',seat,o,50,96 if st==1 else 256) for o in SIZES]
                # Per-line decisions keep each seat's best single and best pair.
                best = [min((r for r in group if r['open'].count('+')==k),key=lambda r:r['loss_point_bb'])
                        for k in (0,1)]
                for candidate in best:
                    for size in (50,70):
                        run('deep',seat,parse(candidate['open']),size,512 if st==1 else 1536)
                print(st,line,seat,len(rows),[x['open'] for x in best],flush=True)
                write(folder/f'part-{st}-{line}-{seat}.csv',rows[-25:])
            write(folder/f'wide-{st}-{line}.json',refs[line])
        write(folder/f'screen-{st}.csv',[r for r in rows if r['street']==st])
    write(folder/'all.csv',rows)


def full(e,judge,folder):
    from menu import read,apply
    from judge import forward
    from shape import sha
    import json
    selected = read(folder.parent/'screen')
    roles = folder.name.split('-')[1]
    menu = apply(selected,roles)
    start = now()
    tree = Tree(e.widths,menu)
    print('root',roles,tree.nodes,tree.state,tree.workspace,tree.estimate,tree.raises,flush=True)
    s = Solver(e,tree,e.initial)
    rows,detail = [],[]
    try:
        checkpoints = (128,160) if 'D' in roles else (128,160,192,224,256)
        for count in checkpoints:
            r = s.run(count)
            rows.append(r)
            print(count,'training',round(r['train_s'],2),'half%',round(r['half_pct'],5),flush=True)
            if r['half_pct']<=.49:break
        write(folder/'curve.csv',rows)
        top = e.pull(s.avg[0],tree.units[0])
        reach = forward(tree,e.initial,top)
        audit_start = now()
        record = dict(r,**judge.audit(s,r,detail=detail))
        check(len(detail)>=2,'distinct turn lines')
        record.update(audit_s=now()-audit_start,roles=roles,board=''.join(DECK[c] for c in e.board),
                      estimate=tree.estimate,d2h=e.d.bytes['diagnostic_readback'],
                      bb_combos=e.widths[0],sb_combos=e.widths[1],free_start=e.d.free_at_start,
                      host_peak_ws=memory()['worker_peak_ws'],raise2_template=tree.raises[1],
                      jam_after2_template=tree.raises[2])
        half = (record['fp64_bb_br']+record['fp64_sb_br'])*2.5
        record['half_fp64_pct'] = half
        record['meets_local_target'] = half<=.5
        # Only local, per-hand data needed to reproduce two physical turn checks.
        private = []
        for line,(i,_,_) in tree.line.items():
            if line not in [(0,0),(1500,1500)]:continue
            w = block(e.masks,reach[i],42)
            for seat in (0,1):
                raw,_ = s.detail[line,seat]
                from shape import compatible
                mass = compatible(e.masks[seat],e.masks[1-seat],w[1-seat])
                for h,(m,x,d) in enumerate(zip(e.masks[seat],w[seat],mass)):
                    if m&(1<<42): continue
                    private.append(dict(line='XX' if line==(0,0) else 'B15C',seat=seat,
                                        mask=m,own=x,joint=x*d,ev=raw[h]*45/d/100 if d and x else None))
        write(folder/'ranges.private.csv',private)
        record['private_sha256'] = sha(folder/'ranges.private.csv')
        record['end_to_end_s'] = now()-start
        write(folder/'line.csv',detail)
        write(folder/'full.json',record)
        print('checked',roles,record['fp64_ev'],half,record['max_delta'],record['end_to_end_s'],flush=True)
    finally:
        s.close()


def main(folder):
    mono = folder.name.startswith('mono')
    monitor = Monitor()
    try:
        e = Engine(folder.parent/('mono-cache' if mono else 'rb'),mono,monitor)
        try:
            judge = Judge(e)
            if folder.name.startswith('screen'):
                screen(e,judge,folder)
            else:
                full(e,judge,folder)
        finally:e.d.close()
    finally:
        monitor.close()
        write(folder/'monitor.json',monitor.result())


if __name__=='__main__': main(Path(sys.argv[1]))
