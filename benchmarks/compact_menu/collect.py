"""Export only aggregate data and independently reconcile per-line probabilities."""
import argparse
import csv
import json
from math import fsum, isclose
from pathlib import Path

from guard import write
from menu import read, apply
from shape import HERE, SIZES, Tree, block, check, inputs, joint, sha, compatible


def raw(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def close(x,y,tol=1e-9):
    check(isclose(float(x),float(y),abs_tol=tol,rel_tol=tol),f'{x} vs {y}')


def scalar(rows,field):
    return fsum(float(x[field]) for x in rows)


def repack(folder,r):
    path = folder/'ranges.private.csv'
    check(r['private_sha256']==sha(path),'private source hash')
    private = table(path)
    _,masks,initial = inputs(folder.name.startswith('mono'))
    total = joint(masks,initial)
    given = joint(masks,block(masks,initial,42))
    rows = table(folder/'line.csv')
    for path,label in [('X/X','XX'),('15.0/15.0','B15C')]:
        entry, = [x for x in rows if x['line']==path]
        sides = [[z for z in private if z['line']==label and int(z['seat'])==s] for s in [0,1]]
        h = [[int(a['mask']) for a in side] for side in sides]
        check(h==[[a for a in m if not a&(1<<42)] for m in masks], 'missing combinations')
        w = [[float(a['own']) for a in side] for side in sides]
        mass = joint(h,w)
        for s,name in enumerate(['BB','SB']):
            u = compatible(h[s],h[1-s],w[1-s])
            for z,den in zip(sides[s],u):
                close(z['joint'],float(z['own'])*den)
            close(scalar(sides[s],'joint'),mass)
            close(scalar(sides[s],'own'),entry[name+'_weight'])
            close(sum(x>0 for x in w[s]),entry[name+'_positive'])
            ev = fsum(float(z['joint'])*float(z['ev']) for z in sides[s] if z['ev'])/mass
            close(ev,entry[name+'_ev'],.0005)
        close(entry['reach_pct_qh'],100*mass/given)
        close(entry['joint_pct'],100*mass/(45*total))
    return [dict(job=folder.name,**row) for row in rows]


def export(root,dest):
    selected = read(root/'screen')
    data = table(root/'screen/all.csv')
    shortlist = []
    for (st,line,s),choice in selected.items():
        group = [x for x in data if (int(x['street']),x['line'],int(x['seat']))==(st,line,s)]
        check({x['open'] for x in group if x['stage']=='short'}==
              {'+'.join(map(str,x)) for x in SIZES}, '21 distinct openings')
        chosen, = [x for x in group if x['stage']=='deep' and
                   x['open']=='+'.join(map(str,choice[0])) and int(x['raise_pct'])==choice[1][0]]
        keys = ['street','line','seat','open','raise_pct','loss_point_bb','loss_lo_bb','loss_hi_bb',
                'rounds','fp64_ev','half_pct','nodes','train_s','end_to_end_s']
        shortlist.append({k:chosen[k] for k in keys})
    roots,lines,history,losses = [],[],[],[]
    versions,states = {},[]
    for file in sorted(root.glob('*/state.json')):
        z = raw(file)
        versions[z['job']] = z.pop('code')
        monitor = file.parent/'monitor.json'
        states.append(dict(z,**(raw(monitor) if monitor.exists() else {})))
    for file in sorted(root.glob('*/full.json')):
        folder = file.parent
        r = raw(file)
        lines.extend(repack(folder,r))
        top = Tree([r['bb_combos'],r['sb_combos']],apply(selected,r['roles']))
        check(r['nodes']==top.nodes and r['state_bytes']==top.state,'full layout')
        hist = table(folder/'curve.csv')
        history.extend(dict(job=folder.name,**z) for z in hist)
        close(hist[-1]['half_pct'],r['half_fp64_pct'],.0005)
        r.pop('private_sha256')
        mon = raw(folder/'monitor.json')
        roots.append(dict(job=folder.name,**r,**{k:mon[k] for k in ('open_free','peak_used','peak_increase','peak_temp','peak_commit')},
                          worker_s=raw(folder/'state.json')['seconds']))
    for board in sorted(set(x['board'] for x in roots)):
        pool = {x['roles']:x for x in roots if x['board']==board}
        if 'UU' not in pool:continue
        for candidate in 'CHD':
            for s in (0,1):
                key = candidate+'U' if s==0 else 'U'+candidate
                if key not in pool:continue
                ref,r = pool['UU'],pool[key]
                a,b = (ref,r) if s==0 else (r,ref)
                lo = -a['fp64_sb_br']-b['fp64_bb_br']
                hi = a['fp64_bb_br']+b['fp64_sb_br']
                check(hi>=-1e-7,'non-nested menus')
                losses.append(dict(board=board,role=candidate,seat=s,game=key,
                                   ref_ev_bb=ref['fp64_ev'],restricted_ev_bb=r['fp64_ev'],
                                   loss_point_bb=a['fp64_ev']-b['fp64_ev'],
                                   lo_bb=max(0.,lo-1e-7),hi_bb=max(0.,hi+1e-7)))
    stamp = {k:raw(root/k/'proof.json') for k in ('rb','mono-cache') if (root/k/'proof.json').is_file()}
    dest.mkdir(parents=True,exist_ok=False)
    for name,rows in [('candidates',data),('selected',shortlist),('roots',roots),('losses',losses),
                      ('lines',lines),('curve',history),('runs',states)]:
        if rows:write(dest/(name+'.csv'),rows)
    write(dest/'versions.json',dict(preprocess=stamp,scripts=versions))
    validate(dest)


def validate(dest):
    states = table(dest/'runs.csv')
    check(scalar(states,'seconds')<530,'budget')
    candidates = table(dest/'candidates.csv')
    check(len(candidates)==204,'screen count')
    for r in candidates:
        if r['stage']!='short':
            check(float(r['max_delta'])<.0002,'FP64 comparison')
        if r['stage']=='wide':continue
        ref, = [x for x in candidates if x['stage']=='wide' and
                x['street']==r['street'] and x['line']==r['line']]
        a,b = (ref,r) if r['seat']=='0' else (r,ref)
        close(r['loss_point_bb'],float(a['bb_ev'])-float(b['bb_ev']))
        def br(z,side):
            return float(z['fp64_'+side+'_br'] or z[side+'_br'])
        close(r['loss_lo_bb'],max(0.,-br(a,'sb')-br(b,'bb')-float(r['numeric_pad'])))
        close(r['loss_hi_bb'],max(0.,br(a,'bb')+br(b,'sb')+float(r['numeric_pad'])))
    for r in table(dest/'roots.csv'):
        close(r['half_fp64_pct'],2.5*(float(r['fp64_bb_br'])+float(r['fp64_sb_br'])))
        check(float(r['peak_increase'])<10*2**30 and float(r['owned'])<9*2**30,'peak')
        check(float(r['max_delta'])<.0002,'EV/BR disagreement')
    games = {r['job']:r for r in table(dest/'roots.csv')}
    for item in table(dest/'losses.csv'):
        u,r = games['rb-UU'],games['rb-'+item['game']]
        a,b = (u,r) if item['seat']=='0' else (r,u)
        close(item['loss_point_bb'],float(a['fp64_ev'])-float(b['fp64_ev']))
        close(item['lo_bb'],max(0.,-float(a['fp64_sb_br'])-float(b['fp64_bb_br'])-1e-7))
        close(item['hi_bb'],max(0.,float(a['fp64_bb_br'])+float(b['fp64_sb_br'])+1e-7))
    for line in table(dest/'lines.csv'):
        close(float(line['BB_ev'])+float(line['SB_ev']),0.)
        check(0<float(line['joint_pct'])<float(line['reach_pct_qh'])<=100,'chance mass')
    from menu import read
    selected = read(dest,file='candidates.csv')
    for x in table(dest/'selected.csv'):
        st,key,s = int(x['street']),x['line'],int(x['seat'])
        check(selected[st,key,s]==(tuple(map(int,x['open'].split('+'))),(int(x['raise_pct']),)),
              'selection mismatch')
    print('Verified',len(candidates),'conditional and',len(table(dest/'roots.csv')),'full games,',
          round(scalar(states,'seconds'),3),'worker seconds')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    args = parser.parse_args()
    if args.collect:export(args.collect,args.out)
    else:validate(args.out)
