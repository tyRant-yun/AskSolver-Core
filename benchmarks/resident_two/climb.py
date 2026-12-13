"""Single-variable river-average storage trials on the resident HU research backend."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from collect import collect, load, records
from rules import HERE, Tree, check, GIB, LIMIT, RESERVE
from guard import write
from watch import total

MENUS = {'split': ('75', 'S'), '33-120': ('120','120'), '33-100': ('100','100'),
         '33-75': ('75','75'), 'union': ('U','U')}
MODES = {'pair': ((0,'save'), (1,'diff')), 'river16': ((1,'train'),), 'fp32': ((0,'train'),)}
ROUNDS = 256


def jobs(menu, mode):
    bb,sb = MENUS[menu]
    return [f'{bb}-{sb}-{half}-{ROUNDS}-{tag}' for half,tag in MODES[mode]]


def plan(menu, mode, free):
    bb,sb = MENUS[menu]
    return [Tree(bb,sb,half).count(free) for half,_ in MODES[mode]]


def one(rows, job):
    found = [r for r in rows if r['job']==job]
    check(len(found)==1, 'missing or duplicate job '+job)
    return found[0]


def review(folder, menu):
    """Evaluate one paired comparison. Never replace the FP32 reference automatically."""
    names = jobs(menu, 'pair')
    versions = load(folder/'versions.json')['jobs']
    check(all(k in versions for k in names),'missing paired jobs for '+menu)
    a,b = [versions[k] for k in names]
    check(a['code']==b['code'] and a['ptx'] and a['ptx']==b['ptx'] and
          a['device'].split(', ')[:2]==b['device'].split(', ')[:2], 'unmatched builds or GPU')
    roots = [one(records(folder/'roots.csv'), k) for k in names]
    costs = [one(records(folder/'resources.csv'), k) for k in names]
    states = records(folder/'jobs.csv')
    reasons = []
    for half,(name,r,c) in enumerate(zip(names,roots,costs,strict=True)):
        t = Tree(*MENUS[menu],half)
        check(one(states,name)['status']=='verified' and int(r['rounds'])==ROUNDS and
              all((x['bb'],x['sb'],int(x['half']),int(x['nodes']))==(t.bb,t.sb,half,t.nodes)
                  for x in (r,c)), 'incomplete or unequal games')
        check(int(c['admit'])==1 and int(c['needed'])<=int(c['available'])<=LIMIT and
              int(c['explicit'])==t.estimate<=int(c['local_floor'])<=int(c['local_peak'])<LIMIT and
              int(c['cuda_delta'])<LIMIT and int(c['resident_samples'])>0 and
              int(c['nonlocal_peak'])<=int(c['nonlocal_base']), 'residency')
        ev,bb,sb,pct = [float(r[k]) for k in ('fp64_ev','fp64_bb_br','fp64_sb_br','fp64_pct')]
        check(-sb-1e-7<=ev<=bb+1e-7 and abs(pct-2.5*(bb+sb))<1e-9 and
              0<=float(r['max_delta'])<.0002, 'independent audit')
        if not 0<=pct<=.5: reasons.append(name+' convergence')
    errors = [r for r in records(folder/'errors.csv') if r['job']==names[1]]
    bins = {r['bin']:r for r in errors}
    check(len(errors)==4 and set(bins)=={'zero','0_to_0.1pct','0.1_to_1pct','1pct_plus'}
          and sum(int(r['n']) for r in errors)==t.river_cells, 'incomplete action comparison')
    for k,r in bins.items():
        check(0<=int(r['over_1pp'])<=int(r['n']) and 0<=float(r['max_err'])<=1, 'invalid bin')
        if int(r['lost']) or (k!='1pct_plus' and float(r['max_err'])>=.001):
            reasons.append(k+' precision')
    ev_delta = abs(float(roots[0]['fp64_ev'])-float(roots[1]['fp64_ev']))
    pct_delta = abs(float(roots[0]['fp64_pct'])-float(roots[1]['fp64_pct']))
    saved = int(costs[0]['local_peak'])-int(costs[1]['local_peak'])
    if ev_delta>=.0001 or pct_delta>=.001: reasons.append('EV or Nash drift')
    if saved<=0: reasons.append('no peak saving')
    tail = sum(int(r['over_1pp']) for r in errors)
    worst = max(float(r['max_err']) for r in errors)
    # Research tolerances explicitly derived from the first paired run, not product criteria.
    if worst>.02 or tail/t.river_cells>1e-6: reasons.append('large action errors')
    return dict(menu=menu, rounds=ROUNDS, objective='local_peak', reasons=reasons,
                decision='hold' if reasons else 'memory_gain_on_this_tree',
                peak_saved_gib=saved/GIB, abs_ev_delta_bb=ev_delta, abs_half_nash_delta_pp=pct_delta,
                slots_over_1pp=tail, worst_delta_pp=100*worst,
                train_seconds=[float(c['train_s']) for c in costs],
                worker_seconds=[float(c['worker_s']) for c in costs])


def trial(name,menu,mode,seconds):
    from replay import prepare_run
    check(2<seconds<=2400,'explicit experiment budget required')
    base = subprocess.check_output(['git','-C',str(HERE),'rev-parse','HEAD'],text=True).strip()
    parent,root = prepare_run(name)
    write(parent/'trial.json',dict(menu=menu,mode=mode,seconds=seconds,rounds=ROUNDS,
                                    jobs=jobs(menu,mode),objective='local_peak'))
    for job in jobs(menu,mode):
        remaining = math.floor(seconds-total(root))-2
        check(remaining>0,'trial time exhausted')
        subprocess.run([sys.executable,'-B',HERE/'watch.py',root,f'{job}:{remaining}'],check=True)
        check((root/job/'result.json').is_file(),'not admitted, inspect plan.json')
    out = parent/'report'
    collect(root,out,base=base)
    result = review(out,menu) if mode=='pair' else dict(decision='unpaired',menu=menu,mode=mode)
    write(out/'decision.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','review','trial'])
    p.add_argument('--menu',choices=MENUS,default='split')
    p.add_argument('--mode',choices=MODES,default='pair')
    p.add_argument('--report',type=Path,default=HERE/'results')
    p.add_argument('--name')
    p.add_argument('--seconds',type=int)
    a=p.parse_args()
    if a.action=='plan':
        result=plan(a.menu,a.mode,LIMIT+RESERVE)
    elif a.action=='review':
        if a.mode!='pair':p.error('review requires a pair')
        result=review(a.report,a.menu)
    else:
        if not a.name or not a.seconds:p.error('trial requires --name and --seconds')
        result=trial(a.name,a.menu,a.mode,a.seconds)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
