"""Only aggregate, non-identifying data leave the ignored local runtime directory."""
from rules import HERE,BASE,GIB,check,sha,Tree
from pathlib import Path
import csv,json,sys
from guard import write


def load(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def records(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def combine(resources):
    # Upper and lower zero-sum bounds from exact-on-tree CPU best responses.
    def bounds(row):
        return [-row['fp64_sb_br'], row['fp64_ev'], row['fp64_bb_br']]
    games={(r['bb'],r['sb']):r for r in resources if r['rounds']>=192}
    if ('U','U') not in games:return []
    u=games['U','U']
    result=[]
    for name in ['75','100','120','S']:
        for restricted,pair in [('BB',(name,'U')),('SB',('U',name))]:
            if pair not in games:continue
            g=games[pair]
            lo,ev,hi=bounds(u)
            l,x,h=bounds(g)
            if restricted=='SB':lo,ev,hi,l,x,h=l,x,h,lo,ev,hi
            result.append(dict(river='75/100' if name=='S' else '33/'+name,restricted=restricted,wide_ev=u['fp64_ev'],
                               game_ev=g['fp64_ev'],loss_bb=ev-x,lower_bb=max(0,lo-h-1e-7),
                               upper_bb=max(0,hi-l+1e-7),wide_half_pct=u['fp64_pct'],
                               game_half_pct=g['fp64_pct'],both_pass=int(max(u['fp64_pct'],g['fp64_pct'])<=.5)))
    return result


def collect(root,out,base='757b2861d20826a859111a4fadf4dab9b83b5ee2'):
    out.mkdir(exist_ok=False)
    runs=[]
    jobs=[]
    resources=[]
    manifest={}
    tables={k:[] for k in ['hands','curve','lines','opportunity','errors','sizes']}
    for f in sorted(root.glob('*/state.json'),key=lambda f:f.stat().st_mtime_ns):
        d=f.parent
        job=d.name
        state=load(f)
        p=load(d/'plan.json')
        m=load(d/'monitor.json')
        r=load(d/'result.json')
        a=load(d/'allocated.json')
        status='stopped'
        if state['complete']:
            status='verified' if r else 'allocated' if a else 'not_admitted'
        jobs.append(dict(job=job,status=status,seconds=state['seconds'],limit=state['limit'],
                         planned=p.get('needed'),available=p.get('available'),spare=p.get('spare'),
                         allocated=a.get('owned'),local_peak=m.get('local_peak')))
        manifest[job]=dict(device=state['device'],python=state['python'],code=state['code'],
                           ptx=sha(d/'packed.ptx') if (d/'packed.ptx').exists() else None)
        if not r or status!='verified':continue
        check(r['owned']==p['explicit']==a['owned'] and m['resident_samples'] and
              m['local_floor']>=r['owned'] and m['nonlocal_peak']<=m['nonlocal_base']
              and m['peak_increase']<10*GIB and m['local_peak']<=10*GIB and
              r['cuda_delta']<10*GIB and p['admit'],'memory check '+job)
        check(r['max_delta']<.0002 and abs(r['fp64_pct']-r['half_pct'])<.001,'numeric check '+job)
        runs.append(dict(job=job,bb=p['bb'],sb=p['sb'],half=p['half'],nodes=r['nodes'],rounds=r['rounds'],
                         **{k:r[k] for k in ('fp64_ev','fp64_bb_br','fp64_sb_br','fp64_pct',
                                             'max_delta','bb_ev','sb_ev','half_pct')},
                         pass_05=int(r['fp64_pct']<=.5)))
        resources.append(dict(job=job,**p,**{('host_available' if k=='available' else k):v for k,v in m.items()},**{k:r[k] for k in
                        ('cuda_delta','h2d','d2h','d2h_total','train_s','init_s','eval_s','audit_s','end_s')},
                        pre_s=a['pre_s'],worker_s=state['seconds'],ms_iter=1000*r['train_s']/r['rounds']))
        for name,rows in tables.items():
            if (d/(name+'.csv')).exists():
                rows.extend(dict(job=job,**row) for row in records(d/(name+'.csv')))
    check(sum(j['seconds'] for j in jobs)<=2400,'time cap')
    tables.update(roots=runs,resources=resources,losses=combine(runs),jobs=jobs)
    for name,rows in tables.items():
        if rows:write(out/(name+'.csv'),rows)
    write(out/'versions.json',dict(base=base,
                                  parent={f.name:sha(f) for f in BASE.iterdir() if f.suffix in ('.py','.cpp','.json')},
                                  local={f.name:sha(f) for f in root.glob('*.dll')},
                                  seconds=sum(j['seconds'] for j in jobs),jobs=manifest))
    print(len(runs),'verified',len(tables['losses']),'losses',sum(j['seconds'] for j in jobs),'s')


if __name__=='__main__':collect(*map(Path,sys.argv[1:]))
