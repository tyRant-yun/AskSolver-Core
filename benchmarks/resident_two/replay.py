"""Local-only replay. Does not touch the original Solver cache, product or remote."""
import argparse
from pathlib import Path
import subprocess
import sys
import json
import shutil
from collect import collect,records
from opportunity import summarize
from rules import HERE,BASE,check,sha,GIB,Tree,plans
from guard import write
from test_rules import test
from watch import total
import diagnostic


def validate(out):
    test()
    roots=records(out/'roots.csv')
    costs=records(out/'resources.csv')
    jobs=records(out/'jobs.csv')
    check(sum(float(r['seconds']) for r in jobs)<=2400,'time')
    check(len(roots)==len(costs),'accounting')
    for r,c in zip(roots,costs,strict=True):
        t=Tree(r['bb'],r['sb'],int(r['half']))
        check(int(r['nodes'])==t.nodes and int(c['explicit'])==t.estimate and
              int(c['local_floor'])>=t.estimate and int(c['local_peak'])<10*GIB and
              int(c['nonlocal_peak'])<=int(c['nonlocal_base']) and int(c['resident_samples'])>0,'resident')
        check(abs(float(r['fp64_pct'])-2.5*(float(r['fp64_bb_br'])+float(r['fp64_sb_br'])))<1e-10 and
              float(r['max_delta'])<.0002,'root')
    for r in records(out/'lines.csv'):
        check(abs(float(r['BB_ev'])+float(r['SB_ev']))<1e-7 and float(r['joint_pct'])>0,'line')
    for r in records(out/'hands.csv'):
        check(float(r['weighted_mae_bb'])<.0002 and float(r['max_error_bb'])<.001,'hand')
    loss=records(out/'losses.csv')
    check(len(loss)==(7 if (out/'sizes.csv').exists() else 6),'unilateral games')
    if (out/'sizes.csv').exists():
        sizes=records(out/'sizes.csv')
        for r in sizes:
            check(abs(sum(float(r[k+'_pct']) for k in ('check','small','large','jam'))-100)<1e-7,
                  'frequency normalization')
        check(sum(x['distinct_regular']=='2' for x in sizes)==6,'distinct sizes')
    check(sum(int(r['n']) for r in records(out/'errors.csv'))==Tree('120','120',0).river_cells,'paired')
    check(records(out/'summary.csv')==[{k:str(v) for k,v in row.items()} for row in summarize(out)],'reaches')
    print('validated',len(roots),'trees,',len(loss),'restrictions')


def report(root,out):
    collect(root,out)
    write(out/'summary.csv',summarize(out))
    write(out/'capacity.csv',[t.count(10*GIB+512*(1<<20)) for t in plans()])
    validate(out)
    from plots import generate
    generate(out)


def prepare_run(name):
    check(name.isascii() and name.replace('-','').isalnum(),'directory name')
    parent=HERE.parents[1]/'target'/name
    parent.mkdir(parents=True)
    root=parent/'resident-two-v1'
    root.mkdir()
    check(shutil.disk_usage(parent).free>8*GIB,'disk headroom')
    from prepare import prepare
    from judge import build
    cache=parent/'compact-v1'
    prepare(cache/'rb',False)
    build(cache/'audit.dll')
    diagnostic.build(root)
    import sizing
    sizing.build(root)
    subprocess.run(['g++','-std=c++20','-O3','-Wall','-Wextra','-Werror','-fno-strict-aliasing',
                    '-ffp-contract=off','-static','-shared',HERE/'decode.cpp','-o',root/'decode.dll'],check=True)
    return parent,root


def repeat(name):
    parent,root=prepare_run(name)
    def serial(*jobs):
        subprocess.run([sys.executable,'-B',HERE/'watch.py',root,*jobs],check=True)
        for spec in jobs:
            f=root/spec.split(':')[0]
            check((f/'allocated.json').is_file() or f.name=='75-75-0-0-pre','review admission '+f.name)
    serial('120-120-0-0-pre:45','75-75-0-0-pre:40','75-75-1-0-pre:40',
           '100-100-0-0-pre:40','U-U-1-0-pre:40')
    serial('120-120-0-8-smoke:85','120-120-0-256-save:285','120-120-1-256-diff:310')
    ref,half=[json.loads((root/f/'result.json').read_bytes()) for f in ('120-120-0-256-save','120-120-1-256-diff')]
    # Conservative repeatability checks, not a guarantee of policy equivalence.
    errors=records(root/'120-120-1-256-diff/errors.csv')
    check(abs(ref['fp64_ev']-half['fp64_ev'])<.0001 and abs(ref['fp64_pct']-half['fp64_pct'])<.001 and
          all(int(r['lost'])==0 and float(r['max_err'])<.001 for r in errors[1:3]),'review precision')
    serial('U-U-1-256-union:345','75-75-1-256-main:285','100-100-0-256-main:285')
    serial(*(x+'-1-256-judge:300' for x in ('75-U','U-75','120-U','U-120','100-U','U-100')))
    if total(root)<=2000:
        serial('U-S-1-256-explore:220','75-S-0-256-explore:220')
    report(root,parent/'report')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['verify','report','run'])
    p.add_argument('--name')
    p.add_argument('--root',type=Path,default=HERE.parents[1]/'target/resident-two-v1')
    p.add_argument('--out',type=Path,default=HERE/'results')
    a=p.parse_args()
    if a.action=='run':repeat(a.name)
    elif a.action=='verify':validate(a.out)
    else:report(a.root,a.out)
