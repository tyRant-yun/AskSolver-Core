"""Account for the shared index once per CUDA context, not once per game."""
import argparse
import csv
import io
from pathlib import Path

from collect import scalar,table
from shape import HERE,check


def aggregate(folder):
    roots = table(folder/'roots.csv')
    tasks = table(folder/'runs.csv')
    rows = []
    for job in ['screen']+[x['job'] for x in roots]:
        state, = [x for x in tasks if x['job']==job]
        cases = table(folder/'candidates.csv') if job=='screen' else [x for x in roots if x['job']==job]
        width = 1122 if job=='screen' else int(cases[0]['bb_combos'])+int(cases[0]['sb_combos'])
        # Two masks, two seats of 1176 ranked tables, fold cards and duplicate lookups.
        static = 8*width + 4*1176*(9*width+318) + 4*(5*width+106)
        check(all(int(r['h2d'])>static for r in cases),'shared upload')
        rows.append(dict(job=job,count=len(cases),static_h2d=static,
                         total_h2d=int(scalar(cases,'h2d'))-(len(cases)-1)*static,
                         total_d2h=int(scalar(cases,'d2h')),training_s=scalar(cases,'train_s'),
                         worker_s=state['seconds'],peak_used=state['peak_used'],
                         increased=state['peak_increase'],peak_worker_ws=state['worker_peak_ws']))
    buf = io.StringIO()
    out = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    return buf.getvalue().encode()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--out',type=Path,default=HERE/'results')
    args = p.parse_args()
    file = args.out/'resources.csv'
    data = aggregate(args.out)
    if args.check:check(file.read_bytes()==data,'costs drift')
    else:
        with file.open('xb') as f:f.write(data)
