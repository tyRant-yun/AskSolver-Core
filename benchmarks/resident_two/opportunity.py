"""Independent mass identities for the union game. Opportunity costs are diagnostic only."""
from math import fsum
from collect import records
from rules import check
from guard import write
from pathlib import Path
import sys


def summarize(folder):
    raw=records(folder/'opportunity.csv')
    def select(s):
        return {r['line']:{k:float(x) for k,x in r.items() if k not in ['job','line','seat']}
                for r in raw if r['seat']==s}
    bb,sb=select('BB'),select('SB')
    check(len(bb)==len(sb)==9,'all live continuations')
    for key,r in bb.items():
        check(abs(r['root_pct']*r['check']/100-sb[key]['root_pct'])<1e-7,'SB reaches after check')
    rows=[]
    for s,source in [('BB',bb),('SB',sb)]:
        z=fsum(r['root_pct'] for r in source.values())
        def weighted(col):
            return fsum(r['root_pct']*r[col] for r in source.values())/z
        def summed(col):
            return fsum(r[col] for r in source.values())
        for opt in ['75','100','120']:
            prefix=opt+'_'
            worst=max(source,key=lambda line:source[line][prefix+'root_bb'])
            row=dict(seat=s,menu='33/'+opt,reach_pct=z,
                     **{k:weighted(k) for k in ['check','b33','b75','b100','b120','jam']},
                     conditional_loss_bb=weighted(prefix+'cond_bb'),
                     weighted_loss_bb=summed(prefix+'root_bb'),
                     pct_over_001=weighted(prefix+'gt001_pct'),pct_over_01=weighted(prefix+'gt01_pct'),
                     pct_over_1=weighted(prefix+'gt1_pct'),tail_root_bb=summed(prefix+'tail_root_bb'),
                     max_bb=max(r[prefix+'max_bb'] for r in source.values()),
                     top_line=worst,top_line_root_bb=source[worst][prefix+'root_bb'])
            check(abs(row['weighted_loss_bb']-z*row['conditional_loss_bb']/100)<1e-9,'sum')
            rows.append(row)
    return rows


if __name__=='__main__':
    d=Path(sys.argv[1])
    write(d/'summary.csv',summarize(d))
