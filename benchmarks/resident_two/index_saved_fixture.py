"""Derive a portable topology/range index for an existing private FP32 archive."""
import json
import os
import sys
from pathlib import Path

from rules import Tree, inputs, sha, check
from shape import DECK

def write_disk(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value,f,separators=(',', ':'),allow_nan=False)
        f.flush()
        os.fsync(f.fileno())

def add_index(folder):
    m=json.loads((folder/'manifest.json').read_bytes())
    check(m['protocol']=='riverline-resident-fp32-acceptance/1','source archive version')
    board,masks,weights=inputs()
    t=Tree('75','S',0)
    cards=[c for c in range(52) if c not in board]
    check(m['board']==board and m['turnCards']==cards and m['nodes']==t.nodes,'frozen tree identity')
    rows=[]
    for seat in (0,1):
        rows.append([[''.join(DECK[c] for c in range(52) if mask&(1<<c)),w]
                     for mask,w in zip(masks[seat],weights[seat],strict=True)])
    def pack(n):
        return [n.kind,n.seat,n.card,n.amount,n.offset,n.edges]
    payload=dict(protocol='riverline-resident-study-index/1',board=[DECK[c] for c in board],
                 turns=[DECK[c] for c in cards],hands=rows,trunk=[pack(n) for n in t.trunk],
                 group=[pack(n) for n in t.group])
    target=folder/'study-index.json'
    write_disk(target,payload)
    ref=dict(protocol='riverline-local-resident-study/1',
             indexSha256=sha(target), manifestSha256=sha(folder/'manifest.json'), kernelSha256=sha(folder.parent/'packed.ptx'),
             nativeTreeSourceCommit='2065cb196d8e1ed1653627a22572c5f05297a1d2')
    write_disk(folder/'riverline-study.json',ref)
    print(len(t.trunk),len(t.group),target.stat().st_size)

if __name__=='__main__':
    add_index(Path(sys.argv[1]))
