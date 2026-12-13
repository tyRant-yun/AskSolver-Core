"""Recover only the original hand masks and terminal ranks. No stored EVs."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from time import perf_counter

from shape import LAB, SRC, OLD, HERE, DECK, check, verify, inputs, sha

# tables() accepts 1176 unordered board indices. Supply its inputs independently
# of the old topology and replace the original exporter main only.
MAIN = r"""
int main(){
 _setmode(_fileno(stdin),_O_BINARY); _setmode(_fileno(stdout),_O_BINARY);
 ios::sync_with_stdio(false);
 for(int &w:W){cin.read((char*)&w,4);assert(w>0&&w<=H);}
 for(int s=0;s<2;s++)cin.read((char*)hand[s].data(),8*W[s]);
 tree.resize(H);
 for(int k=0;k<H;k++){
   auto &q=tree[k]; q.op='s'; q.rank=k; cin.read((char*)&q.dead,8);
 }
 for(int s=0;s<2;s++){
    rank_table[s].resize(H);
    for(int k=0;k<H;k++)cin.read((char*)rank_table[s][k].data(),4*W[s]);
 }
 assert(cin && cin.peek()==EOF);
 tables();
}
"""


def prepare(out, mono):
    t = perf_counter()
    verify()
    board,masks,w = inputs(mono)
    widths = list(map(len,masks))
    pairs = list(combinations([c for c in range(52) if c not in board],2))
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env["PATH"] = str(Path("C:/msys64/ucrt64/bin")) + os.pathsep + env["PATH"]
    with tempfile.TemporaryDirectory(dir=out) as temp:
        temp = Path(temp)
        wire = OLD/'wire.bin'
        if mono:
            # Use the frozen native exporter as a rank generator, never train its tree.
            wire = temp/'wire.bin'
            with wire.open('xb') as fp:
                subprocess.run([OLD/'labels.exe',LAB/'open10-mono/open10.frame','4000000',
                                temp/'edges.tsv'],stdout=fp,check=True,timeout=60)
        with wire.open('rb') as fp:
            title = fp.readline().split()
            check(title[0]==b'gpu-flop-frozen-v1' and list(map(int,title[2:]))==widths+[1176], 'wire')
            for side,weights in zip(masks,w):
                for h,x in zip(side,weights):
                    a,b = fp.readline().split()
                    check(int(a)==h and struct.unpack('<f',struct.pack('<f',float(b)))[0]==x, 'hand order')
            fp.seek(-4*1176*sum(widths),2)
            raw = fp.read()
        data = struct.pack('<2I',*widths)+struct.pack('<%dQ'%sum(widths),*masks[0],*masks[1])
        data += struct.pack('<1176Q',*((1<<a)|(1<<b) for a,b in pairs))+raw
        src = (OLD/'full-plan.cpp').read_text().split('int main(int argc')[0]
        (temp/'index.cpp').write_text(src+MAIN)
        subprocess.run(['g++','-std=c++20','-O2','-static',temp/'index.cpp','-o',temp/'make.exe'],
                       timeout=60,check=True,env=env)
        packed = subprocess.check_output([temp/'make.exe'],input=data,timeout=35)
        check(len(packed)==24+1176*4*(9*sum(widths)+2*(53+106)), 'rank descriptor length')
        (out/'index.bin').write_bytes(packed)
        (out/'rank.bin').write_bytes(raw)
        wire_id = sha(wire)
    sys.path.insert(0,str(SRC/'tests/oracle'))
    from exact import strength
    for k in (0,200,850,1175,pairs.index((38,42))):
        cards = tuple(DECK[i] for i in board+list(pairs[k]))
        samples = {}
        for s in range(2):
            for i,h in enumerate(masks[s]):
                if i%19: continue
                hand = tuple(DECK[j] for j in range(52) if (1<<j)&h)
                if set(cards)&set(hand): continue
                ix = sum(widths[:s])*1176+widths[s]*k+i
                key = strength(cards+hand)
                rank, = struct.unpack_from('<I',raw,4*ix)
                check(samples.setdefault(key,rank)==rank, 'ties')
        order = [samples[key] for key in sorted(samples)]
        check(order==sorted(set(order)), 'independent rank ordering')
    x = dict(board=board,widths=widths,wire=wire_id,seconds=perf_counter()-t,
             rank=sha(out/'rank.bin'),index=sha(out/'index.bin'))
    (out/'proof.json').write_text(json.dumps(x,indent=2)+'\n')
    print(x)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--mono',action='store_true')
    args = p.parse_args()
    prepare(args.out, args.mono)
