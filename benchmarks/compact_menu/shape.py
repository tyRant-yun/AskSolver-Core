"""Centi-bb public tree. A turn template is instantiated once per physical turn."""
from array import array
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from math import fsum
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
LAB = Path.home() / 'Riverline-GPU-Astra-20261212'
SRC = LAB / 'bridge-river/srcpin'
OLD = LAB / 'fo10-stream-04'
LOCK = json.loads((HERE/'source.json').read_bytes())
DECK = [r+s for r in '23456789TJQKA' for s in 'cdhs']
OPEN = (20, 33, 50, 75, 100, 120)
SIZES = [(p,) for p in OPEN] + list(combinations(OPEN, 2))
WIDE = (OPEN, (50, 70))
BASE = ((75,), (50,))
MIB = 1 << 20


def check(valid, why):
    if not valid:
        raise ValueError(why)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify():
    for name, identity in LOCK.items():
        check(sha(LAB/name) == identity, 'source changed '+name)


def target(menu, pot, high=0, last=100, raises=0):
    cap = (20000-pot)//2
    if high >= cap:
        return []
    matched = pot+2*high
    sizes = menu[0] if not high else menu[1] if raises < 2 else ()
    result = {cap} if 2*(cap-high) <= 3*matched else set()
    for pct in sizes:
        to = min(cap, high+(matched*pct+50)//100)
        if to == cap or to-high >= last:
            result.add(to)
    return sorted(result)


def compatible(left, right, w):
    card = [0.]*52
    total = fsum(w)
    same = dict(zip(right, w, strict=True))
    for h, x in same.items():
        card[(h & -h).bit_length()-1] += x
        card[h.bit_length()-1] += x
    return [max(0., total-card[(h & -h).bit_length()-1]-card[h.bit_length()-1]+same.get(h, 0.))
            for h in left]


def joint(masks, w):
    return fsum(x*y for x, y in zip(w[0], compatible(*masks, w[1]), strict=True))


def inputs(mono=False):
    frame = (LAB/('open10-mono' if mono else 'fo10-stream-04')/'open10.frame').read_text().splitlines()
    board = frame[1].split(',')
    check(frame[2:5] == ['2000','9000','100'], 'stakes')
    masks, weights = [], []
    for line in frame[5:7]:
        masks.append([])
        weights.append(array('f'))
        for tok in line.split(','):
            h, w = tok.split(':')
            masks[-1].append((1 << DECK.index(h[:2])) | (1 << DECK.index(h[2:])))
            weights[-1].append(float(w))
        check(len(set(masks[-1])) == len(masks[-1]) and min(weights[-1]) > 0, 'range')
    if not mono:
        check(list(map(len, masks)) == [671,451], 'full range')
    return [DECK.index(c) for c in board], masks, [list(row) for row in weights]


def condition(masks, weights, line):
    doc = json.loads((OLD/'nav5.json').read_bytes())
    w = [z[:] for z in weights]
    path = '0'
    with (OLD/'new-turn-only.f32le').open('rb') as f:
        for seat, (kind, amount) in enumerate(
                [('Check',-1)]*2 if line == 'XX' else [('Bet',1500), ('Call',1500)]):
            n = doc['nav'][path]
            start, width, k = doc['slots'][path]
            check(width == len(w[seat]) and n['base'] == seat, 'stride')
            f.seek(start)
            data = array('f', f.read(4*k*width))
            action, = [a for a,e in enumerate(n['edges']) if e['action'] == kind and e['sizeCbb'] == amount]
            for i in range(width):
                z = fsum(data[i::width])
                w[seat][i] *= data[action*width+i]/z if z else 1/k
            path = str(n['edges'][action]['ch'])
    return w


def block(masks, weights, c):
    return [[0. if h & (1 << c) else x for h,x in zip(side, row, strict=True)]
            for side,row in zip(masks, weights, strict=True)]


@dataclass(slots=True)
class Node:
    kind: str
    seat: int
    depth: int
    card: int
    amount: int
    edges: tuple = ()
    offset: int = 0


class Tree:
    def __init__(self, widths, menu, street=0, pot=2000):
        self.widths = widths
        self.trunk, self.group, self.frontier = [], [], []
        self.street = street
        self.units = [0,0]
        self.raises = [0,0,0]
        self.line = {}
        def add(kind, seat, depth, card, amount, section):
            node = Node(kind,seat,depth,card,amount)
            i = len(self.trunk)+len(self.group)
            (self.trunk if section == 0 else self.group).append(node)
            return i,node

        def after(st,p,depth,c,line):
            if st == 2:
                return add('s',-1,depth,c,p//2,1)[0]
            i,node = add('c',-1,depth,c,p,st)
            if st == 0:
                self.frontier.append((i,p,line))
            else:
                node.edges = tuple((r,walk(2,p,depth+1,r,line)) for r in range(48))
            return i

        def walk(st,p,depth,c,line,seat=0,own=0,high=0,last=100,count=0):
            cap = (20000-p)//2
            if not cap:
                return after(st,p,depth,c,line)
            i,node = add('d',seat,depth,c,p,st)
            edges = []
            if high:
                edges += [(-2,add('f',seat,depth+1,c,p//2+own,st)[0]),
                          (-1,after(st,p+2*high,depth+1,c,line+(high,)))]
            else:
                j = after(st,p,depth+1,c,line+(0,)) if seat else walk(st,p,depth+1,c,line+(0,),1)
                edges.append((0,j))
            for to in target(menu(st,seat,line),p,high,last,count):
                ordinary = bool(high and to < cap)
                if ordinary:
                    self.raises[count] += 1
                if to == cap and count == 2:
                    self.raises[2] += 1
                edges.append((to,walk(st,p,depth+1,c,line+(to,),1-seat,high,to,to-high,count+ordinary)))
            node.edges = tuple(edges)
            part = int(st > 0)
            node.offset = self.units[part]
            self.units[part] += widths[seat]*len(edges)
            return i

        walk(street,pot,0,0 if street == 2 else -1,())
        for i,p,line in self.frontier:
            root = walk(1,p,0,-1,line)
            self.trunk[i].edges = ((0,root),)
            self.line[line] = (i,root,p)
        self.n = len(self.trunk)+len(self.group)
        self.groups = 49 if street == 0 else 1
        self.nodes = len(self.trunk)+self.groups*len(self.group)
        self.state = 8*(self.units[0]+self.groups*self.units[1])
        self.workspace = 4*(self.n*(2*sum(widths)+max(widths))+1024*(3*max(widths)+53)*4)
        # Conservative descriptor and rank table bound, refined after actual layout.
        self.estimate = self.state+self.workspace+256*self.nodes+64*MIB
        check(max(self.units)<2**31 and self.n*max(widths)<2**31, 'CUDA offsets')

    def follow(self, line):
        idx = 0
        for action in line:
            idx = dict(self.trunk[idx].edges)[action]
        return idx
