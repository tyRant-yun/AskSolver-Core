"""Choose by reference EV differences. Apply only to the tested public histories."""
import csv
from shape import BASE,Tree,check


def read(folder,file='all.csv'):
    with (folder/file).open() as fp:
        data = list(csv.DictReader(fp))
    check(len(data)==204,'incomplete screen')
    selected = {}
    for st in (1,2):
        for line in ('XX','B15C'):
            for seat in (0,1):
                pool = [r for r in data if (r['stage'],r['street'],r['seat'],r['line'])==
                        ('deep',str(st),str(seat),line)]
                check(len(pool)==4,'incomplete deep screen')
                # Require separation from both one-size re-solves before taking two.
                solo = [r for r in pool if '+' not in r['open']]
                pair = [r for r in pool if '+' in r['open']]
                use_pair = min(float(r['loss_hi_bb']) for r in pair)<min(float(r['loss_lo_bb']) for r in solo)
                pick = min(pair if use_pair else solo,key=lambda r:float(r['loss_hi_bb']))
                selected[st,line,seat] = (tuple(map(int,pick['open'].split('+'))),(int(pick['raise_pct']),))
    return selected


def combine(*options):
    return tuple(tuple(sorted(set().union(*sets))) for sets in zip(*options))


def apply(selected,roles,flop=((75,),(75,)),alternatives=((50,75),(50,75))):
    def menu(st,seat,hist):
        # Opening and both raise sizes depend on the PREVIOUS street's line.
        # 0 means check. A positive duplicate at a street boundary means call.
        policy = BASE
        if st==0:
            policy = (flop[seat],(50,))
        elif hist[:2] in ((0,0),(1500,1500)) and (st==1 or hist[2:4]==(0,0)):
            key = 'XX' if hist[:2]==(0,0) else 'B15C'
            policy = selected[st,key,seat]
        role = roles[seat]
        if role=='H':return BASE
        if role=='C':return policy
        if role=='D':return (alternatives[seat],(50,)) if st==0 else policy
        check(role=='U','menu role')
        return combine(BASE,policy,(alternatives[seat],(50,))) if st==0 else combine(BASE,policy)
    return menu
