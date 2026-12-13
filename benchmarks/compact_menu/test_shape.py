"""Public synthetic rule tests. No CUDA or private data required."""
from decimal import Decimal, ROUND_HALF_UP
import unittest

from shape import BASE, WIDE, SIZES, Tree, block, joint, target
from menu import combine


class Contracts(unittest.TestCase):
    def test_opening_and_cap(self):
        self.assertEqual(len(set(SIZES)),21)
        self.assertEqual(target(WIDE,2000),[400,660,1000,1500,2000,2400])
        self.assertEqual(target(WIDE,5000),[1000,1650,2500,3750,5000,6000,7500])
        self.assertNotIn(7501,target(WIDE,4998))
        self.assertEqual(target(WIDE,11200),[2240,3696,4400])
        self.assertEqual(target(WIDE,2000,9000,4000,1),[])
        self.assertEqual(target(WIDE,2000,400,2200,0),[])

    def test_same_raise_size_two_levels(self):
        for size,first,second in [(50,1800,4600),(70,2360,7064)]:
            rule = ((20,),(size,))
            self.assertEqual(target(rule,2000,400,400,0),[first])
            self.assertEqual(target(rule,2000,first,first-400,1),[second,9000])
            self.assertEqual(target(rule,2000,second,second-first,2),[9000])
        self.assertEqual(target(BASE,2000,4000,2500,1),[9000])
        self.assertEqual(combine(BASE,((50,75),(70,))),((50,75),(50,70)))

    def test_physical_denominators(self):
        h = [[3,12],[5,48]]
        w = [[.25,.75],[.5,1.]]
        self.assertEqual(joint(h,w),1.)
        mass = sum(joint(h,block(h,w,c)) for c in range(49))
        self.assertEqual(mass,45.)
        self.assertEqual(sum(joint(h,block(h,w,c)) for c in range(48)),44.)

    def test_census(self):
        tree = Tree([671,451],lambda *x:BASE)
        self.assertEqual(tree.nodes,481942)
        self.assertEqual(tree.state,1812631392)
        self.assertEqual(tree.line[0,0][-1],2000)
        self.assertEqual(tree.line[1500,1500][-1],5000)
        wide = Tree([671,451],lambda *x:WIDE,2)
        self.assertEqual(wide.nodes,333)
        self.assertEqual(wide.raises[1:],[22,22])

    def test_selected_history_and_reference_inclusion(self):
        from menu import read, apply
        from shape import HERE
        selected = read(HERE/'results',file='candidates.csv')
        menu = apply(selected,'CC')
        self.assertEqual(menu(1,0,(0,0)),((100,),(70,)))
        self.assertEqual(menu(1,1,(1500,1500,0)),((33,),(50,)))
        self.assertEqual(menu(2,0,(0,0,0,0)),((20,50),(70,)))
        self.assertEqual(menu(2,1,(0,0,0,0,400)),((50,75),(70,)))
        self.assertEqual(menu(2,1,(0,0,1500,1500)),BASE)
        self.assertEqual(menu(1,0,(0,1500,1500)),BASE)
        # Every legal path in a restricted template must have an exact action
        # in the union. Match raise-to values, never nearest percentages.
        def tree(role):
            t = Tree([671,451],apply(selected,role))
            return t.trunk+t.group
        union = tree('UU')
        def visit(smaller,i,j):
            a,b = smaller[i],union[j]
            self.assertEqual((a.kind,a.seat,a.amount,a.card),(b.kind,b.seat,b.amount,b.card))
            choices = dict(b.edges)
            for move,k in a.edges:
                self.assertIn(move,choices)
                visit(smaller,k,choices[move])
        for role in ('CC','HH','CU','UC','HU','UH','DU','UD'):
            visit(tree(role),0,0)

    def test_rule_oracle(self):
        # Calculate from the two commitments and current pot, independently of target().
        for menu in [WIDE]+[(s,(r,)) for s in SIZES for r in (50,70)]:
            for pot in (2000,2800,3320,5000,11200,16128,19998):
                cap = 10000-pot//2
                def walk(mine,theirs,previous,count):
                    call = theirs-mine
                    matched = pot+mine+theirs+call
                    effective = cap-theirs
                    legal = set()
                    if effective and Decimal(effective)/matched<=Decimal('1.5'):
                        legal.add(cap)
                    if effective and (not call or count<2):
                        for pct in menu[int(call>0)]:
                            added = int((Decimal(matched)*pct/100).to_integral_value(ROUND_HALF_UP))
                            if added>=effective:legal.add(cap)
                            elif added>=previous:legal.add(mine+call+added)
                    self.assertEqual(sorted(legal),target(menu,pot,theirs,previous,count))
                    for z in legal:
                        walk(theirs,z,z-theirs,count+int(call>0 and z<cap))
                walk(0,0,100,0)


if __name__=='__main__':unittest.main()
