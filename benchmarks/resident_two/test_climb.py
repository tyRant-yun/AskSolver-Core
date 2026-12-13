"""CPU-only checks of the historical control and deliberately damaged copies."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from climb import HERE, GIB, jobs, plan, records, review, trial
from guard import write


class Gate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.tables = {k:records(HERE/'results'/k) for k in
                       ('roots.csv','resources.csv','jobs.csv','errors.csv')}
        (self.out/'versions.json').write_bytes((HERE/'results/versions.json').read_bytes())

    def verdict(self):
        for name,rows in self.tables.items():
            write(self.out/name,rows)
        return review(self.out,'33-120')

    def candidate(self,key):
        return next(r for r in self.tables[key] if r['job']=='120-120-1-256-diff')

    def test_historical_pair(self):
        v=self.verdict()
        self.assertFalse(v['reasons'])
        self.assertAlmostEqual(v['peak_saved_gib'],2.09376526)
        self.assertEqual(v['slots_over_1pp'],760)

    def test_mismatched_tree(self):
        self.candidate('roots.csv')['bb']='75'
        with self.assertRaises(ValueError):self.verdict()

    def test_missing_pair(self):
        with self.assertRaises(ValueError):review(HERE/'results','split')

    def test_nonlocal(self):
        self.candidate('resources.csv')['nonlocal_peak']=2*GIB
        with self.assertRaises(ValueError):self.verdict()

    def test_quality_and_memory(self):
        self.candidate('roots.csv')['fp64_ev']=1.99
        self.candidate('resources.csv')['local_peak']=int(9.3*GIB)
        self.tables['errors.csv'][1]['lost']=1
        self.tables['errors.csv'][-1]['max_err']=.03
        v=self.verdict()
        self.assertEqual(v['decision'],'hold')
        self.assertEqual(len(v['reasons']),4)

    def test_storage_only(self):
        a,b=plan('split','pair',10*GIB)
        self.assertEqual([k for k in a if a[k]!=b[k]],
                         ['half','average','explicit','needed','spare'])
        self.assertEqual(a['explicit']-b['explicit'],2*a['river_slots'])
        self.assertFalse(plan('split','river16',6*GIB)[0]['admit'])
        self.assertEqual(jobs('split','river16'),['75-S-1-256-train'])

    def test_refusal_stops_pair(self):
        # The supervisor can exit normally on a denied allocation.
        with patch('replay.prepare_run',return_value=(self.out,self.out)), \
             patch('climb.subprocess.check_output',return_value='base'), \
             patch('climb.subprocess.run') as run:
            with self.assertRaisesRegex(ValueError,'not admitted'):
                trial('mock','split','pair',400)
            self.assertEqual(run.call_count,1)
            self.assertEqual(run.call_args.args[0][-1],'75-S-0-256-save:398')


if __name__=='__main__':unittest.main()
