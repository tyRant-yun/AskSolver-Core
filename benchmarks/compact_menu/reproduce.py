"""Reproduce on the private workstation. 'verify' never launches a solver."""
import argparse
from pathlib import Path
import subprocess
import sys

from collect import raw, validate
from judge import build
from shape import HERE, check, verify

JOBS = [('proof2',40),('screen',165),('rb-CC',84),('rb-HH',84),
        ('rb-UU',103),('rb-CU',103),('rb-UC',103),('rb-HU',103),('rb-UH',103),
        ('mono-CC',62),('mono-HH',62),('rb-DU',55),('rb-UD',55)]


def run(script,*args):
    subprocess.run([sys.executable,'-B','-u',HERE/script,*args],check=True,cwd=HERE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['verify','run'])
    parser.add_argument('--name',default='compact-reproduction')
    params = parser.parse_args()
    run('test_shape.py')
    if params.action=='verify':
        validate(HERE/'results')
        run('figure.py','--check')
        run('costs.py','--check')
        return
    check(params.name.isascii() and params.name.replace('-','').isalnum(),'use a fresh run name')
    verify()
    dest = HERE.parents[1]/'target'/params.name
    dest.mkdir(exist_ok=False,parents=True)
    build(dest/'audit.dll')
    run('prepare.py',dest/'rb')
    for job,cap in JOBS:
        if job=='mono-CC':
            run('prepare.py',dest/'mono-cache','--mono')
        left = int(529-sum(raw(x)['seconds'] for x in dest.glob('*/state.json')))
        check(left>0,'time budget exhausted')
        run('guard.py',dest,job,str(min(cap,left)))
    run('collect.py','--collect',dest,'--out',dest/'report')
    run('costs.py','--out',dest/'report')
    run('figure.py','--out',dest/'report')
    print('Aggregate results',dest/'report')


if __name__=='__main__':
    main()
