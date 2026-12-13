"""Local acceptance: keep the validated GPU worker, export its actual final policy."""
import ctypes as C
import json
import os
import sys
from pathlib import Path
import time

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import watch
import worker
from rules import check, sha

def put_json(path, data):
    with path.open('x', encoding='utf-8') as fp:
        json.dump(data, fp, allow_nan=False, separators=(',', ':'))
        fp.flush()
        os.fsync(fp.fileno())

def capture():
    original_train = worker.train

    def train(folder, e, tree, solver, rounds, tag, start):
        original_verify = worker.verify
        pending = folder / 'native-pending'
        pending.mkdir()
        parent = e.pull
        files = {}

        def verify(*args, **kwargs):
            bank = {value.value: ix for ix, value in enumerate(solver.avg)}
            def pull(pointer, count):
                data = parent(pointer, count)
                ix = bank.get(pointer.value)
                if ix is not None and ix not in files:
                    expected = tree.units[0] if ix == 0 else tree.infos[ix-1][0]
                    check(count == expected and len(data) == count and data.itemsize == 4, 'snapshot bank length')
                    path = pending / f'bank-{ix:02}.f32'
                    with path.open('xb') as fp:
                        data.tofile(fp)
                        fp.flush()
                        os.fsync(fp.fileno())
                    files[ix] = dict(file=path.name, cells=count, bytes=path.stat().st_size, sha256=sha(path))
                return data
            e.pull = pull
            try:
                return original_verify(*args, **kwargs)
            finally:
                e.pull = parent

        worker.verify = verify
        try:
            original_train(folder, e, tree, solver, rounds, tag, start)
        finally:
            worker.verify = original_verify

        result = json.loads((folder/'result.json').read_bytes())
        check(0 <= result['fp64_pct'] < 0.5 and result['max_delta'] < 0.0002, 'independent quality gate')
        check(list(sorted(files)) == list(range(50)), ('missing banks', sorted(files)))
        check(sum(x['cells'] for x in files.values()) * 8 == tree.state, 'policy bytes vs training plan')
        initial_receipt = dict(
            protocol='riverline-resident-fp32-acceptance/1', source='validated-resident-replay',
            rounds=rounds, nodes=tree.nodes, board=[26,21,0], potCbb=2000, effectiveStackCbb=9000,
            bbOptions=[33,75], sbOptions=[75,100], flopOptions=[33,75], turnOptions=[50,75],
            rangeWidths=tree.widths, turnCards=e.cards,
            operandEncoding='little-endian-fp32-unnormalized-average-cfr',
            strategyBanks=[files[i] for i in range(50)],
            halfNashConvPct=result['fp64_pct'], bbEv=result['fp64_ev'],
        )
        # Build product-readable, bounded pages from the exact same policy bytes.
        from export_pages import pages
        payload = pages(e, tree, pending)
        put_json(pending/'review-pages.json', payload)
        initial_receipt['reviewPages'] = dict(file='review-pages.json', sha256=sha(pending/'review-pages.json'))
        put_json(pending/'manifest.pending.json', initial_receipt)

    worker.train = train

if __name__ == '__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':
        folder = Path(sys.argv[2])
        capture()
        worker.main(folder)
        pending = folder/'native-pending'
        health = json.loads((folder/'monitor.json').read_bytes())
        check(health['resident_samples']>0 and health['local_floor']>0
              and health['nonlocal_peak']<=health['nonlocal_base'], 'residency evidence absent')
        manifest = json.loads((pending/'manifest.pending.json').read_bytes())
        manifest['residency'] = {k:health[k] for k in ['resident_samples','local_peak','nonlocal_peak','nonlocal_base']}
        put_json(pending/'manifest.json', manifest)
        pending.rename(folder/'native')
    else:
        root=Path(sys.argv[1]).resolve()
        import msvcrt
        with (root/'single.lock').open('ab') as mutex:
            msvcrt.locking(mutex.fileno(),msvcrt.LK_NBLCK,1)
            job=root/'75-S-0-256-explore'
            job.mkdir()
            import subprocess
            subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',str(job)],
                           check=True,timeout=290)
