"""Reproducible storage workload: python -B -S -m study.bench_store."""

import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from time import perf_counter

from .store import Study, write


_TURN = ["2c", "7d", "Jh", "9s"]
_RIVERS = [r + s for r in "23456789TJQKA" for s in "cdhs" if r + s not in _TURN]
_HANDS = ["".join(pair) for pair in itertools.combinations(_RIVERS, 2)][:1000]
_NODES = {
    (): (0, ["check", "bet-to:100"]),
    (0,): (1, ["check", "bet-to:100"]),
    (1,): (1, ["fold", "call"]),
    (0, 1): (0, ["fold", "call"]),
    **{path: (None, []) for path in [(0, 0), (1, 0), (1, 1), (0, 1, 0), (0, 1, 1)]},
}


def reports():
    """Generate high entropy FP64 test data, not actual poker statistics."""
    rand = random.Random(774).random

    def row(combo, river, acting):
        live = river not in (combo[:2], combo[2:])
        p = rand()
        reach, opp = (rand(), rand() * 1000) if live else (0., 0.)
        return dict(combo=combo, reach=reach, opponentMass=opp, jointMass=reach * opp,
                    eq=rand() if live else None, ev=2 * rand() if live else None,
                    strategy=[p, 1-p] if live and acting else None,
                    actionEv=[rand(), rand()] if live and acting else None)

    def node(path, actor, actions):
        river = path[0] if path else None
        return dict(path=path, board=_TURN + path[:1], actions=actions, actor=actor,
                    kind=("decision" if actions else "terminal") if path else "chance",
                    frequencies=[.5, .5] if actions else None, eq=[.5, .5], ev=[1., 1.],
                    absoluteReach=(.5 ** (len(path) - 1) / 48) if path else 1., potBb=2.,
                    rows=[[row(c, river, seat == actor) for c in _HANDS] for seat in (0, 1)])

    yield node([], None, [])
    for river in _RIVERS:
        for path, (actor, actions) in _NODES.items():
            yield node([river, *path], actor, actions)


def bench():
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "synthetic.rls"
        start = perf_counter()
        digest = write(file, {"purpose": "synthetic"}, reports())
        write_s = perf_counter() - start
        start = perf_counter()
        subprocess.run([sys.executable, "-B", "-S", "-m", "study.bench_store",
                        str(file), digest], check=True)
        cold_ms = 1e3 * (perf_counter() - start)
        rng = random.Random(182)
        paths = [()] + [(river, *p) for river in _RIVERS for p in _NODES]
        times = []
        with Study(file, digest) as study:
            for _ in range(1000):
                args = rng.choice(paths), rng.randrange(2), rng.randrange(901)
                start = perf_counter()
                page = study.page(*args)
                times.append(1e3 * (perf_counter() - start))
                assert len(page["rows"]) == 100
            start = perf_counter()
            study.verify()
            verify_s = perf_counter() - start
        times.sort()
        print(json.dumps(dict(nodes=len(paths), rows=len(paths) * 2000,
                              bytes=file.stat().st_size, generateAndWriteS=write_s,
                              verifyS=verify_s, newProcessMs=cold_ms,
                              p50Ms=times[499], p95Ms=times[949]), indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        bench()
    else:
        start = perf_counter()
        with Study(*sys.argv[1:]) as study:
            page = study.page([], 0)
            assert len(page["rows"]) == 100
            print("openAndFirstPageMs", 1e3 * (perf_counter() - start))
