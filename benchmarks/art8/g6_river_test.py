"""Run the training and frozen kernels against the synthetic pair oracle."""
import argparse
from array import array
from contextlib import closing
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fixture import ROOT, baseline, require
from backend import showdown_image
from g4_river import _tables
import river_probe


def check(h, v, options):
    from driver import BudgetedDriver, F, U, Q

    with patch.object(river_probe, "tables", wraps=river_probe.tables) as tables:
        data, truth = river_probe.fixture(h, v, 12)
        hands, opp, _ = tables.call_args.args
    reach, *cols, rows, hero = data
    for i in range(0, len(rows), 4):
        rows[i + 1] |= rows[i] << 11
    packed = [array("I", x) for x in _tables(hands, opp, cols)]
    code = showdown_image(SimpleNamespace(widths=[h, v]), options)
    with closing(BudgetedDriver()) as d:
        params = [d.upload(F, reach), *[d.upload(U, a) for a in packed], U(h), U(v), d.upload(U, rows)]
        module = d.module_data(code)
        for name, last, tol in (("showdown", d.upload(U, hero), 1.5e-7),
                                ("showdown_train", d.upload(Q, opp), 1e-5)):
            out = d.upload(F, [math.nan] * (12 * h))
            d.launch(d.invocation(d.function(module, name), 64, 12, out, *params, last))
            got = d.read(out, 12 * h)
            require(all(map(math.isfinite, got)), name + " non-finite output")
            worst = 0
            for i, (value, norm) in truth.items():
                err = abs(got[i] - value)
                require(err <= tol * norm + 2**-149, f"{name} {h}/{v} hand {i}: {err} vs {norm}")
                if norm:
                    worst = max(worst, err / norm)
            print(h, v, name, len(truth), worst, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("--nvrtc", type=Path, default=ROOT / "target/profile-nvrtc/nvidia/cuda_nvrtc/bin")
    options = parser.parse_args()
    options.nvrtc = options.nvrtc.resolve()
    options.river = options.g3_scan = options.g3_terminal = options.g4_river = options.g6_river = True
    options.g5_river = False
    cases = [(int(row["OOP"]), int(row["IP"])) for row in baseline().values()]
    for x, y in [*cases, (1, 1), (5, 8), (800, 800)]:
        for h, v in dict.fromkeys(((x, y), (y, x))):
            check(h, v, options)
