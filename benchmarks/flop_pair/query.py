"""Reopen one authenticated finalist. All paths use cbb, not action indexes."""

import json
import argparse
from pathlib import Path

from spot import check, read
from inspect_policy import opened, summarize


def query(folder, line="x", hand=None):
    result = read(folder / "result.json")
    check(
        result["phase"] in ("validation", "holdback")
        and read(folder / "flow.json")["passed"],
        "expected a deep audited archive",
    )
    with opened(folder) as session:
        fp, g, t = session
        ip = t.trunk[dict(t.trunk[0].edges)[0]]
        check([a for a, _ in ip.edges if a] == result["pair"], "policy/menu mismatch")
        return summarize(fp, g, t, line, hand)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--line",
        default="x",
        help="x check, c call, f fold, jam, actual cbb or dealt card",
    )
    p.add_argument("--hand", help="optional four-character physical hand")
    a = p.parse_args()
    print(json.dumps(query(a.folder, a.line, a.hand), indent=2, allow_nan=False))
