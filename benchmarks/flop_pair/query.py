"""Reopen one authenticated finalist. All paths use cbb, not action indexes."""

from contextlib import contextmanager
import json
import argparse
from pathlib import Path

from spot import check, digest, read, BEHIND, POT, profile
from inspect_policy import summarize
from reader import metadata
from seal import verify


def policy_path(folder, archive=None):
    link = folder / "external.json"
    if not link.exists():
        return folder / "policy.rlp"
    check(archive is not None, "provide the --archive root for the relocated policy")
    receipt = read(link)
    board = folder.parent.parent.name
    expected = f"{board}/{folder.name}/policy.rlp"
    check(
        folder.parent.name == "audit" and receipt["relative"] == expected,
        "incorrect external bank link",
    )
    path = (archive / expected).resolve()
    check(path.is_relative_to(archive.resolve()), "external bank outside archive root")
    check(path.stat().st_size == receipt["bytes"], "wrong external archive size")
    # metadata() authenticates the manifest and every bank against the job.
    return path


@contextmanager
def verified(folder, archive=None):
    result = read(folder / "result.json")
    r = read(folder / "receipt.json")
    status = read(folder / "status.json")
    banks = read(folder / "bank-digests.json")
    verify(banks, status)
    check(
        status["ok"]
        and result["manifest"] == status["manifestSha256"] == r["manifestSha256"]
        and result["input"] == r["inputSha256"] == digest(folder / "input.json")
        and result["strategy"] == banks["strategySha256"]
        and result["phase"] in ("validation", "holdback")
        and read(folder / "flow.json")["passed"],
        "expected a deep audited archive",
    )
    with policy_path(folder, archive).open("rb") as fp:
        g, t, m = metadata(fp, result["manifest"])
        check(
            (g.pot, g.stack, g.minimum) == (POT, BEHIND, 100)
            and g.spec["streetMenus"] == profile(result["pair"])["streetMenus"]
            and m["inputSha256"] == result["input"]
            and m["buildSha256"] == result["build"],
            "archived job identity",
        )
        ip = t.trunk[dict(t.trunk[0].edges)[0]]
        check([a for a, _ in ip.edges if a] == result["pair"], "policy/menu mismatch")
        fp.seek(0)
        yield fp, g, t, result


def query(folder, line="x", hand=None, archive=None):
    with verified(folder, archive) as (fp, g, t, _):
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
    p.add_argument(
        "--archive", type=Path, help="optional secondary disk root for holdbacks"
    )
    a = p.parse_args()
    print(
        json.dumps(
            query(a.folder, a.line, a.hand, a.archive), indent=2, allow_nan=False
        )
    )
