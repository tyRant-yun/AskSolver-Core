"""Record the 50 archived strategy checksums independent of device and timing metadata.

This reads after the worker and FP64 audit. It never creates, rewrites or removes
a strategy. Private inputs, individual hand rows, driver UUID and PID stay local.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from menus import DEV, HOLDOUT, check, digest, read, write
from game import MAGIC
from reader import metadata


def strategy_id(banks):
    check(
        len(banks) == 50
        and all(len(x) == 64 and len(bytes.fromhex(x)) == 32 for x in banks),
        "expected 50 archive bank hashes",
    )
    return sha256(b"".join(bytes.fromhex(x) for x in banks)).hexdigest()


def verify(note, status):
    check(
        note["format"] == "riverline-policy-digests/1"
        and note["strategySha256"] == strategy_id(note["banks"])
        and note["manifestSha256"] == status["manifestSha256"]
        and note["inputSha256"] == status["inputSha256"]
        and note["bytes"] == status["archiveBytes"],
        "unbound strategy digests",
    )


def record(job, again=False, *, read_metadata=None):
    if read_metadata is None:
        read_metadata = metadata
    status = read(job / "status.json")
    anchor = read(job / "receipt.json")["manifestSha256"]
    check(
        status["ok"]
        and status["manifestSha256"] == anchor
        and status["inputSha256"] == digest(job / "input.json"),
        "unauthenticated job",
    )
    dest = job / "bank-digests.json"
    if dest.exists() and not again:
        note = read(dest)
    else:
        with (job / "policy.rlp").open("rb") as fp:
            _, _, receipt = read_metadata(fp, anchor)
            fp.seek(-16, 2)
            n = int.from_bytes(fp.read(8), "little")
            check(0 < n <= 1 << 22 and fp.read(8) == MAGIC, "bad footer")
            fp.seek(-48 - n, 2)
            manifest = fp.read(n)
            check(sha256(manifest).hexdigest() == anchor, "manifest changed")
            banks = json.loads(manifest)["banks"]
        note = dict(
            format="riverline-policy-digests/1",
            manifestSha256=anchor,
            inputSha256=receipt["inputSha256"],
            bytes=receipt["archiveBytes"],
            strategySha256=strategy_id(banks),
            banks=banks,
        )
    verify(note, status)
    if dest.exists():
        check(read(dest) == note, "archived policy changed")
    else:
        write(dest, note)
    return note


def jobs_of(home):
    return sorted(
        set(
            v
            for key in ("index", "controls", "flop", "later", "challenge")
            if (home / (key + ".json")).exists()
            for v in read(home / (key + ".json")).values()
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--boards", nargs="+", choices=[DEV, *HOLDOUT], default=[DEV, *HOLDOUT]
    )
    p.add_argument(
        "--again",
        action="store_true",
        help="require all RLP archives and read all their banks again",
    )
    a = p.parse_args()
    for board in a.boards:
        home = a.root / board
        names = jobs_of(home)
        check(names, "no completed phase")
        ids = [record(home / name, a.again)["strategySha256"] for name in names]
        print(
            board,
            len(names),
            "solves",
            len(set(ids)),
            "distinct policy hashes",
            flush=True,
        )
