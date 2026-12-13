"""Reopen a solve in a separate process and verify the public acceptance gates."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from audit import Ranks
from fixtures import public
from game import check, loads
from reader import metadata, query

BASELINE = "a8ce98bcfacd23662d9040fd200d83bfbd0be595b235ee45afd61e7ca5f2fe1c"
INDEX = "71dc0a905fcd5d3a7c5f71f9d9d4b28296b2205e3d6b0027f8172c1cbbe1dac0"


def action(index):
    return dict(kind="action", index=index)


def deal(card):
    return dict(kind="deal", card=card)


def verify(archive, receipt):
    check(receipt["ok"] and archive.suffix == ".rlp", "no committed result")
    with archive.open("rb") as fp:
        game, t, s = metadata(fp, receipt["manifestSha256"])
        for key, value in s.items():
            if key != "archiveBytes":
                check(receipt[key] == value, "receipt mismatch: " + key)
        is_baseline = s["inputSha256"] == BASELINE
        check(is_baseline or game.spec == public(), "unexpected fixture")
        check(t.nodes == (2348076 if is_baseline else 2628007), "nodes")
        check(
            s["gpu"]["rounds"] == 256 and s["contextVerified"],
            "training",
        )
        gpu, memory = s["gpu"], s["memory"]
        check(
            s["limitBytes"]
            >= memory["local_peak"]
            >= memory["local_floor"]
            >= gpu["owned"]
            and memory["nonlocal_peak"] <= memory["nonlocal_base"],
            "residency",
        )
        if is_baseline:
            check(
                abs(gpu["bb_ev"] - 1.9813123705553541) < 0.00001, "GPU baseline drift"
            )
        ranks = Ranks(game)
        h = sha256()
        for columns in ranks.lookup:
            for data in columns:
                h.update(len(data).to_bytes(4, "little"))
                h.update(data)
        if is_baseline:
            check(h.hexdigest() == INDEX, "rank lookup drift")

        def page(path):
            return query(fp, game, t, path, 0)

        x = action(0)
        called = [action(1), action(1)]
        turn = called + [deal("Qh")]
        river = turn + [x, x, deal("Jc")]
        check(
            len(page(called)["deals"]) == 49
            and len(page(turn + [x, x])["deals"]) == 48,
            "chance",
        )
        check(page(river + [x, x])["reason"] == "showdown", "showdown")
        check(page([action(1), x])["reason"] == "fold", "fold")
        if is_baseline:
            jam = [action(1), action(2)]
            check(
                page(jam)["actions"][-1] == dict(kind="raise-to", toCbb=9000, jam=True),
                "jam",
            )
            end = jam + [action(2), action(1), deal("Qh"), deal("Jc")]
            check(page(end)["reason"] == "showdown", "all-in runout")
        rows = 0
        for path in ([], turn, river, river + [x]):
            first = page(path)
            check(
                first["kind"] == "decision" and first["absoluteReach"] > 0, "decision"
            )
            width = t.widths[first["actor"]]
            for start in range(0, width, 100):
                part = query(fp, game, t, path, start)
                check(len(part["rows"]) == min(100, width - start), "page width")
                for row in part["rows"]:
                    mix = row["strategy"]
                    if any(c in row["combo"] for c in first["board"]):
                        check(mix is None and row["reach"] == 0, "blocker")
                    else:
                        check(
                            len(mix) == len(first["actions"])
                            and abs(sum(mix) - 1) < 1e-10,
                            "mix",
                        )
                    rows += 1
        return dict(
            fixture="PR15" if is_baseline else "holdout",
            device=s["device"]["name"],
            driverApi=s["device"]["driverApi"],
            buildSha256=s["buildSha256"],
            inputSha256=s["inputSha256"],
            manifestSha256=s["manifestSha256"],
            rankIndexSha256=h.hexdigest(),
            archiveBytes=s["archiveBytes"],
            handCounts=t.widths,
            publicNodes=t.nodes,
            allocatedBytes=gpu["owned"],
            cudaDeltaBytes=gpu["cuda_delta"],
            localPeakBytes=memory["local_peak"],
            localFloorBytes=memory["local_floor"],
            nonlocalPeakBytes=memory["nonlocal_peak"],
            nonlocalBaseBytes=memory["nonlocal_base"],
            residentSamples=memory["resident_samples"],
            rounds=gpu["rounds"],
            trainingSeconds=gpu["train_s"],
            validationSeconds=s["validationSeconds"],
            totalSeconds=receipt["totalSeconds"],
            reopenedRows=rows,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, loads(args.receipt.read_bytes())), indent=2))
