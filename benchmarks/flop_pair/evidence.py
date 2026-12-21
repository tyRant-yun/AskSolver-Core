"""Export explicitly scoped non-identifying measurements. Private files stay local."""

import argparse
import json
from pathlib import Path
import re
import shutil

from measure import (
    ARMS,
    DEV,
    HOLDOUT,
    PIN,
    TRIALS,
    check,
    digest,
    read,
    safe_home,
    write,
)
from run import pool
from spot import BASE, CAP, FIXED, REFERENCE, describe, reference
from menus import build_input
from spot import profile
from telemetry import confirm
from evaluate import resident
from seal import verify as verify_seal

DEVICE = ("name", "driverApi", "cudaFreeBytes", "nvmlFreeBytes")
PLAN = (
    "protocol",
    "inputSha256",
    "publicNodes",
    "handCounts",
    "fp32TableBytes",
    "scratchBytes",
    "staticBytes",
    "mapBytes",
    "descriptorBytes",
    "estimatedGpuBufferBytes",
    "runtimeMarginBytes",
    "reserveBytes",
    "limitBytes",
    "admission",
    "availableBytes",
    "ok",
    "code",
)
FIELDS = PLAN + (
    "buildSha256",
    "algorithm",
    "schedule",
    "gpu",
    "readbackBytes",
    "memory",
    "contextVerified",
    "traceSha256",
    "validationSeconds",
    "policyValidated",
    "stopReason",
    "secondsThroughValidation",
    "manifestSha256",
    "totalSeconds",
    "quality",
)
PRIVATE = re.compile(
    r'GPU-[\da-fA-F]{8}-|"(?:workerPid|uuid|weights|masks|privateCards)"\s*:|[A-Za-z]:[\\/](?:Users|Riverline)'
)


def safe_json(row):
    text = json.dumps(row, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    check(not PRIVATE.search(text), "private field")
    return text


def receipt(raw):
    return {
        **{k: raw[k] for k in FIELDS if k in raw},
        "device": {k: raw["device"][k] for k in DEVICE},
    }


def collect(directory, out, label, devices):
    pre = read(directory / "preflight.json")
    r = read(directory / "receipt.json")
    check(r["device"]["uuid"] == pre["device"]["uuid"], "wrong device")
    devices.add(pre["device"]["uuid"])
    status = read(directory / "status.json")
    trace = directory / "residency.csv.gz"
    coverage = confirm(r, trace)
    resident(r)
    check(
        r["inputSha256"] == pre["inputSha256"] == digest(directory / "input.json")
        and r["manifestSha256"] == status["manifestSha256"],
        "job identity mismatch",
    )
    target = out / (label.replace("/", "-") + ".csv.gz")
    check(not target.exists(), "existing trace")
    shutil.copyfile(trace, target)
    record = dict(
        label=label,
        preflight=receipt(pre),
        receipt=receipt(r),
        trace=target.name,
        coverage=coverage,
        audit=read(directory / "audit.json"),
        status=status,
    )
    for name, key in (
        ("flow", "flow"),
        ("result", "result"),
        ("bank-digests", "banks"),
        ("done", "done"),
    ):
        p = directory / (name + ".json")
        if p.is_file():
            record[key] = read(p)
    if "banks" in record:
        verify_seal(record["banks"], status)
    return record


def calibration(pilot, out):
    out.mkdir(parents=True, exist_ok=False)
    devices = set()
    spots = {str(n): receipt(read(pilot / f"{n}bb-pre.json")) for n in [100, 40, 30]}
    records = {
        k: collect(pilot / k, out, k, devices)
        for k in ("cal30", "fixed256", "plus192", "dcfr640")
        if (pilot / k / "receipt.json").exists()
    }
    before, after = records["cal30"], records["fixed256"]
    check(
        len(devices) == 1
        and before["receipt"]["inputSha256"] == after["receipt"]["inputSha256"]
        and before["receipt"]["schedule"]["checkpoints"]
        == after["receipt"]["schedule"]["checkpoints"]
        and before["receipt"]["buildSha256"] != after["receipt"]["buildSha256"]
        and not before["flow"]["passed"]
        and after["flow"]["passed"],
        "invalid calibration",
    )
    data = dict(
        base=BASE,
        fix="01f6e6d41da12a332b22d7df067f84a93599dc02",
        source=REFERENCE,
        fixed=FIXED,
        preflight=spots,
        jobs=records,
    )
    safe_json(data)
    write(out / "calibration.json", data)


def export(home, out, source, board, partial=False):
    path = home / board
    spot, _ = reference(source, board)
    seen, finals = pool(path)
    devices = set()
    out.mkdir(parents=True, exist_ok=False)
    jobs = []
    control = {}
    for k in ARMS:
        d = path / k
        control[k] = dict(
            launch=read(d / "launch.json"),
            arm=read(d / "arm.json"),
            selection=read(d / "selection.json"),
            clock=read(path / (k + "-clock.json")),
            proposals=[read(p) for p in sorted(d.glob("proposal-*.json"))],
        )
        if k != "fixed":
            jobs.extend(d / f"probe-{i + 1:02}" for i in range(TRIALS))
        jobs.append(d / "final")
    missing = []
    for a, b in sorted(set(seen) - set(finals)):
        d = path / "audit" / f"{a}-{b}"
        if (d / "done.json").exists():
            jobs.append(d)
        else:
            missing.append([a, b])
    check(not missing or partial, "complete the independent holdback audit first")
    joint = path / "common"
    common = read(joint / "comparison.json")
    pre = read(joint / "preflight.json")
    devices.add(pre["device"]["uuid"])
    check(
        read(joint / "input.json")
        == build_input(spot, profile(common["shape"]["prices"]))
        and pre["inputSha256"] == digest(joint / "input.json"),
        "wrong joint game",
    )
    with (out / "jobs.jsonl").open("x", encoding="utf-8", newline="\n") as fp:
        for directory in jobs:
            key = directory.relative_to(path).as_posix()
            item = collect(directory, out, key, devices)
            r = item["result"]
            check(
                read(directory / "input.json") == build_input(spot, profile(r["pair"]))
                and r["shape"] == describe(spot, r["pair"])
                and r["shape"]["admissionBytes"] <= CAP,
                "unexpected input",
            )
            fp.write(safe_json(item) + "\n")
    check(len(devices) == 1, "several GPU identities in one study")
    data = dict(
        settings=PIN,
        board=board,
        control=control,
        completed=read(path / "complete.json"),
        common=common,
        preflight=receipt(pre),
        same_device=True,
        missing=missing,
    )
    safe_json(data)
    write(out / "control.json", data)


def seal(root):
    files = {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    write(root / "sha256.json", files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=safe_home)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", type=safe_home)
    p.add_argument("--board", choices=[DEV, HOLDOUT])
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    if a.pilot:
        calibration(a.pilot, a.out / "pilot")
    for board in [a.board] if a.board else (DEV, HOLDOUT):
        export(a.home, a.out / board, a.source, board, a.partial)
    seal(a.out)
