"""One new directory per job. Failure receipts survive and never become results."""

import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter as now

from menus import HERE, WORKER, build_input, check, digest, read, table, write


class Rejected(RuntimeError):
    pass


def worker(args, receipt, timeout=120, *, script=None, process_env=None):
    script = WORKER / "worker.py" if script is None else script
    cmd = [sys.executable, "-B", str(script), *map(str, args)]
    start = now()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout, env=process_env)
        row = json.loads(p.stdout)
        check(
            row["protocol"] == "riverline-cuda-worker/1"
            and (p.returncode == 0) == row["ok"],
            "worker exit mismatch",
        )
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as err:
        write(receipt, dict(ok=False, code=type(err).__name__, elapsed=now() - start))
        raise Rejected(str(receipt)) from err
    write(receipt, row)
    if not row["ok"]:
        raise Rejected(f"{row['code']} {row.get('message', '')} ({receipt})")
    return row


def fingerprint():
    files = sorted(list(HERE.glob("*.py")) + list(HERE.glob("*.cpp")))
    return {p.name: digest(p) for p in files}


def solve(
    folder,
    spot,
    chosen,
    schedule,
    *,
    scan=False,
    exploratory=False,
    workers=4,
    cap=10 << 30,
    timeout=3600,
    cancel=None,
    call_worker=None,
    read_metadata=None,
):
    if call_worker is None:
        call_worker = worker
    start = now()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    status = dict(
        ok=False,
        board=spot["board"],
        schedule=schedule,
        scan=scan,
        exploratory=exploratory,
        python=platform.python_version(),
        sources=fingerprint(),
    )
    try:
        spec = build_input(spot, chosen)
        request = folder / "input.json"
        write(request, spec)
        archive = folder / "policy.rlp"
        manifest = folder / "receipt.json"
        params = ["--cap", cap, "--timeout", timeout]
        if cancel is not None:
            params.extend(["--cancel", cancel])
        pre = call_worker(["preflight", request, *params], folder / "preflight.json")
        check(
            pre["admission"] == "estimated" and pre["inputSha256"] == digest(request),
            "preflight input",
        )
        start_worker = now()
        status["preflight_s"] = start_worker - start
        trace = folder / "residency.csv.gz"
        result = call_worker(
            ["solve", request, archive, "--trace", trace, *params, *schedule],
            manifest,
            timeout + 60,
        )
        from telemetry import confirm

        confirm(result, trace)
        status["worker_s"] = now() - start_worker
        check(
            result["inputSha256"] == digest(request)
            and pre["device"]["uuid"] == result["device"]["uuid"]
            and result["publicNodes"] == pre["publicNodes"]
            and result["estimatedGpuBufferBytes"] == pre["estimatedGpuBufferBytes"],
            "solve identity",
        )
        # Import the evaluator only after the GPU worker exits.
        from evaluate import evaluate

        audit, rows = evaluate(
            archive, result["manifestSha256"], scan=scan, workers=workers,
            read_metadata=read_metadata,
        )
        write(folder / "audit.json", audit)
        if scan:
            table(folder / "screen.csv", rows)
        status.update(
            nodes=result["publicNodes"],
            iterations=result["gpu"]["rounds"],
            stop=result["stopReason"],
            sameTreeHalfPct=audit["half_pct"],
            manifestSha256=result["manifestSha256"],
            localPeak=result["memory"]["local_peak"],
            inputSha256=result["inputSha256"],
            archiveBytes=archive.stat().st_size,
        )
        if not exploratory and audit["half_pct"] > 0.5:
            raise Rejected(f"solver gap exceeds research threshold ({folder})")
        status["ok"] = True
        return audit, rows, status
    except BaseException as err:
        status["failure"] = type(err).__name__
        raise
    finally:
        status["end_to_end_s"] = now() - start
        write(folder / "status.json", status)


def validate(folder, spot, chosen, schedule, scan=False, *, exploratory=False):
    """Exact reuse, including private input bytes, stop schedule and authenticated result."""
    from evaluate import resident

    folder = Path(folder)
    status = read(folder / "status.json")
    result = read(folder / "receipt.json")
    pre = read(folder / "preflight.json")
    audit = read(folder / "audit.json")
    resident(result)
    if "traceSha256" in result:
        from telemetry import confirm

        confirm(result, folder / "residency.csv.gz")
    check(
        status["ok"]
        and status["schedule"] == schedule
        and status["scan"] == scan
        and status.get("exploratory", False) == exploratory
        and pre["ok"]
        and result["ok"]
        and digest(folder / "input.json")
        == status["inputSha256"]
        == result["inputSha256"]
        == pre["inputSha256"]
        and read(folder / "input.json") == build_input(spot, chosen)
        and result["manifestSha256"] == status["manifestSha256"]
        and result["publicNodes"] == status["nodes"] == pre["publicNodes"]
        and audit["gpu_max_delta"] < 0.0002
        and (exploratory or audit["half_pct"] <= 0.5)
        and audit["zero_sum"] < 1e-7
        and (not scan or (folder / "screen.csv").is_file()),
        f"cannot reuse {folder}",
    )
    return status


def env():
    # Tiny matrix products in the flop backup do not merit a second thread pool.
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"
