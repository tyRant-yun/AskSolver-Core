"""Shared host pipeline for the W3 and W4 cold experiments."""
from dataclasses import dataclass
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import os
import sys
from shutil import disk_usage
from time import perf_counter

PROFILING = Path(__file__).resolve().parents[1] / "profiling"
TARGET = PROFILING.parents[1] / "target"
sys.path.insert(0, str(PROFILING / "w2"))

from bench import check_proof, verified, runner
from cases import G
from compare import snapshot
from game import DCFR, check
from menus import WORKER, profile, public_spot, read
from protocol import schedule
from check_showdown import synthetic

ABBA = ("A1", "B1", "B2", "A2")


def w2_backend():
    base = verified(TARGET / "v01-checked.json")
    image = check_proof(TARGET / "w2-proof.json", base)
    return image, dict(W2_MODE="new", W2_SHA_base=base, W2_SHA_new=image)


def archive_reader(algorithm):
    if algorithm == DCFR:
        return None
    # The archive API binds its accepted DCFR identifier at module level.
    # Load a private reader so variant audit never changes the shared reader.
    spec = spec_from_file_location("_experiment_reader", WORKER / "reader.py")
    reader = module_from_spec(spec)
    spec.loader.exec_module(reader)
    reader.DCFR = algorithm
    return reader.metadata


@dataclass
class Job:
    audit: dict
    status: dict
    receipt: dict
    timeline: dict
    signature: dict
    before: str
    query_s: float
    tts_s: float


def prepare_host():
    # Historically the ledger imports the audit stack before the solve timer.
    runner.env()
    from ledger import timings

    return timings


def synthetic_input(cards):
    return synthetic(dict(public_spot(), board=cards), 671, 451), profile(*G)


def run_job(out, config, cards, points, target, script, env, algorithm, *, check_root=None):
    from seal import record

    check(not out.exists() and disk_usage(out.parent).free > (config["disk_reserve_gib"] << 30),
          "fresh path and space")
    spot, chosen = synthetic_input(cards)
    plan = schedule(points[-1], points[:-1], target)
    read_metadata = archive_reader(algorithm)
    call_worker = partial(runner.worker, script=script, process_env=dict(os.environ, **env))
    before = snapshot()
    print("start", out, target, before, flush=True)

    start = perf_counter()
    audit, _, status = runner.solve(
        out, spot, chosen, plan, exploratory=True, workers=4,
        timeout=config["timeout_s"], cancel=out / "STOP",
        call_worker=call_worker, read_metadata=read_metadata,
    )
    q = perf_counter()
    if check_root is not None:
        manifest = status["manifestSha256"]
        page = call_worker(["query", out / "policy.rlp", "[]", "--manifest", manifest],
                           out / "root.json")
        check_root(page, manifest)
    end = perf_counter()

    receipt, timeline = read(out / "receipt.json"), read(out / "timeline.json")
    runner.validate(out, spot, chosen, plan, exploratory=True)
    signature = record(out, read_metadata=read_metadata)
    return Job(audit, status, receipt, timeline, signature, before, end - q, end - start)
