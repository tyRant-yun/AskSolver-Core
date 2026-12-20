"""Measure an isolated Study viewer's first query and persistent page latency."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


class BenchmarkError(Exception):
    pass


def path_value(value):
    if not isinstance(value, list) or any(
        not (
            (type(step) is int and step >= 0)
            or (isinstance(step, str) and len(step) == 2
                and step[0] in "23456789TJQKA" and step[1] in "cdhs")
        )
        for step in value
    ):
        raise ValueError("expected a path array of action indices and deal cards")
    return value


def read_paths(args):
    if args.paths_file:
        values = json.loads(args.paths_file.read_text(encoding="utf-8-sig"))
        if not isinstance(values, list) or not values:
            raise ValueError("--paths-file must contain a nonempty array of paths")
    else:
        values = [json.loads(value) for value in args.path] if args.path else [[]]
    return [path_value(value) for value in values]


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number of seconds")
    return number


def response(data, operation):
    if not data:
        raise BenchmarkError(f"{operation}: viewer closed stdout without replying")
    try:
        value = json.loads(data)
    except (UnicodeError, ValueError) as exc:
        raise BenchmarkError(f"{operation}: invalid JSON reply") from exc
    if not isinstance(value, dict):
        raise BenchmarkError(f"{operation}: expected a JSON object")
    if "error" in value:
        raise BenchmarkError(f"{operation}: {value['error']}")
    return value


def decision_reply(data, operation, path):
    value = response(data, operation)
    if value.get("path") != path or value.get("kind") != "decision":
        raise BenchmarkError(f"{operation}: expected a decision at the requested path")
    return value


def cold_samples(command, cwd, path, count, timeout):
    command = [*command, "node", "--path", json.dumps(path)]
    samples = []
    for index in range(count):
        operation = f"cold node sample {index + 1}, path {path!r}"
        started = perf_counter()
        try:
            result = subprocess.run(
                command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise BenchmarkError(f"{operation}: timed out after {timeout:g} s") from exc
        if result.returncode:
            if result.stdout:
                response(result.stdout, operation)
            raise BenchmarkError(f"{operation}: viewer exited with code {result.returncode}")
        decision_reply(result.stdout, operation, path)
        samples.append(perf_counter() - started)
    return samples


def timed_call(executor, call, operation, timeout):
    future = executor.submit(call)
    try:
        return future.result(timeout=timeout)
    except TimeoutError as exc:
        raise BenchmarkError(f"{operation}: timed out after {timeout:g} s") from exc
    except OSError as exc:
        raise BenchmarkError(f"{operation}: viewer pipe failed: {exc}") from exc


def page_requests(paths, starts, count, seed):
    rng = random.Random(seed)
    requests = [
        {"op": "page", "path": path, "seat": seat, "start": start}
        for path in paths
        for seat in (0, 1)
        for start in starts
    ]
    issued = 0
    while issued < count:
        rng.shuffle(requests)
        for request in requests[:count - issued]:
            yield request
            issued += 1


def session_samples(command, cwd, paths, starts, count, seed, timeout):
    samples = []
    with subprocess.Popen(
        [*command, "serve"], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process, ThreadPoolExecutor(max_workers=1) as executor:

        def exchange(payload):
            process.stdin.write(payload)
            process.stdin.flush()
            return process.stdout.readline()

        try:
            data = timed_call(executor, process.stdout.readline, "serve startup", timeout)
            if response(data, "serve startup").get("ready") is not True:
                raise BenchmarkError("serve startup: expected ready=true")
            phase_started = perf_counter()
            for index, request in enumerate(page_requests(paths, starts, count, seed), 1):
                path, seat, start = request["path"], request["seat"], request["start"]
                operation = f"page sample {index}, path {path!r}, seat {seat}, start {start}"
                payload = (json.dumps(request) + "\n").encode("utf-8")
                started = perf_counter()
                data = timed_call(executor, lambda: exchange(payload), operation, timeout)
                page = decision_reply(data, operation, path)
                rows = page.get("rows")
                total = page.get("total")
                if (page.get("seat") != seat or page.get("start") != start
                        or type(total) is not int or total < 0 or not isinstance(rows, list)
                        or len(rows) != min(100, max(0, total - start))):
                    raise BenchmarkError(f"{operation}: reply does not match the requested page")
                samples.append(perf_counter() - started)
            elapsed = perf_counter() - phase_started
            process.stdin.close()
            try:
                exit_code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                raise BenchmarkError(f"serve shutdown: timed out after {timeout:g} s") from exc
            if exit_code:
                raise BenchmarkError(f"serve shutdown: viewer exited with code {exit_code}")
        finally:
            # End a blocked read or write before the executor joins its worker.
            if process.poll() is None:
                process.kill()
    return samples, elapsed


def latency(samples):
    ordered = sorted(samples)
    return {
        "samples": len(samples),
        "p50_ms": median(samples) * 1000,
        "p95_ms": ordered[math.ceil(len(samples) * 0.95) - 1] * 1000,
    }


def run(args):
    paths = read_paths(args)
    starts = args.start or [0]
    viewer = args.viewer.resolve(strict=True)
    archive = args.archive.resolve(strict=True)
    with TemporaryDirectory(prefix="study-bench-") as directory:
        bundled = Path(directory) / "viewer.pyz"
        shutil.copyfile(viewer, bundled)
        command = [sys.executable, "-I", "-S", "-B", str(bundled), str(archive), args.digest]
        cold = cold_samples(command, directory, paths[0], args.cold_runs, args.timeout)
        pages, elapsed = session_samples(
            command, directory, paths, starts, args.page_runs, args.seed, args.timeout
        )
    return {
        "cold_node": {"path": paths[0], **latency(cold)},
        "session_page": {
            "path_count": len(paths),
            "seed": args.seed,
            "starts": starts,
            **latency(pages),
            "pages_per_second": len(pages) / elapsed,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("viewer", type=Path, metavar="VIEWER.pyz")
    parser.add_argument("archive", type=Path, metavar="ARCHIVE")
    parser.add_argument("digest", metavar="DIGEST")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--path", action="append", help="JSON decision path, repeatable")
    selection.add_argument("--paths-file", type=Path, help="UTF-8 JSON array of decision paths")
    parser.add_argument("--cold-runs", type=positive_int, default=5)
    parser.add_argument("--page-runs", type=positive_int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=nonnegative_int, action="append",
                        help="zero-based hand offset, repeatable (default: 0)")
    parser.add_argument("--timeout", type=positive_seconds, default=30, metavar="SECONDS")
    args = parser.parse_args()
    try:
        result = run(args)
    except (BenchmarkError, OSError, ValueError) as exc:
        parser.exit(1, f"bench: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
