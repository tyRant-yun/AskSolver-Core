"""Validate the published experiment catalog using only the standard library."""

import argparse
import hashlib
import subprocess
import json
from pathlib import Path, PurePosixPath
import re
import sys


ROOT = Path(__file__).resolve().parents[2]
CATALOG = Path("docs/research/catalog.json")
ARCHIVE = Path("docs/research/archive-0da8eb11.json")
ARCHIVE_COMMIT = "0da8eb11242232ed79079d72a76e907e81355245"
ARCHIVE_TREE = "df1f4c5f0401cabf35a0f82c9a4239a5d8fb5d01"
ARCHIVE_PREFIXES = ("benchmarks/art8/", "benchmarks/tts/", "benchmarks/flop_pair/")
RETAINED = {"benchmarks/tts/w4/results/measurements.json",
            "benchmarks/tts/w4/results/8h7d2c.json"}
RETAINED.update({
    'benchmarks/flop_pair/results-index.json',
    'benchmarks/flop_pair/results/device/previous/rejected-receipt.json',
    'benchmarks/flop_pair/results/device/previous/rejected-timeline.json',
    'benchmarks/flop_pair/results/tables/routes.csv',
    'benchmarks/flop_pair/settings-v1.json',
})
HISTORICAL_STATUSES = {
    "capacity_census_and_guarded_legacy_attempt",
    "measured_exploratory",
    "measured_frozen_policy_audit_only",
    "measured_kernel_only",
    "measured_small_fixture",
    "proposed_unmeasured",
}
STAGE_STATUSES = {
    "W1": "fixed_work_measurement",
    "W2": "fixed_work_measurement",
    "W3": "first_query_with_capped_attempt",
    "W4": "paired_first_query",
    "W5": "convergence_diagnostic",
    "W6": "candidate_screening",
}
PUBLICATIONS = {
    "W5": ("research/README.md", "research/results/w5.json"),
    "W6": ("research/README.md", "research/results/w6.json"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def archive_manifest(root, verify_git=False):
    archive = read_json(root / ARCHIVE)
    require(archive.get("schema") == 1 and archive.get("sourceCommit") == ARCHIVE_COMMIT
            and archive.get("sourceTree") == ARCHIVE_TREE, "archive source identity mismatch")
    files = archive.get("files")
    require(isinstance(files, dict) and len(files) == 334, "archive inventory mismatch")
    retained = archive.get("retainedFixtures")
    require(isinstance(retained, dict) and set(retained) == RETAINED, "archive fixture set changed")
    for path, digest in retained.items():
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
                f"invalid retained fixture digest: {path}")
        file = root / path
        require(file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == digest,
                f"retained fixture changed: {path}")
    for path, entry in files.items():
        require(isinstance(path, str) and path.startswith(ARCHIVE_PREFIXES)
                and re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", path)
                and not any(part in {".", ".."} for part in path.split("/"))
                and path not in RETAINED, f"invalid archive path: {path}")
        require(isinstance(entry, dict) and set(entry) == {"sha256", "bytes"}
                and isinstance(entry["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
                and type(entry["bytes"]) is int and entry["bytes"] > 0,
                f"invalid archive record: {path}")
        require(not (root / path).exists(), f"archive path unexpectedly retained: {path}")
    if verify_git:
        def git(*args):
            return subprocess.check_output(["git", "-C", str(root), *args])
        require(git("rev-parse", ARCHIVE_COMMIT + "^{tree}").decode().strip() == ARCHIVE_TREE,
                "archive Git tree mismatch")
        inventory = set(git("ls-tree", "-r", "--name-only", ARCHIVE_COMMIT, "--",
                            *[p.rstrip("/") for p in ARCHIVE_PREFIXES]).decode().splitlines())
        require(inventory == set(files) | RETAINED, "historical archive coverage mismatch")
        for path, entry in files.items():
            data = git("show", f"{ARCHIVE_COMMIT}:{path}")
            require(len(data) == entry["bytes"] and hashlib.sha256(data).hexdigest() == entry["sha256"],
                    f"historical archive digest differs: {path}")
        for path, digest in retained.items():
            require(hashlib.sha256(git("show", f"{ARCHIVE_COMMIT}:{path}")).hexdigest() == digest,
                    f"historical fixture digest differs: {path}")
    return files


def check_path(value, root, suffixes, label, archived=None):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", value),
            f"{label}: expected a repository-relative POSIX file path")
    parts = value.split("/")
    require(all(part not in {".", ".."} and not part.endswith(".") for part in parts),
            f"{label}: path contains a non-canonical component: {value}")
    require(PurePosixPath(value).suffix in suffixes, f"{label}: unexpected file type: {value}")

    if archived is not None and value in archived:
        return

    path = root.joinpath(*parts)
    resolved = path.resolve()
    require(resolved.is_relative_to(root), f"{label}: path escapes the repository: {value}")
    require(resolved.relative_to(root).as_posix() == value,
            f"{label}: path does not name the file directly: {value}")
    require(path.is_file() and path.stat().st_size > 0, f"{label}: missing or empty file: {value}")
    if path.suffix == ".json":
        evidence = read_json(path)
        require(isinstance(evidence, (dict, list)) and evidence, f"{label}: empty JSON evidence: {value}")


def check_catalog(root):
    root = root.resolve()
    catalog = read_json(root / CATALOG)
    historical = archive_manifest(root)
    require(isinstance(catalog, dict), "catalog must be an object")
    require(type(catalog.get("schema")) is int and catalog["schema"] == 1, "unsupported catalog schema")
    require(catalog.get("path_base") == "repository_root", "invalid path_base")
    for key in ("source_commit", "presentation_revision"):
        require(isinstance(catalog.get(key), str) and re.fullmatch(r"[0-9a-f]{40}", catalog[key]),
                f"{key}: expected a full commit ID")

    seen_ids = set()
    stage_ids = set()
    relations = []
    for section in ("experiments", "research_stages"):
        entries = catalog.get(section)
        require(isinstance(entries, list) and entries, f"{section}: expected nonempty list")
        for entry in entries:
            require(isinstance(entry, dict), f"{section}: entry must be an object")
            experiment_id = entry.get("id")
            require(isinstance(experiment_id, str) and re.fullmatch(r"[A-Z0-9]+(?:-[A-Z0-9]+)*", experiment_id),
                    f"{section}: invalid experiment id: {experiment_id!r}")
            require(experiment_id not in seen_ids, f"duplicate id: {experiment_id}")
            seen_ids.add(experiment_id)

            status = entry.get("status")
            data = entry.get("data")
            report = entry.get("report")
            require(isinstance(status, str), f"{experiment_id}: missing status")
            require(isinstance(data, list), f"{experiment_id}: data must be a list")
            if section == "experiments":
                require(experiment_id not in STAGE_STATUSES, f"{experiment_id}: belongs in research_stages")
                require(status in HISTORICAL_STATUSES, f"{experiment_id}: unknown historical status: {status}")
            else:
                require(STAGE_STATUSES.get(experiment_id) == status,
                        f"{experiment_id}: status outside the recorded stage boundary: {status}")
                stage_ids.add(experiment_id)
                scope = entry.get("scope")
                require(isinstance(scope, str) and scope.strip(), f"{experiment_id}: missing evidence scope")
                if experiment_id in PUBLICATIONS:
                    expected_report, expected_data = PUBLICATIONS[experiment_id]
                    require(report == expected_report and data == [expected_data],
                            f"{experiment_id}: expected {expected_report} and {expected_data}")

            proposed = status == "proposed_unmeasured"
            require(bool(data) != proposed, f"{experiment_id}: data conflicts with status {status}")
            figures = entry.get("figures", [])
            require(isinstance(figures, list), f"{experiment_id}.figures: expected a list")
            referenced = [report, *data, *figures]
            referenced.extend(entry[field] for field in ("runner", "plotter") if field in entry)
            has_archive = any(name in historical for name in referenced if isinstance(name, str))
            require(entry.get("archiveCommit") == (ARCHIVE_COMMIT if has_archive else None),
                    f"{experiment_id}: archive reference must bind the pinned commit")
            archived = historical if has_archive else None
            check_path(report, root, {".md"}, f"{experiment_id}.report", archived)
            for field, suffixes in (("data", {".json", ".csv"}), ("figures", {".svg"})):
                paths = entry.get(field, [])
                require(isinstance(paths, list), f"{experiment_id}.{field}: expected a list")
                require(not proposed or not paths, f"{experiment_id}: unmeasured proposal has {field}")
                for path in paths:
                    check_path(path, root, suffixes, f"{experiment_id}.{field}", archived)
                require(len(set(paths)) == len(paths), f"{experiment_id}.{field}: duplicate path")
            for field in ("runner", "plotter"):
                if field in entry:
                    check_path(entry[field], root, {".py", ".mjs"}, f"{experiment_id}.{field}", archived)
            related = entry.get("related", [])
            require(isinstance(related, list), f"{experiment_id}.related: expected a list")
            relations.extend((experiment_id, other) for other in related)

    require(stage_ids == STAGE_STATUSES.keys(),
            "missing research stages: " + ", ".join(sorted(STAGE_STATUSES.keys() - stage_ids)))
    for experiment_id, other in relations:
        require(isinstance(other, str) and other in seen_ids and other != experiment_id,
                f"{experiment_id}.related: invalid reference: {other!r}")
    return len(seen_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-archive", action="store_true", help="verify every archived byte from the pinned Git commit")
    args = parser.parse_args()
    try:
        if args.verify_archive:
            archive_manifest(ROOT, verify_git=True)
        count = check_catalog(ROOT)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Research index check failed: {exc}", file=sys.stderr)
        return 1
    print(f"Research index OK ({count} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
