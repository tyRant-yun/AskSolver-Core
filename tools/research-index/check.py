"""Validate the published experiment catalog using only the standard library."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import sys


ROOT = Path(__file__).resolve().parents[2]
CATALOG = Path("docs/research/catalog.json")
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


def check_path(value, root, suffixes, label):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", value),
            f"{label}: expected a repository-relative POSIX file path")
    parts = value.split("/")
    require(all(part not in {".", ".."} and not part.endswith(".") for part in parts),
            f"{label}: path contains a non-canonical component: {value}")
    require(PurePosixPath(value).suffix in suffixes, f"{label}: unexpected file type: {value}")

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
            check_path(report, root, {".md"}, f"{experiment_id}.report")
            for field, suffixes in (("data", {".json", ".csv"}), ("figures", {".svg"})):
                paths = entry.get(field, [])
                require(isinstance(paths, list), f"{experiment_id}.{field}: expected a list")
                require(not proposed or not paths, f"{experiment_id}: unmeasured proposal has {field}")
                for path in paths:
                    check_path(path, root, suffixes, f"{experiment_id}.{field}")
                require(len(set(paths)) == len(paths), f"{experiment_id}.{field}: duplicate path")
            for field in ("runner", "plotter"):
                if field in entry:
                    check_path(entry[field], root, {".py", ".mjs"}, f"{experiment_id}.{field}")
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
    parser.parse_args()
    try:
        count = check_catalog(ROOT)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Research index check failed: {exc}", file=sys.stderr)
        return 1
    print(f"Research index OK ({count} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
