"""Regression tests for the catalog contract."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check import CATALOG, PUBLICATIONS, ROOT, check_catalog


class CatalogTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "target/R1-AUDIT"
        scratch.mkdir(parents=True, exist_ok=True)
        self.root = Path(self.enterContext(TemporaryDirectory(dir=scratch)))
        self.catalog = json.loads((ROOT / CATALOG).read_text(encoding="utf-8"))
        self.entries = self.catalog["experiments"]
        self.stages = self.catalog["research_stages"]
        for entry in self.entries + self.stages:
            paths = [entry["report"], *entry["data"], *entry.get("figures", [])]
            paths.extend(entry[key] for key in ("runner", "plotter") if key in entry)
            for name in paths:
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{"example": true}' if path.suffix == ".json" else "fixture",
                                encoding="utf-8")

    def check(self):
        (self.root / CATALOG).write_text(json.dumps(self.catalog), encoding="utf-8")
        return check_catalog(self.root)

    def test_complete_catalog(self):
        self.assertEqual(self.check(), len(self.entries) + len(self.stages))

    def test_duplicate_ids_across_sections(self):
        self.stages[0]["id"] = self.entries[0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            self.check()

    def test_bad_paths(self):
        for path in ("../elsewhere.md", "/absolute.md", "C:/absolute.md",
                     "benchmarks\\tts\\W2.md", "benchmarks/./tts/W2.md",
                     "https://example.org/W2.md", "benchmarks/tts/absent.md"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "W1.report"):
                self.stages[0]["report"] = path
                self.check()

    def test_evidence_must_be_present_and_readable(self):
        path = self.root / self.stages[0]["data"][0]
        for content in ("", "{", "{}", "null"):
            with self.subTest(content=content), self.assertRaises(ValueError):
                path.write_text(content, encoding="utf-8")
                self.check()

    def test_measured_stage_requires_data(self):
        self.stages[0]["data"] = []
        with self.assertRaisesRegex(ValueError, "data conflicts with status"):
            self.check()

    def test_proposal_with_measurement_rejected(self):
        proposal = next(entry for entry in self.entries if entry["status"] == "proposed_unmeasured")
        proposal["data"] = list(self.entries[0]["data"])
        with self.assertRaisesRegex(ValueError, "data conflicts with status"):
            self.check()

    def test_missing_stage(self):
        self.stages.pop()
        with self.assertRaisesRegex(ValueError, "missing research stages: W6"):
            self.check()

    def test_status_cannot_upgrade_a_diagnostic(self):
        self.stages[4]["status"] = "paired_first_query"
        with self.assertRaisesRegex(ValueError, "W5: status outside"):
            self.check()

    def test_publication_paths_cannot_be_swapped(self):
        self.stages[4]["data"] = list(self.stages[5]["data"])
        with self.assertRaisesRegex(ValueError, "W5: expected"):
            self.check()

    def test_missing_publications_are_rejected(self):
        for name in sorted({path for pair in PUBLICATIONS.values() for path in pair}):
            with self.subTest(path=name):
                path = self.root / name
                original = path.read_bytes()
                path.unlink()
                try:
                    with self.assertRaisesRegex(ValueError, "missing or empty file"):
                        self.check()
                finally:
                    path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
