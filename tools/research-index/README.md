# Research index validation

From the repository root, run these commands with Python 3.11 or newer.

```sh
python -B tools/research-index/check.py
python -B tools/research-index/test_check.py
```

The [catalog](../../docs/research/catalog.json) retains the schema 1
`experiments` collection. Its `source_commit` and `presentation_revision`
describe that historical collection. The additive `research_stages` collection
indexes W1–W6 by report and public evidence. The reports and evidence carry
their own run provenance and reproduction scope. Stage status distinguishes
fixed-work measurements, first-query measurements with their limits, diagnostics,
and candidate screening.

The checker verifies index structure, file references, and status boundaries. Archived entries explicitly bind `archiveCommit` to the fixed [archive inventory](../../docs/research/archive-0da8eb11.json), rather than pretending retired paths still exist on main. Use `--verify-archive` to recompute every archived blob from the original Git tree; the original retained fixtures are checked locally on every index check. See [recovery instructions](../../docs/research/archive-0da8eb11.md).
The experiment-specific checks listed in the [W1–W4 stage report](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/STAGE.md)
validate the measurements.

## Historical asset review

All benchmark scripts directly under `benchmarks/` have a tracked reference in
the R1 baseline. The references include historical command lines in both
benchmark atlases and the [CPU turn guide](../../src/cpu/TURN.md), executable
imports and probes, historical runner fields in the catalog, and the
[correctness gate](../solver-gate/README.md). Keep them with their published
records. A legacy dependency or unavailable binary limits a rerun and is part
of that record's provenance.

- **Compact menu** keeps the [pre-run plan](../../benchmarks/compact_menu/PLAN.md),
  the [findings](../../benchmarks/compact_menu/README.md), and the
  [reproduction guide](../../benchmarks/compact_menu/REPRODUCE.md). The last
  describes source pins, collection, menu cost, and independent judging.
- **Resident two** keeps the [bilingual findings](../../benchmarks/resident_two/README.en.md)
  and [replay guide](../../benchmarks/resident_two/REPRODUCE.md). Replay and
  verification depend on preserved earlier inputs and the compact-menu judge.
  Removing either project independently would break that provenance chain.
