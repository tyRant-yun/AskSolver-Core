<a name="riverline-solver"></a>

# Riverline Solver: heads-up no-limit hold’em postflop research


[Historical device-resident CUDA baseline](benchmarks/resident_two/README.en.md): a 2.35M-node, device-resident three-street HU solve at 8.775 GiB; see the measurements, precision trade-off and limits.

[W1–W4 solver research](benchmarks/tts/STAGE.md) follows fixed-work kernel experiments through the two-board first-query comparison.

**English** · [简体中文](README.zh-CN.md)

[![Design](docs/assets/nav-design.svg)](docs/README.md#engineering-sequence) [![Benchmarks](docs/assets/nav-benchmark.svg)](benchmarks/README.md) [![Reproduce](docs/assets/nav-reproduce.svg)](#reproduce)

[Design & trade-offs](docs/README.md#engineering-sequence) · [Benchmark atlas](benchmarks/README.md) · [Reproduce locally](#reproduce)

## Research problem

A postflop solver takes public cards, weighted private-hand ranges, and the permitted bet and raise sizes, then computes strategies at the resulting decision points. Wider ranges increase the state maintained per node. More bet sizes add branches that persist into later streets. A solver that performs well on a small tree may therefore fail to handle a larger one within a practical memory budget.

**Which implementation choices reduce time and memory without narrowing the ranges, simplifying the action tree, or weakening the accuracy target?** We fix the board, weights and legal actions, then measure training, verification, export and first query separately. Faster iterations, an earlier quality threshold, and an earlier usable strategy are distinct outcomes.

This is a standalone Rust research engine, not the desktop client. The CPU path includes river, turn-to-river and bounded three-street solves. Experimental CUDA runs include selected three-street trees; they are not a general production GPU solver.

## Measured results

### A wide turn: does the traversal change the cost?

The turn-to-river fixture contains 11,115 public nodes, 576 × 407 weighted physical combinations, two opening sizes and one permitted raise. After comparing update rules, we hold DCFR fixed and change only the returned value vectors: the candidate keeps the vector for the seat being updated instead of returning both. This removes work irrelevant to the current update; the evidence concerns this traversal on this fixture, not every solver tree.

![Wide-turn training time and half-NashConv; dashed line: 0.1% of root pot](benchmarks/figures/wide-turn-time-quality.svg)

The figure measures training time only. Half-NashConv measures how much the players could gain by deviating to best responses. On a separate clock, both DCFR variants reached the gate after 180 rounds and wrote byte-identical candidate files. Native process start-to-exit time went from **68.22 s to 47.38 s** (one cold observation per variant, not an estimate of typical speedup). The historical Riverline build around Postflop Solver wrote its native archive in about 6.05 s; different artifact formats preclude a product-level first-query speed ratio.

[Experiment and controls](docs/research/WIDE-TURN.md) · [Raw trace and summary](benchmarks/README.md) · [Baseline identities](benchmarks/BASELINES.md)

## Design

![From game definition and training to validation, export and the first strategy query](docs/assets/pipeline.svg)

| Stage | Engineering question |
| --- | --- |
| [1. Define the game](docs/README.md#engineering-sequence) | What must match in the ranges, blockers, action tree and payoffs? |
| [2. Verify the strategy](docs/research/ALGORITHMS.md) | What do CFR, CFR+ and DCFR change, and why compare at equal quality? |
| [3. CPU hot paths](benchmarks/ENGINEERING-LESSONS.md) | Does time go to terminal evaluation, traversal, or auditing? Which optimizations failed to generalize? |
| [4. Capacity and queries](docs/research/SRP-DEPTH-WIDTH-ACCEPTANCE.md) | What do admission, measured peak memory, completed artifacts and reopening establish? |
| [5. GPU](benchmarks/PERFORMANCE-GPU-ACCEPTANCE.md) | Can device savings offset transfers, launch and synchronization? |

## Reproduce

Check the public correctness fixtures and regenerate published tables or charts without starting a wide solve. Install Rust 1.85.1 and cache dependencies before running offline.

```sh
cargo +1.85.1 test --offline --locked
export RIVERLINE_INDEPENDENT_SOURCE_COMMIT="$(git rev-parse HEAD)"
cargo +1.85.1 test --offline --locked --manifest-path src/cpu/Cargo.toml
python -B benchmarks/verify.py
python -B benchmarks/generate_figures.py --check
python -B benchmarks/generate_audit_pairs_figure.py --check
```

On PowerShell replace the export line with `$env:RIVERLINE_INDEPENDENT_SOURCE_COMMIT = (git rev-parse HEAD)`. The [benchmark atlas](benchmarks/README.md) documents which results can be rerun, which can only be replotted, and which stopped without a result.

## Repository map

[Engineering guide and source entry points](docs/README.md) · [Experiment index and machine-readable catalog](docs/research/README.md) · [Provenance and reuse](docs/research/source-provenance.md) · [Historical solver snapshot](https://github.com/tyRant-yun/riverline-solver/tree/eb4f40fb2e6e2343ba2e4d23f3dae454961c8717)

[Range Studio](tools/range-studio/README.md) is an offline weighted-range editor with an export for the CPU river reference CLI.
