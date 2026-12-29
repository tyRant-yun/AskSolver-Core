<a name="riverline-solver"></a>

# AskSolver Core

**English** · [简体中文](README.zh-CN.md)

[Example](#one-synthetic-hand) · [Architecture](#engines-and-verification) · [Performance](#published-benchmark) · [Run](#reproduce) · [Source map](#repository-map-and-next-experiments) · [Contribute](#build-with-us)

AskSolver Core is the native research solver for [AskSolver](https://github.com/tyRant-yun/AskSolver). It solves heads-up no-limit hold’em after the flop. Give it the public cards, both players’ weighted private-card ranges, the starting pot, effective stacks and legal bet and raise sizes. It computes a strategy by hand and action, measures the gain available to a best response, and supports saving and querying policies on the paths below.

## One synthetic hand

On 2♣ 7♦ J♥ 9♠ 4♣, the pot is 2 bb and both players have 1 bb behind. The out-of-position player can hold A♣ A♦ or Q♣ Q♦ at equal weight. The in-position player holds K♣ K♦. The first player can check or bet 1 bb. A check goes to showdown. Facing the bet, the second player can fold or call. The exported strategy gives separate betting frequencies for aces and queens. [Public fixture](benchmarks/cases.json) · [Independent river check](tests/oracle/RIVER-CROSSCHECK.md)

## Engines and verification

| Path | Capabilities |
| --- | --- |
| Rust CPU | River and turn-to-river reference and training paths, bounded three-street training, and policy export for independent replay. [CPU source map](src/cpu/README.md) · [Experimental resident trainer](src/cpu/COMPACT.md) |
| Windows x64 CUDA worker | Trains a supported three-street tree on one NVIDIA GPU with resident FP32 tables. The profile has equal effective stacks, no rake or node locks, and up to four ordinary raises per street with v2 inputs (one with v1). The reader validates and queries the archive without a GPU. [CUDA guide](cuda/README.md) |
| Independent verification | The Python river oracle reconstructs the game from the CPU export. W4 replays the frozen CUDA policy on the CPU in FP64. Both compute profile values and best responses, aggregating compatible opponent hands before choosing an action. [River oracle](tests/oracle/RIVER-CROSSCHECK.md) · [W4 method](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/paper.zh-CN.md) |

AskSolver provides research executables and a worker protocol. Desktop integration and production acceptance are tracked separately. [Acceptance scope](docs/research/acceptance.md)

![Game definition, training, verification, archive and first query](docs/assets/pipeline.svg)

CFR updates counterfactual regrets and returns an averaged strategy. CFR+ clips accumulated regrets at zero. DCFR discounts past regrets and weights the average toward later rounds. The Windows worker defaults to alternating CFR+ with tiled showdown. Its optional DCFR uses quadratic averaging (γ=2). W4 compared γ=2 with cubic averaging (γ=3) using the same W2 experimental training graph. [Algorithms](docs/research/ALGORITHMS.md) · [Worker protocol](cuda/worker/PROTOCOL.md)

## Offline strategy studies

The [Study guide](study/README.md) covers per-hand locks, EV-guided shifts and fixed-reference aggregate constraints. Re-solve a bounded subtree on CPU or train a full postflop tree with the [dedicated GPU worker](cuda/worker/NODELOCK.md). [Streaming evaluation](study/STREAM.md) processes one turn card at a time and stores strategies, equity, EV and action EV in indexed blocks. The [offline viewer](tools/study/README.md) reads legacy files with the standard library. [Study S3](study/S3.md) adds whole-study limits and on-demand CPU river replay for both engines. See the [storage measurements](study/S3-RESULTS.md).

[Flop study benchmark](benchmarks/flop_save/README.md) compares solve time, save time, first query, memory, I/O and accuracy for AskSolver CPU and GPU, postflop-solver and TexasSolver. The TexasSolver run exports the flop only.

## Published benchmark

W4 measured elapsed time through a verified first root query on an RTX 4070 SUPER. Each flop used 671 × 451 synthetic combinations, a 20 bb pot, 90 bb effective stacks and 1,150,908 public nodes. Each setting ran twice per flop in ABBA order. The same-tree target was half NashConv ≤ 0.1% of the root pot, confirmed by independent CPU FP64 replay before querying a reopened archive. Half NashConv is the mean of the two best-response gains.

| Flop | γ=2 mean (s) | γ=3 mean (s) | Reduction | γ=3 rounds |
| --- | ---: | ---: | ---: | ---: |
| Q♠ 9♠ 4♥ | 121.36 | 106.09 | 12.58% | 464 |
| 8♥ 7♦ 2♣ | 75.74 | 66.39 | 12.35% | 256 |

![W4 paired elapsed time through a verified first query](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/results/elapsed.svg)

Only 8♥ 7♦ 2♣ met 90 seconds. Both flops missed 30 seconds. Peak local GPU process memory was about 4,369 MiB. The reach propagation candidate passed bitwise comparisons, and the timing batch was disturbed by external load, leaving its speed effect unresolved. W3’s deep run capped at 768 rounds with 0.039178% against a 0.03% target. W4 measures two development flops on one GPU. Public synthetic inputs and sanitized measurements support offline checks and a fresh hardware run. Historical private ranges and raw archives stay local. [W4 evidence and rerun](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/README.md) · [Benchmark atlas](benchmarks/README.md)

### From timing to strategy

[W5 and W6](research/README.md) traced a reversal on Q♠ 9♠ 4♥. The quality gap began to grow at round 203 under both averaging rules. After a big-blind check, the small blind's current frequency of betting 75% pot rose from 0.61% at round 201 to 14.43% at round 204. At that point the average policy bet just 0.52%. Testing causality requires replacing the branch and recalculating best responses.

Dynamic averaging reached the target 16 rounds earlier on this flop and took the same number of rounds on the other. Each setting ran once. Two-round graph replay reduced CUDA submissions without a consistent speedup. Both remain experimental.

The [ART8 external benchmark](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/README.md) measures time to reach a quality target on eight raked games, including capacity failures. Its isolated CUDA variants share the public worker's training loop. W4 remains the end-to-end query benchmark.

[P1 · Two flop bet sizes](docs/research/p1-flop-pricing.md) compares fixed, preplanned and feedback-driven pairs after the big blind checks. It uses wide physical HU ranges, fresh three-street training and a common best-response evaluation on a development and a held-out board. The measured inputs are private. The decision trail and residency samples can be checked offline.

## Reproduce

Run from the repository root. The CPU example requires Rust 1.85.1 and Python 3.11+. Commands use PowerShell.

### CPU river export and replay

Build the river exporter and let the oracle run it on the half-pot and asymmetric fixtures. It checks 32 and 332 fields respectively, including EV, best response and reach. On non-Windows systems, omit the `.exe` suffix.

```powershell
cargo +1.85.1 build --offline --locked --release --manifest-path src/cpu/Cargo.toml --target-dir target/quickstart/cpu --bin river-export
python -B tests/oracle/compare_rust.py target/quickstart/cpu/release/river-export.exe
```

### Windows CUDA solve and query

Use Windows x64, Python 3.11+, a C++20 UCRT64 `g++`, and an NVIDIA driver with CUDA and NVML. The public fixture has two OOP and three IP combos and expands physical turn and river cards. `plan` runs without CUDA. Two training rounds exercise the archive and first query, with quality reported as unverified. The query runs on the CPU and checks the manifest digest from the solve receipt.

```powershell
python -B cuda/worker/worker.py plan cuda/worker/small.json
python -B cuda/worker/build.py
$archive = "target/resident/small-$([guid]::NewGuid().ToString('N')).rlp"
$receipt = python -B cuda/worker/worker.py solve cuda/worker/small.json $archive --rounds 2 | ConvertFrom-Json
if (-not $receipt.ok) { throw ($receipt | ConvertTo-Json -Compress) }
python -B cuda/worker/worker.py query $archive '[]' --manifest $receipt.manifestSha256
```

### Offline evidence checks

Python’s standard library suffices for current oracle and evidence checks. The retired W4 runners can be recovered from the [fixed historical source](docs/research/archive-0da8eb11.md); the archive check authenticates all retired source bytes.

```powershell
python -B benchmarks/verify.py
python -B tools/research-index/check.py --verify-archive
python -B research/verify.py
```

## Repository map and next experiments

| Find | Entry point |
| --- | --- |
| Game rules, units and source layout | [Engineering guide](docs/README.md) · [IR protocol](docs/research/ir-protocol.md) |
| Public records, controls and historical results | [Experiment index](docs/research/README.md) · [Machine-readable catalog](docs/research/catalog.json) |
| Ranges and tests | [Offline range editor](tools/range-studio/README.md) · [River oracle](tests/oracle/RIVER-CROSSCHECK.md) · [Trusted gate](tools/solver-gate/README.md) |
| Launch and execution | [Settings](configs/tts-v1.json) · [Shared runner](benchmarks/framework/tts_run.py) · [Training](cuda/worker/training.py) · [Archive queries](cuda/worker/reader.py) |
| Current research target | Target a verified first query within 30 seconds at 0.1% on the same tree. Test the branch, separate audit and storage costs, then validate on held-out boards. The longer-term goal is an interactive poker research platform. |
| Reuse and contribution | [Source provenance](docs/research/source-provenance.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) |

## Build with us

We welcome developers, researchers and independent reviewers, including contributions that do not require a solver build. AskSolver Core is the place to explore CPU/GPU performance, larger trees, numerical precision and storage, policy recovery, adaptive bet sizing and solver algorithms (including warm starts). These are open research directions, not a statement that each is implemented.

- Explore the [shared development directions](https://github.com/tyRant-yun/AskSolver/blob/main/ROADMAP.md) and discuss ideas or experiments in [AskSolver Discussions](https://github.com/tyRant-yun/AskSolver/discussions).
- Report a reproducible Core issue in [Core Issues](https://github.com/tyRant-yun/AskSolver-Core/issues). Independent replication, negative findings, documentation fixes and small pull requests are all welcome.
- Start with our [contribution guide](CONTRIBUTING.md) for the appropriate local entry point, validation and evidence requirements.

## License

First-party software and engineering documentation are licensed under [AGPL-3.0-or-later](LICENSE). See the [licensing scope](LICENSE-SCOPE.md) for external dependencies, research data and CUDA driver/toolchain boundaries.
