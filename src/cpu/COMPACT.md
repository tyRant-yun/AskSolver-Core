# Compact CPU training experiment / 内存驻留训练实验

The opt-in Windows x64 executable consumes the [capacity frame](flop_capacity_stdin.rs) using the original [street grammar](postflop_args.rs). It has no runtime dependencies on other engines. The independent worker, archive readers and installed product keep their existing behavior.

## Run from a clean solver checkout

```powershell
$env:RIVERLINE_INDEPENDENT_SOURCE_COMMIT = git rev-parse HEAD
cargo +1.85.1 test --manifest-path src/cpu/Cargo.toml --offline --locked --release --features compact-cpu
cargo +1.85.1 build --manifest-path src/cpu/Cargo.toml --offline --locked --release --features compact-cpu --bin compact-cpu
python -c "import subprocess,sys; subprocess.run(['src/cpu/target/release/compact-cpu.exe',*sys.argv[1:]],stdin=open('input.frame','rb'),check=True)" v1 16 1 0 1024 iso
```

Supply a private LF-terminated ASCII input.frame. Its ten lines contain `riverline-flop-capacity/1`, three comma-separated cards, pot, effective stack, minimum bet (all in cbb), OOP and IP weighted combinations, then the three street menus. The [parser tests](flop_capacity_stdin.rs) include a public example. Preserve the exact frame and executable hashes, source commit, compiler, RUSTFLAGS and arguments with each local measurement. Native CPU builds are machine-specific.

| Argument in order | Meaning |
|---|---|
| v1 or verify-v1 | Both evaluate the average policy and two best responses after training. Verification additionally expands the physical deals in the separate FP64 evaluator. |
| 16 or 32 | Two scaled 16-bit banks or two FP32 banks. Both use FP32 for training arithmetic. |
| threads | 1 through the smaller of available parallelism and 64. |
| rounds | 0 plans and checks capacity only. 1 to 1000 run the requested number of two-seat alternating updates. |
| MiB | 256 to 4096. The [Windows guard](native_memory.rs) lowers this ceiling to preserve the larger of 512 MiB and 25% of the smaller of free RAM and available commit. |
| iso or full | Share only verified suit permutations or enumerate physical deals. |

Require a successful exit. The first line reports the plan even on a subsequent memory refusal. The public node ceiling is 8 million. The resident plan counts action cells and scales, then adds estimated map, scratch and stack costs. Verification adds an allowance for the expanded arena. The OS enforces a hard process commit limit. This estimate cannot guarantee allocation under unrelated concurrent memory pressure. Training time excludes preparation, audit and any downstream queries. Compare process peak working set and peak commit separately, with verification disabled for timing runs.

## Implementation and controls

* [Plan](compact/plan.rs) compiles the monetary IR once, skips forced choices in the banks and indexes legal hands per board. Suit swaps must preserve the flop and both original weighted ranges exactly. River swaps must also fix the turn. Each distinct betting history retains independent state.
* [Banks](compact/bank.rs) store signed regrets and unsigned average mass per live hand and action. Each decision has separate scales. Positive regret uses t^1.5 / (1 + t^1.5), negative regret uses 1/2, and past average mass uses (t / (t + 1))^3 for t completed rounds. Current averaging includes the player's own action reach. Constant hand and chance factors cancel on normalization. Quantization can affect low-mass actions.
* [Traversal](compact/walk.rs) seeds reaches before each half-pass. [Workers](compact/mod.rs) take exclusive ownership of branch/turn shards and reuse scratch buffers. A fixed reduction order removes scheduler dependence. [Terminal sweeps](compact/terminal.rs) use sorted strengths, two card exclusions and the identical-combination correction for folds.
* [Physical verification](compact/audit.rs) maps the average strategy back to the existing expanded [FP64 evaluator](frozen_flop.rs). Each EV and best response must agree within 0.005 cbb. This checks evaluation of the resulting policy, without certifying convergence. [Tests](compact/tests.rs) cover parallel reduction, blocked hands, near-equal weights, all-ins, quantization and direct enumeration of showdown pairs.

## Reference designs

[postflop-solver](https://github.com/b-inary/postflop-solver/blob/9d1509fe5077d019825f833eed04b16d342dfda1/src/solver.rs) provides a comparison for compressed tables, parallel traversal and discount schedules. Its average reset schedule differs, so report fixed-round throughput and time to a common quality threshold separately. [TexasSolver](https://github.com/bupticybee/TexasSolver/blob/00f4f16d1c11af53d3b32d04f27432616d50cdde/src/solver/PCfrSolver.cpp) uses OpenMP chance traversal. Check [raise semantics](https://github.com/bupticybee/TexasSolver/blob/00f4f16d1c11af53d3b32d04f27432616d50cdde/src/GameTree.cpp), rounding, all-in thresholds and physical combination weights before comparing runs.

The experiment exposes aggregate values only. It has no saved policy, checkpoint, cancellation protocol, per-hand query service or product dispatch. Shipping requires separate validation of those paths.
