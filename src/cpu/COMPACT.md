# Compact CPU training experiment / 内存驻留训练实验

The opt-in Windows x64 executable consumes the [capacity frame](flop_capacity_stdin.rs) using the original [street grammar](postflop_args.rs). It has no runtime dependencies on other engines. The independent worker, archive readers and installed product keep their existing behavior.

## Run from a clean solver checkout

```powershell
$env:RIVERLINE_INDEPENDENT_SOURCE_COMMIT = git rev-parse HEAD
cargo +1.85.1 test --manifest-path src/cpu/Cargo.toml --offline --locked --release --features compact-cpu
cargo +1.85.1 build --manifest-path src/cpu/Cargo.toml --offline --locked --release --features compact-cpu --bin compact-cpu
python -c "import subprocess,sys; subprocess.run(['src/cpu/target/release/compact-cpu.exe',*sys.argv[1:]],stdin=open('input.frame','rb'),check=True)" v2 16 1 0 auto iso
```

Supply a private LF-terminated ASCII input.frame. Its ten lines contain `riverline-flop-capacity/1`, three comma-separated cards, pot, effective stack, minimum bet (all in cbb), OOP and IP weighted combinations, then the three street menus. The [parser tests](flop_capacity_stdin.rs) include a public example. Preserve the exact frame and executable hashes, source commit, compiler, RUSTFLAGS and arguments with each local measurement. Native CPU builds are machine-specific.

| Argument in order | Meaning |
|---|---|
| v2 or verify-v2 | Both evaluate the average policy and two best responses after training. Verification additionally expands the physical deals in the separate FP64 evaluator. |
| 8, 16 or 32 | Scaled signed regret and unsigned average banks at 8 or 16 bits, or FP32 banks. All use FP32 arithmetic. Select 8 explicitly for capacity experiments. Small positive mass can round to zero. The engine never changes precision to fit. |
| threads | 1 through the smaller of available parallelism and 64. |
| rounds | 0 plans and checks capacity only. 1 to 1000 run the requested number of two-seat alternating updates. |
| auto or MiB | Use available memory, optionally capped by a numeric process limit of at least 256 MiB. The [Windows guard](native_memory.rs) uses a process commit ceiling. |
| iso or full | Share only verified suit permutations or enumerate physical deals. |

## Capacity admission

The v2 runner reads free physical RAM and remaining commit before parsing and again after planning. It retains the smaller budget, rounded down to 64 KiB. It reserves the greater of 768 MiB and one eighth of available RAM, and separately the greater of 1 GiB and one eighth of commit headroom. The lower of those two remaining amounts and the optional user ceiling controls admission. Below 256 MiB it fails before planning. A new run always checks again. This is a point-in-time estimate. Concurrent processes can exhaust memory after a successful check.

The first line of a completed plan reports byte counts. `free` and `commit` are the initial sample. `recheck_free` and `recheck_commit` are the second. `bound` identifies the limiting resource. `nodes` counts all physical public histories. `decisions` counts stored, non-forced decision rows across representative deals. `cells` counts their legal hand-action slots. `banks` is exactly two scalars per cell plus two FP32 scales per decision. `workspace` estimates job metadata, allocation rounding, worker stacks, scratch, board maps and action templates. `verify-v2` also budgets the expanded reference arena at 256 bytes per public node plus 192 MiB. A refusal prints `admitted=false` when the plan completes. Always require successful exit. The training timer excludes allocation and evaluation.

The public topology bound is the existing compact census ceiling of 100 million nodes. Actual admission depends on memory. The planner counts actions once per template and weights them by exact legal hand counts across the represented boards. No full river walk or training bank allocation is needed in a zero-round preflight. The [IR](../ir/mod.rs) and [menu parser](postflop_args.rs) still enforce their own structural guards. Legacy `v1` and `verify-v1` retain their 8 million public node ceiling, 16/32-bit modes and numeric 256–4096 MiB limit with the previous memory reserve policy. Workspace estimates include the current allocator allowances on both versions.

## Implementation and controls

* [Plan](compact/plan.rs) compiles the monetary IR once, skips forced choices in the banks and indexes legal hands per board. Suit swaps must preserve the flop and both original weighted ranges exactly. River swaps must also fix the turn. Each distinct betting history retains independent state.
* [Banks](compact/bank.rs) store signed regrets and unsigned average mass per live hand and action. Each decision has separate scales. Positive regret uses t^1.5 / (1 + t^1.5), negative regret uses 1/2, and past average mass uses (t / (t + 1))^3 for t completed rounds. Current averaging includes the player's own action reach. Constant hand and chance factors cancel on normalization. Quantization can affect low-mass actions.
* [Traversal](compact/walk.rs) seeds reaches before each half-pass. [Workers](compact/mod.rs) take exclusive ownership of branch/turn shards and reuse scratch buffers. A fixed reduction order removes scheduler dependence. [Terminal sweeps](compact/terminal.rs) use sorted strengths, two card exclusions and the identical-combination correction for folds.
* [Physical verification](compact/audit.rs) maps the average strategy back to the existing expanded [FP64 evaluator](frozen_flop.rs). Each EV and best response must agree within 0.005 cbb. This checks evaluation of the resulting policy, without certifying convergence. [Tests](compact/tests.rs) cover parallel reduction, blocked hands, near-equal weights, all-ins, quantization and direct enumeration of showdown pairs.

## Reference designs

[postflop-solver](https://github.com/b-inary/postflop-solver/blob/9d1509fe5077d019825f833eed04b16d342dfda1/src/solver.rs) provides a comparison for compressed tables, parallel traversal and discount schedules. Its average reset schedule differs, so report fixed-round throughput and time to a common quality threshold separately. [TexasSolver](https://github.com/bupticybee/TexasSolver/blob/00f4f16d1c11af53d3b32d04f27432616d50cdde/src/solver/PCfrSolver.cpp) uses OpenMP chance traversal. Check [raise semantics](https://github.com/bupticybee/TexasSolver/blob/00f4f16d1c11af53d3b32d04f27432616d50cdde/src/GameTree.cpp), rounding, all-in thresholds and physical combination weights before comparing runs.

The v1 and v2 commands expose aggregates only. The separate [Study candidate](STUDY.md) streams a frozen average and supports offline queries. It has no continuation checkpoint, NodeLock or installed product dispatch.
