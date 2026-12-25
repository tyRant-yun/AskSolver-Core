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

The first line of a completed plan reports byte counts. `free` and `commit` are the initial sample. `recheck_free` and `recheck_commit` are the second. `bound` identifies the limiting resource. `nodes` counts all physical public histories. `decisions` counts stored, non-forced decision rows across representative deals. `cells` counts their legal hand-action slots. `banks` is exactly two scalars per cell plus two FP32 scales per decision. `workspace` estimates job metadata, allocation rounding, worker stacks, scratch, board maps and action templates. `verify-v2` also budgets the expanded reference arena at 256 bytes per public node plus 192 MiB. A refusal prints `admitted=false` when the plan completes. Always require successful exit. The training timer excludes allocation and the final audit outside the loop; in Study mode it includes any in-loop quality checks.

The public topology bound is the existing compact census ceiling of 100 million nodes. Actual admission depends on memory. The planner counts actions once per template and weights them by exact legal hand counts across the represented boards. No full river walk or training bank allocation is needed in a zero-round preflight. The [IR](../ir/mod.rs) and [menu parser](postflop_args.rs) still enforce their own structural guards. Legacy `v1` and `verify-v1` retain their 8 million public node ceiling, 16/32-bit modes and numeric 256–4096 MiB limit with the previous memory reserve policy. Workspace estimates include the current allocator allowances on both versions.

## Implementation and controls

* [Plan](compact/plan.rs) compiles the monetary IR once, skips forced choices in the banks and indexes legal hands per board. Suit swaps must preserve the flop and both original weighted ranges exactly. River swaps must also fix the turn. Each distinct betting history retains independent state.
* [Banks](compact/bank.rs) store signed regrets and unsigned average mass per live hand and action. Each decision has separate scales. Positive regret uses t^1.5 / (1 + t^1.5), negative regret uses 1/2, and past average mass uses (t / (t + 1))^3 for t completed rounds. Current averaging includes the player's own action reach. Constant hand and chance factors cancel on normalization. Quantization can affect low-mass actions.
* [Three-action opponent-reach fusion](../../benchmarks/compact_policy_fusion/README.md) removes a second output-row pass without changing the floating-point formula. Its isolated timing ratios are not full-solver claims.
* [Traversal](compact/walk.rs) seeds reaches before each half-pass. [Workers](compact/mod.rs) take exclusive ownership of branch/turn shards and reuse scratch buffers. A fixed reduction order removes scheduler dependence. [Terminal sweeps](compact/terminal.rs) use sorted strengths, two card exclusions and the identical-combination correction for folds.
* [Physical verification](compact/audit.rs) maps the average strategy back to the existing expanded [FP64 evaluator](frozen_flop.rs). Each EV and best response must agree within 0.005 cbb. This checks evaluation of the resulting policy, without certifying convergence. [Tests](compact/tests.rs) cover parallel reduction, blocked hands, near-equal weights, all-ins, quantization and direct enumeration of showdown pairs.

## Quality cadence (bounded native experiment)

The existing Study CLI with target zero runs its requested updates (or stops
at a soft time budget) without periodic EV/BR passes. It **still** evaluates
the exact final state once. With a positive target the unextended CLI checks
at the same interval and final round as before. Neither storage precision nor
the game tree changes. The optional versioned native research profile is:

```text
compact-cpu --describe-cadence
compact-cpu study-v2 16 1 30 256 full 0 0.01 10 0 adaptive-v1 50
```

Append only to the `study-v2` or explicit packed-transport
`study-packed-v1` syntax. In this example the target is 0.01 cbb,
nominal check interval 10 and maximum check gap 50 rounds. The frame
arrives on stdin and outputs go to a fresh directory. The profile requires
a positive finite target and `interval <= maxGap <= 1000`. Unextended
callers keep the existing cadence. The sealed Python research adapter
accepts explicit `--quality-cadence adaptive-v1 --quality-max-gap 50`,
independently of `--native-export`; it validates the actual check trace
and binds it to the result provenance. The desktop default does not
request either. See [combined transport and cadence](../../study/CPU-CANONICAL-FREEZE.md).

* Check after the first completed round and at the iteration cap. Reuse
  the last actual EV/BR only if it corresponds to the final policy round.
* At a measured error of at most twice the target, check every round.
  Up to four times the target, or after an observed increase or more than
  two-fold decrease, tighten to at most three rounds (never greater than
  the nominal interval). Otherwise use the nominal interval.
* A declining second or later sample at least ten times the target with
  observed check cost at least half the mean step-only cost permits spacing
  out to the declared max gap. The final round clamps every scheduled gap.
* Before another round is likely to exhaust a positive wall budget, perform
  an exact check at the current finished round. The estimate uses measured
  step mean and last check cost; it is not a hard deadline or an interrupt.
  If time runs out earlier, the final state is still evaluated.
* The reported target is tested only against an evaluated average policy.
  DCFR quality is not monotonic. Intermediate crossings of a threshold
  between checks can be missed, even with the existing periodic checks.
  This experimental schedule does not claim first-crossing equivalence.
  Select interval=1 without the profile when every completed-round crossing
  must be detected. If time exhausts between scheduled checks, `stop=time`
  and the final evaluated `target_met` are distinct.

Native logs include every in-loop `checked` round, measured `check_s`,
`check_trigger` and announced `next_check` round. Final summary gives
`quality_profile`, `quality_interval`, `quality_max_gap` (0 means no target),
`quality_target_cbb`, `quality_time_ms`, total `quality_checks`,
`final_checked_round`, `final_quality_reused`, `final_quality_s` and
training-only `step_s`. `checks_s` remains in-loop-only; `train_s` includes
it. `audit_s` includes the final pass if not reused, and
`replay_and_final_s` also includes optional physical verification. A failed
numerical check is never a completed solve. Do not double-count timings.
Schedule is traceable but time-dependent. Preserve raw logs, exact input,
native binary/source pins and the frozen policy digest in research receipts.

Focused tests (only a tiny river, no archive generation):

```powershell
cargo test --manifest-path src/cpu/Cargo.toml --offline --locked --features compact-cpu --bin compact-cpu quality_cadence
$env:COMPACT_STUDY_EXE = (Resolve-Path src/cpu/target/release/compact-cpu.exe).Path
python -B -m unittest study.test_native_cadence -v
```

The witness compares the exact policy SHA and final EV/BR across identical
fixed iteration counts, no-target, each-round checks, and adaptive checks.
It also verifies actual first-round target stop and fail-closed arguments.
Pure schedule tests cover max-gap, near-threshold, worsening, sudden
improvement, cheap checks, budget and final boundaries. Tiny-run times are
not throughput claims for a wide range.

## Read-only flop capacity audit

For a known exact flop input, the research audit can compare Packed8,
Packed16 and FP32 using the **same** zero-round native plan and resource
sample. It never invokes the trainer; plan construction itself still uses
memory and computes canonical showdown rank indexes. Run only when resources
are available. The script requires a pinned worker, bounded timeout and a
real disk volume sampled read-only. It calls native v2 (not study-v2) with
rounds=0 in a disposable directory, verifies the directory stayed empty and
rejects a missing/malformed census. No policy, topology, archive, training
banks, query, EV, evaluator library or product requests are generated.

Use the current LF-terminated private product frame (or native capacity
frame); do not publish it or reconstruct omitted values as if identical.
This command preserves bytes on Windows without a line-oriented shell pipe:

```powershell
$env:COMPACT_STUDY_EXE = (Resolve-Path src/cpu/target/release/compact-cpu.exe).Path
$env:COMPACT_EXE_SHA = (Get-FileHash $env:COMPACT_STUDY_EXE).Hash
python -B -c "import subprocess,os,sys; subprocess.run([sys.executable,'-B','-m','study.cpu_capacity_probe','--worker',os.environ['COMPACT_STUDY_EXE'],'--worker-sha256',os.environ['COMPACT_EXE_SHA'],'--threads','1','--output-volume','.'],input=open('input.frame','rb').read(),check=True)"
python -B -m unittest study.test_cpu_capacity_probe -v
```

The identity includes both input-frame and normalized native-frame hashes,
source and executable pins. The independent Python geometry and weighted
suit permutation census must match native nodes, row widths, canonical
decisions/cells, physical nonforced cells, and representative counts. The
rank-entry/parent/alias fields are payload byte counts, not allocator/RSS
measurements, and are included within the conservative native workspace
allowance. Logical physical FP32 policy bytes count forced rows and expanded
aliases regardless of precision; they must not be substituted for native
canonical banks. Legacy physical FP32 and opt-in packed physical freeze receive
separate per-mode spool/temporary/peak quotes, with packed descriptor and
decode space included. The packed transport from 8/16/32-bit banks changes no
training resident byte count. All three precisions use the same snapshot
budget; phase estimates reuse the existing Study capacity model (including
save/reopen and the optional legacy full physical audit). They are planning estimates,
not successful solve or save benchmarks. The script does not check the
library's aggregate quota or hold a future reservation. Recheck on real
admission. Optional expected public-node and frozen-byte values are explicit
comparisons, not proof of input identity; a match cannot recover missing
range weights or the exact action history. A complete but refused native
capacity report is accepted as evidence of refusal, never as successful
admission.

## CPU end-to-end performance experiment contract

Use immutable matched input frames and compiler/worker identity, including
physical combo count and mass per seat, full public histograms by street and
actor, decision fanout/action histogram, physical versus representative
chance counts, legal action-hand cells, forced vs stored slots, bytes per
bank/scale row, workspace and export cells. The public node count alone
does not predict work. Fix the game specification, suit eligibility, action
rounding, precision, average update and RAM ceiling. Measure fixed rounds
at equal state (digest/EV/BR), and time to a common **evaluated** quality as
two separate experiments. An unmet, canceled or refused case is not a win.

| Phase | Required observation |
| --- | --- |
| Launch, parse, IR, plan | Separate boundaries and cumulative timestamps; exact RAM and commit samples before/after plan; resident/replay/workspace bytes, allocation ceiling and decision/deal counters. |
| Allocation and training | Peak and sampled resident working set, private committed bytes, process/job memory cap, host commit and free RAM; hard faults/page-ins; requested and actual active threads and CPU placement; CPU-time/wall, per-round wall and completed rounds. Distinguish process-tree peak from sums of unrelated phase peaks. |
| Quality | Per-round decision to check, measured wall cost, checked quality, initial/final and reuse flags, stop cause. Subtract in-loop checks from train wall; also report final EV/BR and audit cost. Never count an estimated threshold crossing. |
| Freeze, export and write | Boundary timings, bytes read/written, per-bank and total throughput, compression, encoder worker count, timing of blocked queue, queue high-water bytes and reader/writer overlap; outputs carry exact source hash. |
| Validation, reopen and first query | Independent audit separately from integrity/structural checks; record cache condition, source/archive digest, verified bytes, exact query, time and result. |
| System contention and interpretation | Capture per-process CPU, per-logical-core utilization and CPU frequency; use hardware memory read/write counters for actual bandwidth if available (not disk throughput or theoretical memory-channel capacity). Record SSD bytes/queue and concurrent tasks, reserve limits, thermal/power conditions. Unsupported counters are unknown, not zero. |

Run serial controlled repeats; report median and range, and declare whether
cold and warm. First measure narrow or medium known fixtures and thread trials
(for example 8/16/20/28 where available); only scale once admission and other
jobs allow. For timing comparisons use one separately pinned baseline and
one candidate: same rounds for kernel optimization, same actual quality for
time-to-target. Instrument bank policy/update, terminal sweeps, shard wait
time and scratch reuse selectively; avoid unconditional hot-loop sampling.
A thread count setting is not evidence of core occupancy. Exact finalized
policy and independent readback are separate from solver convergence. For
resource-budget changes test both admission and peak measured headroom on
matched runs; no silent spill or reduced tree is a successful optimization.

## Reference designs

[postflop-solver](https://github.com/b-inary/postflop-solver/blob/9d1509fe5077d019825f833eed04b16d342dfda1/src/solver.rs) provides a comparison for compressed tables, parallel traversal and discount schedules. Its average reset schedule differs, so report fixed-round throughput and time to a common quality threshold separately. [TexasSolver](https://github.com/bupticybee/TexasSolver/blob/00f4f16d1c11af53d3b32d04f27432616d50cdde/src/solver/PCfrSolver.cpp) uses OpenMP chance traversal. Check [raise semantics](https://github.com/bupticybee/TexasSolver/blob/00f4f16d1c11af53d3b32d04f27432616d50cdde/src/GameTree.cpp), rounding, all-in thresholds and physical combination weights before comparing runs.

The v1 and v2 commands expose aggregates only. The separate [Study candidate](STUDY.md) streams a frozen average and supports offline queries. It has no continuation checkpoint, NodeLock or installed product dispatch.
