# Riverline Solver benchmarks

[W1–W4 research](tts/STAGE.md) · [W3 quality checkpoints](tts/README.md) · [W4 paired first-query results](tts/w4/README.md)


[Resident two-size three-street baseline](resident_two/README.en.md) · [Earlier GPU expansion stage](GPU-EXPANSION-STAGE-20261213.md)

**English** · [简体中文](README.zh-CN.md) · [Project home](../README.md) · [Baseline identities](BASELINES.md)

[Wide three-street CUDA research](GPU-WIDE-THREE-STREET-20261212.md): layout, terminal kernels, matched capacity and convergence, plus limits.

[Action-tree capacity correction and output ledger](GPU-CAPACITY-LEDGER-20261212.md): corrected OOP menus, low-SPR jam, observed vs estimated memory and saved-result costs.


## Research question

On the **same postflop game at the same verified quality**, can the independent solver return a queryable strategy sooner or use less memory? The workload is no-limit hold’em postflop with two players still eligible to win the pot. Iteration throughput misses convergence; a finish timestamp misses persistence and querying; pruning a tree changes the game being compared.

**Current evidence:** Some traversal and audit changes reduce local work, and a tiny river pilot shows a latency improvement under one target. The results do not establish a wide-tree advantage over the reference or end-to-end GPU superiority.

## Background and method

The **Postflop Solver reference** is Riverline's archived CPU build around upstream `b-inary/postflop-solver@9d1509f`, not the stock upstream binary. Independent CPU, historical CUDA, and current independent CUDA experiments also have separate provenance. Do not combine their speed ratios.

Match the public cards, weighted physical combos, pot, effective stack, legal bet and raise menus, rounding, and chance rules. The quality measure is **half-NashConv**: half the sum of both players' gains from best responding to the other player's frozen policy. One cbb is 0.01 bb; 0.1% of a 20 bb pot is 2 cbb. At matched quality, report training, save, reopen and first usable query separately. Record timeouts and refusals as outcomes, not as missing points to interpolate.

[Comparison protocol](HEAD-TO-HEAD.md) · [Benchmark method](PROTOCOL.md) · [Research index](../docs/research/README.md)

<a id="four-charts-to-start-with"></a>

## Five engineering questions

<a id="srp"></a><a id="1-game-parity-and-structural-capacity"></a>

### 1. Tree scope before solving

A wider range and a richer action menu multiply the number of decisions. Before comparing engines, ask whether the requested game can even fit.

**Method.** Hold the 730 × 1,004 combo ranges fixed. Compare a three-street single-raised pot with two sizes and up to one raise per street against a smaller tree in which BB must check first but may still raise.

![Public nodes and live action cells for full and first-check trees](figures/srp-capacity.svg)

**Result and limit.** Public nodes fell from 4.93M to 0.86M; the chart also counts live action cells on a separate scale. The full tree failed the 2/3 GiB preflight. The smaller tree was admitted under the reference's 3 GiB compressed limit but timed out and wrote no archive. This trades away actions; it is not a speedup on the same game.

[Raw data](results/srp-capacity-summary.json) · [Harness](hu_srp_acceptance.mjs) · [Supporting evidence](../docs/research/SRP-DEPTH-WIDTH-ACCEPTANCE.md)

<a id="quality"></a><a id="2-correctness-and-time-to-target-quality"></a>

### 2. Time to target on a wide turn

More iterations per second are useful only if the strategy reaches the required quality. A faster traversal and a better update rule answer different questions.

**Method.** The 576 × 407 request is shared across independent runs. Plot observed checkpoints: training seconds on X, half-NashConv as a share of the starting pot on a log Y-axis; the target is 0.1%.

![Training seconds versus pot-normalized half-NashConv; horizontal target at 0.1%](figures/wide-turn-time-quality.svg)

**Result and limit.** CFR+ missed the target in this run; both experimental DCFR routes reached it at 180 rounds with identical TSV bytes. The native process took 68.22 s versus 47.38 s in one cold observation per route. The reference wrote a different native artifact in about 6.05 s. Neither number is time to first usable query.

[Raw data](results/wide-turn-training.csv) · [Harness](hu_wide_turn_trial.mjs) · [Supporting evidence](results/wide-turn-summary.json)

<a id="audit"></a><a id="3-cpu-hot-paths-fixed-policy-audits-and-rejected-optimizations"></a>

### 3. Can exact CPU audits do less work?

An audit recomputes a frozen profile and both best responses. If exact passes are redundant, removing the repeated work should change time but not values.

**Method.** Use the same frozen 352 × 416 synthetic wide-turn policy. M14 replaces terminal buckets with exact rank sweeps; M15 shares traversal for the two best responses, keeping profile EV separate. Six timing pairs per change use its own baseline.

![Six paired audit measurements per change relative to its baseline](figures/wide-turn-audit-pairs.svg)

**Result and limit.** Median audit time fell 48.4% and 34.0%, respectively; EV and both responses matched bit for bit. Do not add the percentages or apply them to training or end-to-end time. Scratch reuse and one candidate layout did not consistently help.

[Raw data](results/wide-turn-audit-pairs.csv) · [Figure generator](generate_audit_pairs_figure.py) · [Supporting evidence](ENGINEERING-LESSONS.md)

<a id="query"></a><a id="4-memory-storage-and-first-query"></a>

### 4. When can a saved solve be queried?

The front end cannot use a policy merely because the solver finished writing it. On tiny trees, launch and reopen costs may decide the user-visible result.

**Method.** Run seven fresh-process pairs per target (0.5 and 0.2 cbb) on the same six-node river. Report solve-to-artifact separately from time to usable root; the separate offline audit has its own column.

![Paired medians for save completion and first usable root at two targets](figures/matched-river-pilot-20261211.svg)

**Result and limit.** At 0.5 cbb the independent path saved later but could be queried earlier; that ordering does not generalize to 0.2 cbb. The experiment measures short-path latency, with ordinary OS file caching, not wide-tree throughput.

[Raw data](results/matched-river-pilot-20261211.csv) · [Harness](matched_river_pilot.py) · [Supporting evidence](HEAD-TO-HEAD.md)

<a id="gpu"></a><a id="5-gpu-evidence"></a>

### 5. GPU batching before a GPU solve

A single terminal calculation may not offer enough parallel work to justify a device launch. Batching can help without saying anything about convergence or transfers.

**Method.** On an RTX 4060 Laptop GPU, keep the same river ranks, blockers and eight reach rows resident. For each seat compare eight launches with a single batch; report seven observations per mode after setup.

![Median device time for eight launches versus one batch, by seat](figures/hu-3bet-cuda-terminal-batch-20261211.svg)

**Result and limit.** Median device span fell from 0.246 to 0.031 ms for seat 0 and 0.365 to 0.049 ms for seat 1. Batch and serial CUDA output bytes matched. The controlled reaches are not a trained policy; initialization, transfers, training and save/reopen are outside that measurement.

[Raw data](results/hu-3bet-cuda-terminal-batch-20261211.json) · [Harness](hu_3bet_cuda_terminal_batch.py) · [Supporting evidence](PERFORMANCE-GPU-ACCEPTANCE.md)

## All measurements, figures and raw data

The five figures above are the entry points. Expand the remaining figures for the controls, measurements and zero-result cases.

<details>
<summary>Reference flop convergence</summary>

![Reference flop convergence](figures/legacy-flop-convergence.svg)

Does the reference's quality improve with more rounds? Read half-NashConv on the log axis; these are reference checkpoints, not the independent engine. [Raw data](results/legacy-flop-convergence.csv).

</details>

<details>
<summary>Reference flop update timing</summary>

![Reference flop update timing](figures/legacy-flop-update-times.svg)

Is cumulative time driven by each update or the occasional audit? Inspect `update_ms` separately; this plot excludes audit time. [Raw data](results/legacy-flop-update-times.csv).

</details>

<details>
<summary>Six-node update-rule ablation</summary>

![Six-node update-rule ablation](figures/matched-river-ablation-20261211.svg)

Can scheduling account for the difference? Separate simultaneous versus alternating updates, then treat CFR+ clipping and averaging as a joint change. The rounds axis is logarithmic; do not rank wide-tree methods from it. [Raw data](results/matched-river-ablation-20261211.csv).

</details>

<details>
<summary>Wide-turn quality by round</summary>

![Wide-turn quality by round](figures/wide-turn-convergence.svg)

What does the update rule achieve at equal iteration counts? Read the observed checkpoints; the time-to-quality plot answers a different question. [Raw data](results/wide-turn-training.csv).

</details>

<details>
<summary>Active-seat traversal ablation</summary>

![Active-seat traversal ablation](figures/wide-turn-focus.svg)

Can we remove inactive-seat work without changing the resulting DCFR policy? Read timing alongside identical snapshot hashes; one observation per route is not a stable deployment ratio. [Raw data](results/wide-turn-summary.json).

</details>

<details>
<summary>Wide-turn artifact size</summary>

![Wide-turn artifact size](figures/wide-turn-artifact.svg)

Does a faster traversal also reduce output bytes? Identical DCFR TSVs have the same size. CFR+ produced no artifact; missing does not mean zero bytes for a successful solve. [Raw data](results/wide-turn-summary.json).

</details>

<details>
<summary>Six-node solve-process memory</summary>

![Six-node solve-process memory](figures/matched-river-memory-20261211.svg)

Does a lower memory request translate to lower observed use? Seven samples at 0.2 cbb record peak working set and commit charge separately, excluding host and query processes. [Raw data](results/matched-river-memory-20261211.json).

</details>

<details>
<summary>Historical product persistence</summary>

![Historical product persistence](figures/legacy-product-paired.svg)

Do in-memory results survive the save/read boundary? Both paths are historical Riverline wrappers. Keep failed saves visible; there is no first-query time for a missing result. [Raw data](results/legacy-product-paired.jsonl).

</details>

<details>
<summary>Restricted historical CUDA rule ablation</summary>

![Restricted historical CUDA rule ablation](figures/restricted-cuda-ablation.svg)

In the older restricted river/turn profiles, is the wall-time difference explained by rounds, update cost or transfer? The raw rows report each; these are not modern independent CUDA or unrestricted three-street solves. [Raw data](results/restricted-cuda-ablation.csv).

</details>

## Map from research questions to harnesses

From the repository root run `python -B benchmarks/verify.py` for the exact fixture checks. They use the Python standard library and test correctness, not performance. See the [fixture manifest](cases.json), [independent oracles](../tests/oracle/) and [reproduction limits](PROTOCOL.md).

| Follow-up question | Entry point |
|---|---|
| Does the game match exact reach, blocker and raise semantics? | [Independent river harness](new_river_pilot.py) · [reference harness](legacy_river_pilot.py) |
| Which tree-size limits come from shape and which from runtime admission? | [3-bet sizing](hu_3bet_multisize_example.mjs) · [theory preset](hu_3bet_theory_preset.mjs) · [preset test](hu_3bet_theory_preset.test.mjs) · [two sizes + one raise](hu_3bet_two_size_one_raise.mjs) · [wide river](hu_3bet_wide_river_proof.mjs) · [flop capacity](hu_3bet_full_flop_capacity.mjs) · [resource gate matrix](solver_protection_matrix.mjs) |
| Can we distinguish structural preflight from a successful product save? | [CPU baseline](cpu_practical_full_flop_baseline.mjs) · [stdin capacity](flop_capacity_stdin.mjs) · [shape check](flop_shape_check.py) · [medium flop](flop_medium_review.mjs) · [flop product acceptance](flop_product_accept.mts) · [historical product paths](flop-product-paths.json) |
| Can the product submit, read and reopen the same turn study? | [Cutover cases](turn-cutover-cases.json) · [matrix test](test_turn_cutover_matrix.mjs) · [job probe](turn_job_probe.mjs) ([test](test_turn_job_probe.mjs)) · [study probe](turn_study_probe.mjs) ([test](test_turn_study_probe.mjs)) · [product acceptance](turn_product_accept.cjs) · [bridge](turn_product_bridge.py) |
| Can I re-run the paired river and isolated GPU measurements? | [River memory harness](matched_river_memory.py) · [river pilot](matched_river_pilot.py) · [CUDA smoke](hu_3bet_cuda_terminal_smoke.py) · [batch kernel](hu_3bet_terminal_batch.ptx) · [CUDA lab](../cuda/README.md) |

[Figure generator](generate_figures.py) · [Audit figure generator](generate_audit_pairs_figure.py) · [Historical results](RESEARCH-RESULTS.md) · [CPU engineering lessons](ENGINEERING-LESSONS.md). Archived binaries and private weights are not shipped. A public result or figure can be inspected without those inputs; exact replay of a run that used them cannot.

[CPU turn experiment](../src/cpu/TURN.md) | [Algorithm definitions](../docs/research/ALGORITHMS.md)
