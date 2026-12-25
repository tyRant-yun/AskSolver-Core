# What reduced time and memory in the CPU solver

[简体中文](ENGINEERING-LESSONS.zh-CN.md) · [Benchmark atlas](README.md) · [External baseline identity](BASELINES.md)

These are research measurements from the postflop CPU development branch, not results for the Windows workbench or proof of parity with Postflop Solver. Until the experimental code and the appropriate inputs are published separately, the public CSV and figure are reproducible; the exact solver runs are not necessarily replayable from this checkout.

## Engineering question

Wide-range solving revisits large state arrays each round, while an independent audit traverses its own terminal evaluations. Timing the two together makes it difficult to distinguish better convergence from cheaper execution. The experiments below separate those costs and retain rejected choices as evidence.

## 1. Optimize the phase that dominates

The training-loop fusion had to preserve both scheduling and output semantics. One early version was slower; moving the persistent table to an action-major layout also failed to give a consistent win. Scratch reuse and fixed-size normalization subsequently gave inconsistent results across two fixtures. Do not infer a hardware win from a layout diagram; check where the immutable and updated state is actually read.

In the 576 × 407 raised turn fixture, a sampled showdown profile attributed about 77% of showdown time to lookup and blocker correction, and only about 0.23% to the precision fallback. Replacing the lookup with two sweeps through ordered hand ranks reduced the mean process CPU time of an alternating 20-round pair by 43.5%. A separate 180-round run wrote the same snapshot byte for byte. This observes one implementation change; it does not imply 43.5% end-to-end acceleration.

## 2. Keep the policy fixed when timing an audit

![Ratios of candidate audit time to each phase's own baseline; six measurements per phase](figures/wide-turn-audit-pairs.svg)

[Paired timings (CSV)](results/wide-turn-audit-pairs.csv) · [Figure generator](generate_audit_pairs_figure.py)

- **M14:** exact showdown sweeps reduced median paired audit time by 48.4% versus buckets.
- **M15:** sharing the two best-response traversals reduced median paired audit time by 34.0% versus the three-traversal audit. It still computes each player's response to the same fixed opponent policy; the profile EV is evaluated separately.

The paired tests used a frozen strategy on a synthetic, paired-board 352 × 416 turn. Payoffs, both best responses and half NashConv agreed bit for bit. Values are wall-clock timings for equivalent audit work, excluding training and shared policy normalization. The baseline is different for each phase; the percentages must not be added or applied to whole runs. Training also varied in end-to-end spot runs even where training code did not change.

## 3. Separate storage, numerical quality, and convergence

Changing both persistent DCFR banks to f32 halved their nominal cell footprint (16 to 8 bytes total). Two 180-round turn fixtures remained below 0.1% pot half NashConv under independent f64 replay; individual action probabilities did change. Lower measured global exploitability does not certify every per-action strategy value.

A separate 730 × 1,004 HU flop experiment with 857,466 public nodes kept regrets resident and tiled the average-strategy files. Logical reads and writes per round fell from about 9.54 GB **each** to about 2.38 GB **each**, at about 2.53 GiB peak private commit for the hybrid process. After ten rounds the internal audit remained at 144.195 cbb versus a 0.50 cbb target. No quality-gated snapshot was emitted. Logical traffic is not measured device traffic; the result is capacity evidence, not a completed solve or a runtime speedup.

## Reproduce the figure

```sh
python -B benchmarks/generate_audit_pairs_figure.py --check
```

When reporting a follow-up, freeze range weights, tree, precision target and timing boundary; retain timeouts, budget refusals and rejected candidates. See the [head-to-head protocol](HEAD-TO-HEAD.md) for the external comparison.

## 4. Preserve Know Why and Know How across dependent changes

An experiment is not finished when its code or chart is merged; its decision and applicability must influence later work. *Know why* records which user-visible bottleneck, constraints and rejected alternatives motivated a choice. *Know how* records the existing implementation and invariants that should be reused. *Evidence traceability* ties claims to an exact version, input and measured boundary. The next change must reference all three, or make an explicit justified decision that prior evidence does not apply.

The December 2026 GPU/CPU storage regression illustrates this: [Core #38](https://github.com/tyRant-yun/AskSolver-Core/pull/38) directly generated Full and demonstrated a 230.58→158.04 s end-to-first-query comparison on a fixed 10M-node case. [Product #55](https://github.com/tyRant-yun/AskSolver/pull/55) separated on-demand EV from whole-tree archival; on one 6.586M-node frozen policy its Full conversion improved 193.05→35.01 s with identical blocks. But [Product #135](https://github.com/tyRant-yun/AskSolver/pull/135) later exposed Standard/Compact through the older serial RLP conversion. Its 204,495-node functional test passed and explicitly did not measure large-archive performance. The result was a real wide-tree save regression despite successful functional tests. These historical numbers refer to their original versions and workloads, not to a current release speed claim.

A PR touching this boundary must explain whether it preserves direct export, reuse of representative policy, lazy fixed-policy value computation, resource and authenticity checks, and the original measured critical path. Comparative validation must separately measure training, freeze/export, save, verification, first strategy and cold/warm EV. If an old guarantee is changed, record the replacement, reason, scope and evidence; if wide evidence is unavailable, label it unverified. Apply [the PR template](../.github/pull_request_template.md) even for tasks executed by agents. Small changes need not rerun unrelated workloads; they do need a reasoned impact decision.
