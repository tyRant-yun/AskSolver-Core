# What reduced time and memory in the CPU solver

[简体中文](ENGINEERING-LESSONS.zh-CN.md) · [Benchmark atlas](README.md) · [External baseline identity](BASELINES.md)

These are research measurements from the postflop CPU development branch, not results for the Windows workbench or proof of parity with Postflop Solver. Until the experimental code and the appropriate inputs are published separately, the public CSV and figure are reproducible; the exact solver runs are not necessarily replayable from this checkout.

## Share final hand rankings and preserve each betting history

Dealing either of two board cards first gives the same showdown rankings. The turn blockers and betting histories can differ. Compact shares immutable five-card-board rankings. Each history projects from its own turn range and keeps separate regret and average banks. Count the ranking allocation once and charge both projections and all references. The test `reversed_deals_share_ranks_but_project_from_their_own_turn` covers reversed deals and hand order.

Each quality check traverses the tree once per seat and carries both average-policy value and best response. At a decision, aggregate compatible opponent reach before choosing the best action for each private hand. The two values can share terminals and opponent reach. Allow room for both columns when seat widths differ. Use `evaluation_keeps_the_frozen_state_and_the_next_update` to compare frozen bytes and the following update, and `direct_frozen_profiles_match_pair_oracles` to check both values independently. Reused workers still reduce results in physical deal order to preserve the order of floating-point sums.

At fixed checkpoint cadence, changing the averaging exponent can help some quantized games reach their target sooner and slow others. Fix the held-out boards, prices and acceptance criteria in advance. Separate paired successes from iteration limits and compare per-hand mixing at equal iteration counts. For pot percentage, divide half the sum of both best-response gains by the starting pot and multiply by 100. Include reach alongside large changes on rare hands. A few earlier successes alone cannot justify a new default.

## Distinguish device residency, frozen bytes and first query

For a resident GPU solve, native bank size, driver allocations and peak local memory reported by the operating system answer different questions. Group arrays by lifetime and release each allocation through its original base address. At freeze time, keep only the allocations needed for the average policy. Graph capture can itself raise peak usage on small trees. Keep direct execution available near the budget. Use `cuda/worker/test_training_memory.py` to check release order, memory headroom and reach dependencies.

Record preflight, actual training peaks, checkpoints, device teardown, archive writing, reopening and the first query for each seat separately. Authenticate every source bank during encoding. After recovery, independently decode the complete archive and verify the policy stream. A successful root query can leave a damaged middle block untouched. Preserve the frozen source until the required checks finish. Report end-to-end wall time alongside parallel task timings and count overlapping intervals only once.

## Admit a river lock against the resident public tree

A synthetic flop archive expanded to 2,429,928 public nodes but had just 49,608 resident tree nodes. Charging 1 KiB per expansion on top of 256 MiB and 16 times the index length exceeded the previous 2 GiB ceiling before either worker could examine the requested river.

Verify the directory on the same open file. Authenticate the expanded count for identity. Check each template allocation against the shared grant before growing the tree. With 326 and 621 hands the reader reservation was 324,835,296 bytes. A nine-node window added 130,709,600 bytes for the single solve or 302,334,432 for a paired experiment. Recheck before execution. The two processes peaked near 130 and 144 MB of committed memory in 80 rounds. The estimates allow additional scratch space.

The old report bound also charged both seats for every action. Account for acting and non-acting rows separately, switch to lossless tuple transport for larger results, and verify the actual byte count. Work, depth and protocol limits remain independent. Run `tests.test_policy_lock_admission` for preview, execution, interrupted work, insufficient grants and source integrity.

## A fixed-policy replay stalled before its first turn

In the cooperative reader one native call previously owned all the branches for a physical turn. With 10,606 nodes, 640 and 720 hands and 6,687,120 action slots a public synthetic bank needs 21,111,280 visits. That exceeds the 20,000,000 per-call limit while the total remains below the streaming ceiling. The earlier 560/640-hand fixture for the same tree needed only 18,627,600. Zero committed turns alone reveals nothing about host memory.

The scheduler now splits an oversized bank at complete flop action prefixes, then at river boundaries if needed. Each bank keeps private counterfactual sums. Only a complete bank with a verified source and a live waiter can advance the ordered FP64 prefix. Total work, retained frontiers, workspace and host headroom remain bounded. A failed visit check can report an exact count or an explicit lower bound.

[Hybrid tests](../study/test_policy_hybrid.py) cover the exact boundary, one cell over, nested streaming, an indivisible trunk and interruption within a bank. They compare both seats and the frontier independently of training or convergence.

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

## 5. Diagnose the first incomplete policy-value bank

The [hybrid reader](../study/POLICY-HYBRID.md) publishes a flop value only after all 49 physical turn banks have contributed. A counter of 0/49 can describe a queued job, work in the first bank, or a refusal before allocation. Read the state and its reason. Independent reached equity can finish in all three cases.

At `d950690` the foreground and background jobs both used the cooperative path. A 256 MiB total left 228 MiB after cache reserves. The reader added the trunk's 1,177-board native rank table to a bank's scratch, although each native call releases its own table on return. Earlier small fixtures fit the sum. The older whole-root streaming fallback could not resume a verified bank prefix, so enabling it on a failed admission would have lost the scheduler's guarantees.

In `53de9a4` the evaluator retains the trunk descriptors, frontiers and safety margins and charges the peak of disjoint phases. Only the unconfigured hybrid reader may grow past the old total, within current headroom and a 512 MiB ceiling. A fixed budget stays fixed. The [CPU regression tests](../study/test_policy_hybrid.py) check both seats, pressure between banks, resumption without double counting, bounded results and separate resource failures. Recheck the same frozen policy with both an ample reference and a constrained reader. Include a case where the whole bank alone exceeds the old workspace.

| Public synthetic policy, no training | Old hybrid | Corrected peak, explicit 256 MiB | Automatic |
| --- | --- | --- | --- |
| 87,967 nodes, 960 × 1,040 hands | 249,268,224 B combined estimate, refused | 168,167,488 B, 49/49 | 49/49 |
| 519,706 nodes, 560 × 640 hands | 243,081,152 B bank alone, refused | 260,299,840 B combined peak, refused | 49/49 |

Both seats' root and post-check reports, including the actor's per-hand action values, matched the original standalone bulk and turn-frontier references respectively. A pause after one bank on the second case preserved independent equity and resumed to the same result. These are admission and correctness checks. They establish neither a particular user's failure cause nor wide-tree solve, save or latency guarantees.

### Keep the evidence boundaries separate

- **Archive identity and fold equity.** The change from `942c48e` to `7af4513` is in the tree of `d950690`. Two archives can have identical policy words and different range weights. Check the manifest and file stamp before using a cold or warm projection and again before returning it. Even a fold needs FP32 and FP64 output vectors before reporting absent equity. [Current-street tests](../study/test_current_policy.py) vary one opponent weight and deny a one-byte fold budget. This demonstrates a Core boundary, with no evidence of a cross-archive result in a single-archive client.
- **Scheduling cost.** An unmerged experiment at `2941802` tested 64 rapid replacements while a background job was paused. Ranking every waiter at every cancellation probe repeats work while the queue is unchanged. Its test counts priority calls, checks independent subscribers and keeps every cancellation point. This experiment is outside `d950690` and the admission change. No scheduling speedup is claimed here.
- **Research fold-frequency display.** An unmerged research experiment at `c410f4c` identified a singleton board dimension that broadcast a bettor's jam weights onto the opponent axis. Weight the joint matrix by the bettor's rows for both reference and actual frequencies. The asymmetric example expects 2/7 and 5/7 for the reference, an absent actual frequency at zero reach and 9/13 after an all-jam response. This diagnostic belongs to the research projection only. Its implementation and tests are outside this baseline.

## River zero equity and EQR

On `f5053cd`, the synthetic river Ac 9h 7d 4s 2c puts JsQh behind three AA combos of weight 0.37125 each. Qh blocks QdQh of weight 0.50125. Ascending compatible mass was 1.1137500000000002 and descending net loss was 1.11375. Reconstructing equity from these sums left 1.1102230246251565e−16. In a 10 bb pot with EV −0.3149527609348297 bb, hand and QJo EQR became −283684227357081.6. The existing near-zero compatible mass guard did not apply.

The [reader](../study/stream_eval.cpp) retains both M14 rank sweeps and the signed EV recurrence. On a complete five-card board both EQ outputs use total opponent weight, live hand count and FP64 rounding error to select uncertain numerators. Only these hands need a direct sum of compatible wins and half ties. The bound only triggers recomputation. A live hand with no win or tie has EQ zero and null EQR. Its negative EV still contributes to the numerator of a mixed class under the [report contract](../study/REPORTS.md).

The [regression](../study/test_current_policy.py) fixes a bet to 250 cbb and a call. It covers pure loss, a winning or tying opponent matchup of weight 10⁻¹⁸ and another combo in the same class that can win. Both tiny positive equities survive. The change leaves dealing, training, archive formats and previously stored values intact. The evidence concerns river projections only. Flop, turn and wide-tree performance remain unverified here.
