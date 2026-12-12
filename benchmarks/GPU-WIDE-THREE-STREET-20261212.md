# Fitting wide, three-street CFR+ into a 12 GB GPU

[简体中文](GPU-WIDE-THREE-STREET-20261212.zh-CN.md) · [Benchmark atlas](README.md)

> Scope update: All training and convergence results below belong to the **earlier restricted game**, with OOP forced to check first each street. The [corrected action-tree capacity ledger](GPU-CAPACITY-LEDGER-20261212.md) reports the expanded menus and legal jam separately. The [first corrected run with jam](GPU-CAPACITY-LEDGER-20261212.md#single-board-gpu-measurement-on-the-corrected-tree) measured a single board; it is not a matched baseline for the older results below.

## Question and method

Can a resident CUDA solver train an unpruned reference HU 3-bet action tree with ordinary desktop headroom? Which changes reduce **whole-iteration** work rather than a single kernel? On Windows with an RTX 4070 SUPER, we fix 8♥ 7♦ 2♣, 813 × 1,033 weighted private combinations, a 20 bb pot and 90 bb behind. OOP checks first on each street; the responder can raise up to once at 50% of the pot after matching, unless explicitly testing a second flop raise. Natural all-in clipping is part of the game definition. Keep the same eligible public runouts and all betting histories. The private ranges are a reference input, not validated ground-truth GTO ranges.

## Why the implementation changed

| Problem | Change and test | Decision and limit |
|---|---|---|
| The full-tree temporary arrays would coexist on the device. | Keep the two FP32 training banks resident. Build the action and chance topology from the native exporter; reuse reach/value scratch between seats and between groups of turn cards. The 4×4 full-topology trial and weighted, asymmetric 8×16 five-round trials tested both alternating updates, root, reach and the full training banks against CPU parity. | Preserve public-card accumulation order across groups; a reversed-order negative control changed rounded values. Small cases validate scheduling, not wide throughput. |
| Pairwise showdown repeats the same rank relation across leaves. | Share fixed board ranks across betting histories, but keep each history's reach. Use rank-ordered positive prefix and suffix sums with suit-card exclusion; a warp scans the long global list. Keep FP64 in the local scan and cancellation step, not in the persistent FP32 banks. | In the matched 12-board resident test, both seat medians summed to a 5.85× kernel gain; 132,912 outputs matched the serial sweep. The wide real turn group was 5.92× with 92,300 independently sampled outputs. The 8×16 integration was ~20% slower due to launch costs; do not claim a universal or solver-level 5.9× gain. |
| After optimizing showdown, direct folds dominated training. | Reduce compatible reach per fold with one total, card marginals, and the exact-hand add-back. On the same wide tree and same showdown path, the median of three complete alternating rounds moved from 551.58 to 201.45 ms. | Check sampled leaves with direct FP64 arithmetic. This A/B omits iterative convergence, archive integrity and first query. |

## Measured wide runs

The menus are the counts on flop/turn/river. The 3/3/3 changes 100% to 75% and adds 125% on the river, so it is not a single-size addition vs 3/3/2. A round means that both seats update in order. Frozen average-policy checks observe half-NashConv as a fraction of the starting pot; 0.5% is 10 cbb here.

| Bet menus | Public nodes | Explicit device bytes (GiB) | Train 128 rounds | Setup + training + checks | Half-NashConv at 128 |
|---|---:|---:|---:|---:|---:|
| 2/2/2 | 516,279 | 3.717 | 25.83 s | 30.53 s | 0.3412% |
| 3/2/2 | 630,210 | 4.480 | 31.29 s | 36.61 s | 0.3397% |
| 3/3/2 | 801,024 | 5.617 | 40.05 s | 46.93 s | 0.4204% |
| 3/3/3 | 906,864 | 5.489 | 47.50 s | 56.55 s | 0.4375% |

![Half-NashConv on the four measured menus](figures/gpu-wide-convergence-20261212.svg)

For all four menus, round 96 was above the target and round 128 was the first tested checkpoint below it. The curves connect only measured points. These are four different game abstractions, one run per menu, not a solver-vs-solver comparison or evidence that heavier menus improve strategy quality. The apparent drop in memory at 3/3/3 is from shrinking the turn-card batch from eight to one, **not** from introducing another bet. Explicit buffers and sampled device-wide free memory are separate measures; see the phase ledger below. Mixed-precision scratch represents numeric behaviour of this implementation, not a requirement to run FP64 training state.

## Limits: second raises and SPR

On 3/3/3, a second legal flop raise adds 35,926 nodes (3.96%); known branches are constrained by effective stacks. Three alternating rounds fit in 5.631 GiB of explicit device buffers; time to target was not tested. The high-SPR counterfactual keeps the ranges and menu fixed, changing only the pot and behind stack. It predicts capacity, not the correct range for a different preflop line.

![Tree size by menu; memory at different SPRs, with projections marked](figures/gpu-wide-capacity-20261212.svg)

At 16 bb/92 bb the native tree has 1,138,095 nodes and the CPU layout estimates 6.973 GiB for the smallest batch. At 5 bb/97.5 bb the native tree has 2,180,472 nodes and estimates 14.230 GiB. Neither received a GPU training run. Larger stacks relative to the pot keep more bet sizes distinct rather than collapsing them into all-in. The single-raised pot's two resident FP32 training banks alone exceed the nominal 12 GB device; merely reducing scratch batch size cannot fix it.

## Evidence and reproduction status

- [Topology and timings](results/gpu-wide-menu-20261212.csv), [phase and memory ledger](results/gpu-wide-3bet-qa-20261212.csv), [convergence checkpoints](results/gpu-wide-3bet-convergence-20261212.csv), [SPR census](results/gpu-wide-spr-20261212.csv), [figure builder](generate_gpu_wide_figures.py).
- The measured native baseline was `aea20c36450c35f6db17004983644aff59111e01`, with additional isolated CUDA and layout harnesses. This documentation draft includes aggregated records and replayable figures; it does **not** make those research commits or the original private input available. A public fixture, pinned measured harness and exact commands are a follow-up before claiming public end-to-end reproducibility.
- Best-response checks evaluate a frozen average policy but reuse the training terminal and chance kernels. The CPU reference independently recomputed a sample of terminals, not the entire tree. These are not save, reopen, first-query or product compatibility measurements.
