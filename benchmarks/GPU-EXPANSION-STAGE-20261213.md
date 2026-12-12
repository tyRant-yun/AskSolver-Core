# GPU tree expansion: observed capacity and the next acceptance gate

**English** · [简体中文](GPU-EXPANSION-STAGE-20261213.zh-CN.md) · [Benchmark atlas](README.md)

## Question and measurement

How far can we add legitimate actions without overflowing local GPU memory? A wider betting menu changes the game; hardware residency changes the cost on the same game. The three blocks below separate those questions. Measurements are single observations on Windows and RTX 4070 SUPER; explicit allocation counts allocations owned by the solver, not OS-wide memory. Quality is half-NashConv of the source game's frozen strategy against best responses, normalized by the respective starting pot.

### 1. Residency at a fixed checkpoint: historical hardware evidence

Both original 2,861,164-node 3-bet runs were paged. At the same observed checkpoint (round 224), they report 0.4877% and agree exactly on the audited root EV, best responses, an inspected turn distribution, and saved flop/turn FP32 policy bytes. Lower residency saves 0.98 GiB, but transfers 2.83 GiB more per iteration and costs 103 s end to end. This is **not** an exact-versus-split algorithm comparison or a future acceptance gate.

![Higher versus lower GPU residency: allocation, PCIe traffic and elapsed time](figures/gpu-expansion-stage-20261213-paging.svg)

### 2. Expanded games: what was actually solved?

| Measured case | Game scope | Public nodes | Owned device peak | Rounds | Half-NashConv / pot | Observed elapsed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Add BB half-pot on flop | All three streets, BB now 33/50/75% on flop; otherwise unchanged | 3,266,648 | 6.37 GiB | 224 | 0.4961% | 317.25 s |
| Six sizes, two ordinary raises | Conditional Q♥ turn + all 48 legal physical river cards, under one check/check flop history | 169,437 | 3.68 GiB | 448 | 0.3462% | 73.94 s |

The first case has 671 × 451 physical combinations at 8♥ 7♦ 2♣, a 20 bb starting pot and 90 bb behind. Added 50% occupies 27.0% of the weighted root strategy; no additional ordinary raise was introduced. The second case starts deeper on the specific check/check line with 636 × 428 combinations and the same pot and remaining stack. Both seats have 20/33/50/75/100/120% on turn and river; ordinary raises add 50% or 70% of the matched pot up to twice per street. The inclusive low-SPR all-in branch remains legal at SPR ≤ 1.5. An actual second ordinary raise line is bet 4 bb → raise to 18 bb → re-raise to 46 bb. The conditional result does not establish flop strategy or a full-game quality bound.

### 3. Census only: rich three-street tree

![Structural counts for original, river-expanded, front-expanded and all-streets-expanded trees](figures/gpu-expansion-stage-20261213-census.svg)

Giving all three streets the richer menu yields **47,544,592 public nodes** and about **171.75 GiB for the two FP32 state banks alone**. The front-state sketch is ~1.56 GiB including its fixed buffers/indices but excluding continuation and runtime overhead. Neither figure is a measured peak of a completed six-size solve. The rich flop+turn menu with the old river has 19,186,528 nodes by census; no training rate is inferred from this count.

## Next acceptance: readable policies under 10 GiB

Complete the full **flop + turn** real-wide-range target: both seats' six opening sizes, up to two ordinary raises, legal sizing, and the low-SPR all-in branch; return a read-only policy the user can open, with evidence of a genuinely reached second raise. River continuation estimates must be labeled as estimates; identify the quality metric, what it measures (proxy vs. full-game), the audited boundaries/error and any unvalidated coverage. Report actual peak against the **10 GiB** operating budget rather than treating an allocation projection as success. Do not add another exact full-tree training A/B as a prerequisite. Current evidence supports one smaller expanded three-street solve and one conditional rich turn+river solve; **the full acceptance target has not been met**.

[Sanitized aggregate CSV](results/gpu-expansion-stage-20261213.csv) · [Quality checkpoints](results/gpu-expansion-stage-20261213-checkpoints.csv) · [Previous evidence ledger](GPU-CAPACITY-LEDGER-20261212.md). Only aggregate results are distributed; private ranges, raw policies and full run payloads are not public reproduction inputs. CSV empty cells mean not measured / not applicable, never zero. Local case training time sums submit-and-sync checkpoint spans; its wall includes setup, training and quality audit. The larger case reports wall including tree preparation and verification; do not divide these two different scopes to claim a speedup.
