# Two opening sizes in a device-resident three-street HU tree

**English** · [简体中文](README.md) · [Reproduction and versions](REPRODUCE.md)

## Question

Can a real wide-range 3-bet pot fit in 10 GiB without locking the out-of-position player, pruning the river, or moving training state into host memory? Do two legal opening sizes carry different hand distributions, and does that imply a measurable EV benefit?

## Setup

One flop: 8♥7♦2♣. Start with 20 bb in the pot, 90 bb behind, and 671 BB/OOP × 451 SB/IP weighted combinations. Both players can open 33% or 75% on the flop and 50% or 75% on the turn. The river menus vary by experiment. Each street permits one regular raise, adding 60% of the pot after matching the wager, followed by a legal all-in re-raise. The separate matched SPR ≤1.5 rule permits a legal all-in earlier. Stack-capped actions with the same target are deduplicated.

An RTX 4070 SUPER ran 256 iterations per formal tree. The independent CPU FP64 evaluator read the resulting policy and recomputed EV and best responses on the same tree. The error below is half NashConv as a percentage of the initial pot; it is not a confidence interval or evidence of optimal sizing.

## Results

| River opening sizes (BB × SB) | Average-policy storage | Public nodes | Peak process-local VRAM | Training / end to end | Half NashConv |
| --- | --- | ---: | ---: | ---: | ---: |
| 33/75 × 33/75 | Half-width river | 2,679,708 | 7.796 GiB | 137.53 / 160.66 s | 0.3992% |
| 33/100 × 33/100 | FP32 | 2,566,812 | 9.646 GiB | 134.30 / 157.66 s | 0.3976% |
| 33/120 × 33/120 | FP32 | 2,453,916 | 9.183 GiB | 135.65 / 161.11 s | 0.3865% |
| 33/120 × 33/120 | Half-width river | 2,453,916 | 7.089 GiB | 125.53 / 155.08 s | 0.3865% |
| 33/75 × 75/100, **FP32 research baseline** | FP32 | **2,348,076** | **8.775 GiB** | **123.15 / 144.79 s** | **0.4061%** |

![Measured local memory and training time](results/resident.svg)

On the same 33/120 tree, half-width river average-policy storage saved 2.09 GiB and reduced training time by 7.46% in this run. Independently measured root EV changed by 0.00000148 bb, but 760 action slots moved by more than one percentage point. Keep FP32 as the reference. The largest measured process-local peak across completed runs was 9.656 GiB. There was no observed growth in non-local usage, and the solver did not opt into host spill; WDDM sampling cannot rule out transient eviction. The 33/75 symmetric FP32 run was refused before training.

When both non-all-in river sizes were genuinely available, their action-specific hand distributions differed: mean TV distance was 0.632 for BB and 0.424 for SB. That supports testing seat-specific menus, not a causal advantage over a single size. All seven one-sided restriction intervals against the common four-size river reference include zero. Do not rank the menus by their self-play EV. The 6.6 bb flop bet/call line is the highest-contributing line in the fixed-menu, frozen-policy diagnostic and is a good target for follow-up.

![Per-seat use of each opening size](results/sizes.svg)

## Scope and reproduction

This is a single-board **research baseline**, not a production GPU backend or a universal menu. The public aggregate tables, topology checks and figures can be verified without private inputs. Exact CUDA replay also requires the fingerprinted local fixtures and PTX listed in the reproduction notes; they are not all distributed. The next acceptance step is an out-of-sample board and a tighter one-sided evaluation, then a production worker that reproduces the legal tree and fails closed when it cannot remain device-resident.

[Resources and timing](results/resources.csv) · [Root EV and best responses](results/roots.csv) · [Restriction intervals](results/losses.csv) · [Line reach](results/lines.csv) · [Precision errors](results/errors.csv)
