# Correct the betting tree before measuring GPU capacity

[简体中文](GPU-CAPACITY-LEDGER-20261212.zh-CN.md) · [Benchmark index](README.md) · [Earlier restricted game](GPU-WIDE-THREE-STREET-20261212.md) · [Aggregate CSV](results/gpu-capacity-ledger-20261212.csv)

## Question and control

Does the GPU fit the intended three-street game, or only a smaller game with fewer legal actions? The earlier input used a dash for the out-of-position (OOP) open menu on every street, which forced OOP to check before facing a bet. It did not remove OOP responses or raises. That run is valid evidence for its **restricted historical game**, not a representative baseline for this action menu.

The corrected representative heads-up 3-bet case has 20 bb in the pot, 90 bb effective behind and 671 × 451 positive legal combinations in corrected seat order. OOP opens at 33% or 75% on the flop, and 75% on turn and river; in-position (IP) open menus are 33/50/75%, 50/75/100%, and 33/75/125%, respectively. The ordinary raise cap is one and the minimum is 100 centibb (1 bb). Amounts are integer centibb; percentages specify candidate actions, not observed frequencies. Only aggregate metadata is public; the source ranges and per-hand results are not included.

## Capacity ledger

| Game / layout | Public nodes | Memory evidence |
| --- | ---: | --- |
| Earlier restricted game | 906,864 | 3.648 GiB explicitly owned device buffers; historical OOP-check-only open menus |
| Corrected menu, before adding explicit jam | 2,105,514 | 9.204 GiB estimated, layout k4 |
| Corrected menu plus low-SPR jam | 2,529,385 | 10,761,942,856 bytes (about 10.02 GiB) estimated for k1 full residency; 1,256,458,786 policy cells |

The later FO10 measurement on the restricted tree used one RTX 4070 SUPER, grouping four turn cards per batch. It explicitly owned 3,916,766,824 bytes (3.648 GiB); the sampled change in device usage was 3,934,257,152 bytes (about 3.664 GiB). The earlier report lists 5.489 GiB for its own 3/3/3 setup. The common 906,864-node count does not establish identical accounting or layout across runs.

The explicit jam adds 20.13% to the corrected pre-jam node count. The measured and estimated columns are not interchangeable. Layout labels differ; none of these numbers gives a speed ratio or the current device's allocatable budget. At the time of the capacity runs neither corrected game had a training result. The first measured run below uses the corrected tree with jam; the pre-jam layout is still estimation-only.

### Legal actions at low SPR

For a candidate jam, evaluate effective stack-to-pot ratio after matching the outstanding bet (zero to match at an unopened node). At effective SPR ≤ 1.5, admit the jam as an explicit legal action even if the ordinary raise menu is capped. Deduplicate an equal raise-to target. An under-minimum short all-in does not reopen raising. Five isolated Rust gate tests passed; they cover the new action-generation rule, not GPU execution.

A concrete branch check exposes an omission without any private ranges. Start with a 20 bb pot and 90 bb behind; OOP checks, IP bets 6.6 bb, OOP raises to 23.2 bb, IP calls, and Q♠ is dealt. At the next first action the pot is 66.4 bb and effective stack is 66.8 bb. The observed action menu is check, bet 49.8 bb, jam 66.8 bb. To reproduce the arithmetic, add both 23.2 bb commitments to the starting pot, subtract 23.2 bb from the starting stack, and apply the 75% candidate and low-SPR rule. This checks one line, not the whole tree.

## Single-board GPU measurement on the corrected tree

A host-backed average-policy run on one RTX 4070 SUPER (12 GB) measured the corrected river-jam-enabled tree: **2,529,385 nodes, 671 × 451 combinations**. At iteration 224 the **first sampled passing check** was 8.75522 cbb, or 0.437761% of the 20 bb starting pot. This is one reference board (8♥ 7♦ 2♣), not an iteration minimum, a cross-board acceptance result, or a speed comparison against the earlier restricted game.

| Measurement | Result |
| --- | ---: |
| Training wall time | 403.872 s |
| GPU events during training | 133.25 s |
| Quality checks | 26.54 s |
| Load and plan | 14.07 s |
| Total, excluding separate native tree build and independent replay | 446.42 s |
| Explicit CUDA allocation | 6,249,200,160 B |
| NVML free memory | 9,751 → 3,507 MiB |
| Mapped host average-policy storage | 4,615,453,260 B |
| Host↔device transfer sum and transfer interval | 2.215 TB / 275.69 s, yielding 8.04 GB/s |
| Maximum device temperature | 58 °C |

Stage timers use different scopes; do not sum the GPU events and transfer time as a wall-clock decomposition. Transfer throughput is host↔device, not GPU DRAM bandwidth. These measured host-backed allocations are not directly comparable with the full-residency layout estimate above.

The same-game action structure was validated. The normalized terminal values of 4,480 independent FP64 samples differed by at most 4.14 × 10⁻⁷; this is a sampled terminal check, not an independent whole-solve quality proof. The raw output contains 37,196,104 bytes of first-two-street averages only: no EV and no complete strategy library.

The following 224-round normalized replay aggregates use acting-hand reach × compatible opponent mass. Percentages are aggregated frequencies, not per-hand recommendations.

| Public node and acting seat | Check | Smaller action | Larger action |
| --- | ---: | ---: | ---: |
| 8♥ 7♦ 2♣ root, BB | 12.3865% | bet 6.60 bb: 36.1454% | bet 15.00 bb: 51.4681% |
| BB check → SB bet 6.60 → BB raise-to 23.20 → SB call → Q♠, BB | 50.1496% | bet 49.80 bb: 39.0174% | jam 66.80 bb: 10.8329% |

## Saved results: measure delivery separately from training

Three private sample packages compared policy + index + inputs totaling 6.53 MiB with approximately 707.73 MiB for full artifacts: over 99% fewer saved bytes across these samples. Holding terminal calculations fixed, direct prefix extraction went from 45.85 s to 38.20 s in a separate paired observation, with identical retained output. Neither measurement changes or establishes GPU training memory.

An independent cross-street replay on the earlier restricted game covered 7,080 early decisions; 21 FP64 checks had a maximum EV discrepancy of 2.72 × 10⁻⁶ bb. Lossless retention used 8.48 MB per board in the observed sample. A 13.85 GiB estimate belongs to the earlier model only, not the corrected tree. Browser equity diagnostics (four samples: about 0.20–0.34 s on flop and 0.04–0.08 s on turn) timed a different operation from solving. A local one-click replay on flop 2♣7♣8♦ used the earlier locked game: 0.91 s for 200 GPU CFR+ iterations and 0.99250 cbb local score on a 33.2 bb pot. That is not correctness or timing evidence for the original full continuation.

## Next comparison

Freeze legal action menus, seats, range digests, and a tree identity first; compare runs only on that same tree with the same checker and quality gate. Report layout estimates, attempted allocations, actual peaks, and completed solve time in separate columns. Compare persisted outputs only after freezing the terminal engine and expected retained records. The [aggregate CSV](results/gpu-capacity-ledger-20261212.csv) preserves evidence classes and units; it does not enable independent reproduction of the private-input benchmark.
