# ART8 · Time to solve eight raked games

**English** · [简体中文](README.zh-CN.md) · [Protocol](PROTOCOL.md) · [Previous run](baseline.csv) · [All checkpoints](results.json) · [Diagnostics](diagnostics.json)

[G6 · TexasSolver GPU comparison](G6.md) measures mixed-precision training, FP32 state and alternative layouts with paired timings on 3BP1, BIG2 and SRP1.

[G5 · Three development cases](G5.md) isolates reach propagation, river prefix writes and positive regret discounting. It also compares the G4 series with other GPU solvers.

[G4 · Eight-game rerun](G4.md) compares the latest fixed configuration with G1 and the published ART/GTO times.

[G2 follow-up on 3BP1 and BIG2](G2.md) compares graph batching, fused reach, dead stores and quartic averaging. The eight-case table below remains the G1 reference.

[G3](G3.md) tests register-local river scans, shared reach inputs and negative regret discounting on the same two cases.

G1 reached **8/8** on a 12 GB RTX 4070 SUPER. The previous FP32 run reached 4/8. Among those four comparable cases, the median of prior time divided by G1 time was **2.04×**. The median time ratio to [ART/GTO's published series](https://artgto.com/benchmarks/) fell from 20.66× to 10.05× on the same four games. Across all eight it was **11.06×**.

| Case | Turn groups | ART/GTO s | Prior s | G1 s | Rounds | CPU gap | Peak MiB | G1 / ART |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4BP1 | 49 | 0.577 | 6.924 | 5.090 | 200 | 0.048481% | 429 | 8.82× |
| 4BP2 | 36 | 0.589 | 10.586 | 4.848 | 200 | 0.048167% | 541 | 8.23× |
| 3BP1 | 36 | 8.352 | 263.113 | 130.951 | 875 | 0.049493% | 2,167 | 15.68× |
| 3BP2 | 36 | 6.898 | 160.988 | 77.743 | 500 | 0.046624% | 2,273 | 11.27× |
| BIG2 | 23 | 20.538 | VRAM | 332.900 | 650 | 0.049202% | 6,629 | 16.21× |
| SRP1 | 36 | 32.324 | VRAM | 435.994 | 825 | 0.049048% | 6,743 | 13.49× |
| BIG1 | 36 | 38.408 | VRAM | 416.937 | 625 | 0.046203% | 8,169 | 10.86× |
| BIG3 | 49 | 50.274 | VRAM | 431.187 | 625 | 0.049516% | 8,515 | 8.58× |

One timed series on 2026-12-20, Windows 11, driver 610.88, Python 3.12.13, NumPy 2.4.6. Times include training and checks through first half NashConv ≤0.05% of pot. Setup, independent CPU replay, archive and query are excluded. Peak is WDDM process-local usage. VRAM denotes refusal before training. Every final physical replay passed. The largest EV or BR discrepancy was below 0.000002 bb.

The reference is ART/GTO 0.9.74 on its TexasSolver GPU trees, measured by the vendor. These timings are engineering comparisons. The [action templates](games.json) are reconstructed. Adjusted decision counts agree on the first four and differ by about 0.22% on the last four. We lack an exact cross-solver tree match and a shared external judge. One additional 4BP1 validation took 5.985 s for the same 200 rounds and identical replay, illustrating timing variability. The table retains the original series.

## Where the improvement came from

In a separate 25-round 3BP1 probe, elapsed time changed from 7.682 s to 5.963 s after the showdown change, 4.539 s with turn orbits and 4.224 s with compact storage. State fell from 4,558 to 3,347 to 1,674 MiB. The new showdown alone reproduced both seats' starting control EV and BR at round 25 on 4BP1 and 3BP1. Changes in precision or summation order can change the number of rounds to target.

A separate [CUPTI trace](profile_run.py) recorded 5,083 training kernel calls per round, down from 6,901. Showdown and reach propagation took 37.73% and 31.06% of summed kernel durations. The old shares were 49.70% and 23.64%. Trace durations are diagnostic only. Use [build_tools.py](../profiling/build_tools.py) with the profiling dependencies, then run `python -B benchmarks/art8/profile_run.py target/art8/trace`.

## Reproduction

From the repository root, the first command checks the public record using Python 3.11+ and the standard library. The second block rebuilds the eight games and runs the suite. Use a fresh Python environment on Windows x64 with UCRT64 g++ (C++20), NVIDIA drivers, NVML and an otherwise idle GPU. Only the line with `--audit` starts a GPU solve. Use fresh output directories. To stop safely, create an empty `STOP` file inside the active output directory.

~~~powershell
python -B benchmarks/art8/verify.py
~~~

~~~powershell
python -m pip install numpy==2.4.6
python -m pip install --target target/profile-nvrtc nvidia-cuda-nvrtc-cu12==12.9.86
python -B cuda/worker/build.py
New-Item -ItemType Directory -Force target/art8 | Out-Null
curl.exe -fL https://artgto.com/benchmarks/artgto-open-benchmark.zip -o target/art8/public.zip
python -B benchmarks/art8/verify.py --pack target/art8/public.zip
python -B benchmarks/art8/bench.py target/art8/plan --river --compact --iso --plan
$env:OPENBLAS_NUM_THREADS = '1'
python -B -u benchmarks/art8/bench.py target/art8/g1 --river --compact --iso --audit
python -B benchmarks/art8/verify.py --run target/art8/g1
~~~

## Implementation

* [River showdown](river.cu) uses one prefix scan. One warp sums the sorted opponent range and the other sums the blocker lists. Very small compatible mass triggers a second pass over a reduced set. [Synthetic probe](river_probe.py) checks the result against pair enumeration.
* [State](state.py) packs regret and average-policy cells on the turn and river as signed E6M9, with deterministic varying rounding thresholds. The flop and update arithmetic remain FP32. This can change convergence. Overflow traps. [CPU checks](state_test.py) cover the format and cumulative drift.
* [Suit orbits](iso.py) require exact invariance of the board and both weighted ranges. Turn training uses 49, 36 or 23 groups. [CUDA](iso.cu) maps every physical contribution back to the corresponding hand. All rivers stay physical. [Tiny-game oracle](iso_test.py) tests both symmetry rejection and expansion.
* [The adapter](backend.py) derives isolated variants of the existing worker and guards the expected source fragments. [CPU replay](replay.py) decodes average policies and computes both best responses over all physical deals. The worker CLI, archives and product reader stay unchanged. A new worker revision can require a new adapter review.

For diagnostics use `--probe 25 --spots 4BP1 3BP1` in place of `--audit`. Compare no flags, then `--river`, then `--river --iso`, then all three switches on the same hardware. Probes never score. Use `--nvrtc` for a custom DLL folder.

The recorded commit is the checked-out base. The timed working tree was committed as `3f17861` with normalized line endings. Its raw source hash includes test files and Windows line endings. Later changes guard the action hash before admission, delay success until replay completes, and normalize the source hash. Compare the individual PTX hashes when reproducing the measured kernels.
