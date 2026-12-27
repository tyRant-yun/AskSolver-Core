# Historical CUDA river terminal and update experiments

[Current CUDA entry point](../../cuda/README.md) · [W1–W4 stage record](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/STAGE.md)

**Scope.** These early correctness experiments exercise river terminals and resident FP32 updates on fixed synthetic inputs. The [GPU execution plan](https://github.com/tyRant-yun/riverline-solver/blob/6641b6186a31a0c5e12037615836cd4935eb2230/docs/research/GPU-FIRST-EXECUTION.md) records the subsequent proposal; the [benchmark atlas](../../benchmarks/README.md) separately catalogs timed historical experiments.

| Experiment | Baseline or oracle | Evidence | Limit |
| --- | --- | --- | --- |
| Pairwise CPU reduction | Independent FP64 enumeration | Five synthetic terminal fixtures | No hand evaluator, real game tree, or throughput comparison |
| Segmented CPU accumulation | Same FP64 enumeration | Rank and blocker correction, including extreme weights | No timed comparison or device port |
| Driver-only PTX | Host enumeration | Real execution and exact agreement on fixed-point inputs | Not the CUDA C++ target |
| Resident FP32 update | Separate binary64 loop | Repeated launches, audited values and transfer counts | Fixed child values; not CFR convergence |
| Six-node river step | Independent host path enumeration | One complete simultaneous update on one topology | Not arbitrary trees, repeated convergence, or save/reopen |

The central question is whether blocker-correct values and regret updates can remain on the accelerator without paying for a host round trip each iteration. Pairwise enumeration makes a simple control; blocker marginals and ordered rank sums offer a lower-work alternative. Correctness, arithmetic choice, transport and solve time are separate experiments.

> [Documentation map](../README.md) · [Benchmark identities](../../benchmarks/BASELINES.md). An older CUDA variant, the upstream-based CPU reference, and these independent GPU experiments are separate series.

Run commands from the repository root in PowerShell. The terminal experiments accept only their built-in legal synthetic river fixtures. Cards 0 through 4 form the board. Each hero row returns compatible opponent reach mass, unnormalized showdown value (+1/0/-1), and unnormalized fold value (+1 or -1 per unit of mass). Hero reach does not enter these counterfactual sums. Ranks are synthetic. This stage does not implement a hand evaluator, betting tree or solver EV.

## CPU reference acceptance

```powershell
cmake -S cuda -B target/cuda-cpu -G "MinGW Makefiles" "-DCMAKE_MAKE_PROGRAM=$((Get-Command make).Source)" "-DCMAKE_CXX_COMPILER=$((Get-Command g++).Source)" -DCMAKE_BUILD_TYPE=Release
cmake --build target/cuda-cpu
ctest --test-dir target/cuda-cpu -V
```

CMake 4.3.2, GCC 15.2.0. CTest passed all five fixtures in one test. Full range 1081 x 1081 maximum absolute discrepancy 4.45581973e-05; asymmetric 67 x 131 discrepancy 3.71038914e-06; explicit blockers/ties and both empty-range cases zero. Each of three fields in every row must be within 1e-5 + 1e-6 times compatible mass (absolute tolerance = 1e-5 + 1e-6 * mass). CPU executes the FP32 lane reduction; a separate FP64 scalar oracle compares card IDs directly and totals wins, losses and ties separately.

## CUDA acceptance on a provisioned host

Use an x64 Windows build host with VS 2022 C++ tools and a compatible installed CUDA Toolkit with VS integration and sm_89 support. Run from a Developer PowerShell at the repository root:

```powershell
cmake -S cuda -B target/cuda-device -G "Visual Studio 17 2022" -A x64 -T cuda -DRIVERLINE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build target/cuda-device --config Release
ctest --test-dir target/cuda-device -C Release -V
```

Measured device inventory: RTX 4060 Laptop, 8188 MiB, driver 596.36, compute capability 8.9. No nvcc, cl, nsys or ncu on PATH; no CUDA environment variable or default Windows Toolkit directory found. No CUDA C++ build, agreement, memory or timing result is reported for this target. The driver-only results below use different kernels and do not validate this target.

One 64-thread block reduces each hero row. Work is O(H*V), device arrays need (H+V)*sizeof(Hand) + H*sizeof(Result) bytes, shared scratch is 64*sizeof(Result) per block. For 1081 rows on each side (16-byte Hand and 12-byte Result), device array bytes total 47564. Preflight leaves 64 MiB free as an experimental margin, then checks actual allocations. Device failures exit nonzero. The CPU target above is the explicit fallback. Each nonempty GPU run reports one launch, kernel-only event time and payload bytes copied. These are distinct from measured bus bandwidth or end-to-end solver latency.

## Provenance

The initial pairwise experiment is recorded at `1ca11b3`. It uses locally generated vectors. For that initial commit no third-party implementation was consulted or incorporated, so there are no third-party source files or corresponding source licenses to list. The CUDA target uses the host-provided CUDA runtime. No shared IR or product runtime integration.

## Segmented CPU experiment

Source review before implementation:

* [postflop-solver evaluation.rs, fixed revision 9d1509f](https://github.com/b-inary/postflop-solver/blob/9d1509fe5077d019825f833eed04b16d342dfda1/src/game/evaluation.rs#L40-L145). The fold branch accumulates card marginals and restores overlapping private hands. The no-rake showdown branch walks ordered strengths in opposite directions. We omit its street-specific index tables, sentinels, unsafe indexing and tree payout conventions. [License at revision (AGPL v3)](https://github.com/b-inary/postflop-solver/blob/9d1509fe5077d019825f833eed04b16d342dfda1/LICENSE).
* [GPU-CFR Triton level kernels, fixed revision 4524b72](https://github.com/lbn187/GPU-CFR/blob/4524b727642ffc99055d7c51d9eff11744155c27/gpu_cfr/kernels/triton_fused.py#L64-L89). Forward lanes gather parent reach and strategy per edge and store child reach. Backward lanes accumulate weighted child values atomically into shared parents. Our independent per-hand query needs neither their edge scheduling nor atomics. No Triton, Torch, binary or upstream tables are used. No LICENSE/COPYING file was found in that revision's recursive tree; no reuse permission is assumed.

For a set S of opponent rows, define T as their total reach, A and B as reach containing the hero's first and second cards. The compatible mass is T-A-B+I: each single match is removed once; the identical pair was counted once and removed twice, so its weight I must be restored. Partition S by the opponent's rank relative to the hero: lower L, equal E, greater G. Compatible mass is L+E+G, showdown is L-G, fold is signed mass. A matching pair restores weight only in its own partition, even for synthetic ranks that disagree across ranges.

Each weight band owns an ordered map from rank to three arrays: equal weights, strict prefix, strict suffix. Each array contains one global sum and 52 card sums. Two sweeps build the snapshots. A lower-bound query also handles hero ranks missing from the opponent range. Inputs are board-legal canonical distinct physical pairs, finite nonnegative binary32 reach, and integer ordinal ranks. Zero-weight rows can be omitted. Within one 16-exponent band, sums of at most 1326 weights need at most 24+15+11=50 significant bits, within binary64. Inclusion-exclusion therefore removes large blocked weights before combining bands; combining bands and casting to the public FP32 result can round. The 2^-120 fixture checks three exact outputs without the ordinary absolute tolerance.

Let V and H be range lengths, B the occupied weight bands (at most 18), K the total occupied (band,rank) pairs (K <= V), D=52. Each ordered-map operation costs O(log(2+V)). Building takes O(V log(2+V) + (D+1)K), querying takes O(H + BH log(2+V)). Excluding input, space is O((D+1)K + V + H + B); rank arrays occupy exactly 3*(D+1)*sizeof(double)*K payload bytes, plus map nodes, pair lookup, output and two temporary arrays. On a fixed deck and binary32 domain this is linear space. No H-by-V table. The independent FP64 oracle still enumerates O(HV) pairs for validation.

Reproduce both short CPU checks in PowerShell from the repository root:

```powershell
cmake -S cuda -B cuda/build-audit -G "MinGW Makefiles" "-DCMAKE_MAKE_PROGRAM=$((Get-Command make).Source)" "-DCMAKE_CXX_COMPILER=$((Get-Command g++).Source)" -DCMAKE_BUILD_TYPE=Release
cmake --build cuda/build-audit
ctest --test-dir cuda/build-audit -V
```

Both CTests passed. Segmented FP32 output versus FP64 enumeration: full range max absolute error 1.494959e-05, asymmetric 1.89244747e-06, other fixtures zero. CPU-only result; GPU accuracy and speed unverified.

## Driver-only true-GPU smoke test

Run `python -B cuda/driver_audit.py` from the repository root. No Toolkit, module installation, or packaged binary is required: NVIDIA's driver JIT-loads the original handwritten PTX, dispatches it with the Driver API, waits for the actual device, and reads back and checks output. This code is an isolated one-thread-per-hand pairwise audit. It is **not** a build or validation of device.cu, the segmented CPU algorithm port, a product solver, or a benchmark. Synthetic rank and exactly representable fixed-point fractions are intentional. Windows x64 on RTX 4060 Laptop verified 3,243 comparable fields for 1081 x 1081, 201 for 67 x 131, and 9 for 3 x 0, with exact agreement. The WSL GPU is visible too but the smoke test was not run under WSL. The CUDA C++ compiler still was not found.

[NVIDIA Driver API: Module Management](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html).

## Resident iteration primitive (GPU-first)

`python -B cuda/resident_audit.py` tests a two-action FP32 regret-matching and own-reach-weighted strategy accumulation primitive. Four mutable arrays stay on the device across repeated launches. The audit uses immutable synthetic child values and reach, and checks against an independent binary64 loop, including average strategy mass conservation. On RTX 4060 Laptop, 1081 rows x 128 launches had one 30,268-byte upload and one 17,296-byte final readback (no per-step copies), max absolute output difference 4.806519e-05. Smaller 3 x 1 and 139 x 31 fixtures also passed. This has no game-tree traversal, changing child CFVs, launch graph, device benchmarking, or solver output. It is a primitive verification, not a solver or practical speedup. The fixed six-node experiment below tests these stages together for one update.

### First real-tree integration fixture

`python -B cuda/halfpot_step.py` verifies one complete simultaneous update for the fixed six-node half-pot river fixture (two OOP combos, one IP combo). Device code builds current action probabilities from regret, evaluates unnormalized counterfactual check/bet/fold/call values for both seats and hands, and dispatches the resident update kernel, all on one buffer with no intermediate host copies. Independent host path enumeration matches 21 fields each for three synthetic legal fixtures: baseline AA/QQ-KK, a physical-card blocker, and unequal weights. This is a specialized fixture with externally supplied blocker bits, not a general tree scheduler or a solver benchmark. At this stage, arbitrary frozen tree traversal and export/reopen were future work.
