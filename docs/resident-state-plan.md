# Resident GPU state planning protocol

The independent CLI advertises `resident-state-plan/1`. This is a native CPU
topology and capacity calculation for the resident CUDA layout; it does not
start CUDA, reserve VRAM, solve a game, or report a job as admitted.

```text
riverline-independent resident-state-plan 8h 7d 2c 2000 9000 100 6000 671 451 3300,7500 3300,7500 5000,7500 5000,7500 3300,7500 7500,10000
```

Arguments: three flop cards; pot, effective stack and minimum bet in cbb;
the single ordinary raise fraction in basis points of the pot after matching;
OOP and IP positive-weight, unique flop-compatible physical combo counts;
then opening menus in flop OOP/IP, turn OOP/IP, river OOP/IP order.
The menus use increasing distinct basis-point amounts, with `-` for empty.
The matched-SPR gate and all-in deduplication are the resident tree rules.
Unsafe or unsupported input fails; the command never substitutes another tree.

For the example above, the output reports 2,348,076 expanded public nodes and
8,665,655,152 bytes for compact regret plus average policy FP32 tables. Each
flop-compatible combo contributes on 47 turn cards and 47 × 46 ordered turn
and river pairs, after card blockers. Each reached public betting history gets
its own cells even if its topology is shared. Actual state includes both tables,
not just the policy.

The single JSON response binds the build's source commit and carries
`publicNodes`, `cellsByStreetAndSeat` (OOP then IP), `fp32TableBytes` and
`gpuAdmission:"not-evaluated"`. Actual admission requires a verified worker
to account for scratch, rank and descriptor storage, padding, driver runtime
and reserve, and to independently check device-free memory at job start.

On Windows x64, the optional live read-only hardware probe is
`riverline-independent cuda-memory-probe <ordinal>`. It loads the system CUDA
driver on demand and reports CUDA context free and total bytes, selected device
UUID, driver API version and timestamp. It retains and releases the context and
does not reserve solver buffers. There is no allocation guarantee; the actual
worker still repeats the check in its own context immediately before allocation.

- [NVIDIA Driver API: memory management](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html)
- [NVIDIA Driver API: primary context](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__PRIMARY__CTX.html)

The opt-in `cuda-arena-check <ordinal> <uuid> <reserveBytes> <capBytes>
<bufferBytes...>` diagnostic is distinct from the probe. In a single context,
it checks the matching device and live budget, allocates all requested buffers
using CUDA device allocations, fills every buffer, synchronizes, verifies
first/last byte sentinels, and frees every buffer before reporting. A buffer or
allocation failure produces no successful receipt or fallback. Up to eight
buffers are allowed. The receipt is not a claim of sustained WDDM residency,
a training run, or production GPU admission.

## Windows allocation-only validation

On 2026-12-13, the RTX 4070 SUPER allocated all six explicit buffers from
the published split-seat FP32 ledger simultaneously. The 9,081,754,060-byte
request used the two 4,332,827,576-byte training tables plus the static,
descriptor, map and work buffers. All six were fully filled; first and last
bytes read back correctly, then all device allocations were freed.

| CUDA context memory sample | Bytes |
| --- | ---: |
| Free before allocation | 11,606,687,744 |
| Free while the six buffers were held | 2,012,114,944 |
| Free after release | 11,606,687,744 |
| Explicit budget reserve | 939,524,096 |

The held-context free-memory delta (9,594,572,800 bytes) was larger than the
requested allocation by 512,818,740 bytes. This is a single observation, not
a universal overhead constant; preserve an explicit reserve and recheck after
allocation. The cold diagnostic took 396 ms including startup and shutdown.
Separate negative checks refused a wrong UUID and an insufficient budget
before allocation. No solver iterations, policy write or sustained-residency
measurement was performed.
