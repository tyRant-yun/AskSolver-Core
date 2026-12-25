# Shared CPU S3 save: bounded abort and memory admission

Scope: shared Compact/Standard (including current-street and explicit audit) S3 archive path after native training; no policy/tree/witness or persisted format changes. Full flop fast writer has a separate queue and native encoder; this slice does not retrofit that queue.

## Failure boundaries

The ordered writer previously waited on all submitted encoders inside `ThreadPoolExecutor.__exit__` after a worker or writer failed. The external user-cancel callback alone did not stop siblings on internal error. An out-of-order encoder failure could also wait behind an expensive earlier encoder.

`SaveAbort` records the first exception under a lock, then sets a cooperative internal event. The writer and encoder tasks check the combined user/internal cancellation fence; the pinned CPU raw producer receives it too. Before executor shutdown, the owner cancels queued futures and sends an internal stop to running tasks. Native evaluator/replay poll the existing cancellable ABI; Python codec loops check between river packets. The first actual exception and available task timing are preserved, even if the controller first observes a sibling's `InterruptedError`. A genuine external user cancellation remains cancellation. No partial can be published and the sink/lease are removed through the existing transaction. There is no claim of asynchronous thread termination: an already-entered non-interruptible compression or OS write must return; the contract bounds work by the next cooperative check, not a hard wall-clock deadline.

The private spool's initial `fstat` (device, inode, bytes, mtime) is compared to both the open handle and its path before/after consuming and hashing. This detects normal replacement/mutation/handle mismatches; it is not an adversarial local security sandbox. Existing content SHA and witness are unchanged.

## Actual lifetime reduction and admission

The native raw input bank is a separate ndarray from its dense output planes. The producer now drops the physical raw bank **before** yielding dense output to the encoder. Current-street conversion drops its raw buffer as soon as the dense policy has been populated. The initial raw trunk copy is freed once the independently dense top is formed. A weakref test proves the native group raw buffer is gone at the generator suspension point while the required root policy remains available.

Define:

- `V = 8 × nodes_per_group × (W_OOP + W_IP)` bytes for FP32 EV/EQ;
- `P = 4 × dense_group_action_cells` bytes for one policy/action plane;
- `B = V + 2P` and physical raw `R ≤ P`;
- `T` equivalent trunk bytes, `F` number of frontier entries, `W = W_OOP + W_IP`.

The previous serial estimate was effectively two dense banks plus geometry/scorer/queue reserves. `shared_save_buffers` explicitly adds layout int32 action-slot maps including construction scratch, frontier/entry reach vectors, native recurrence depth/branch scratch, retained encoded policy codes, and codec scratch for the largest board section. The raw stage's active bank is `B+R`; the subsequent quantized replay keeps original dense planes and copied strategy plus decoded V/P = `2B`. No raw input remains during that replay. Policy code allocation bounds and residual temporary arrays (indexed planes, float deltas, int64 positions and packed corrections) are reserved separately; only one river is encoded at a time in serial. The root packing temporary peak and group peak do not happen simultaneously, so use their **maximum**, never add all phase maxima. Reader reopening independently reserves root decompression and existing cache bytes; save phase rechecks it as well as encode/audit. The old serial reserve remains a lower floor. Optional parallel admission preserves the old shared/per-task floors and adds distinct raw producer, private packet/reduction and native task reserves. If preflight headroom evaporates, existing one-worker fallback still requires the corrected serial bound and logs the reduced width; insufficient required memory fails rather than silently changing strategy or dropping streets.

This is a conservative estimate from public geometry, not a hard RSS/commit allocator proof. NumPy, zstd and native allocator behavior still has fixed safety reserves. Further work for very wide banks should obtain component-specific high-water telemetry and bounded within-bank scheduling, not force two full-bank workers. The Full-specific fast path is not broadened by this change.

### Analytical capacity comparison, no training

Same public 87,967-node fixture and synthetic RAM budget 10^10 bytes, one/two requested threads. Values are admission MiB, **not actual allocated RSS**.

| Hands | Serial old → new | Two requested old → new |
|---|---:|---:|
| 3 / 5 | 140.87 → 140.87 | 140.87 → 140.87 (1 worker) |
| 16 / 24 | 143.66 → 143.66 | 143.66 → 143.66 (1 worker) |
| 64 / 96 | 154.17 → 154.17 | 326.03 → 327.47 (2 workers) |
| 256 / 384 | 196.18 → 196.18 | 499.63 → 505.41 (2 workers) |

Actual wide user tree admission may differ; it was not regenerated, solved, copied, or measured. These comparisons only establish that explicit buffers do not arbitrarily double the old serial reserve and do not loosen two-worker admission.

## Acceptance gates

`python -B -m unittest -v study.test_cpu_save_robustness study.test_compact.Contract study.s3_checks.Study3.test_private_cpu_spool_hashes_consumed_bytes_and_preserves_old_wire study.s3_checks.Study3.test_projected_parallel_standard_and_compact_are_wire_exact` — first/later task fault, disk fault, real cancellation, original exception preservation and cleanup, raw lifetime, handle identity, admission boundaries, deterministic one/two-worker wire bytes, root/semantic verification and frozen policy digest.

`COMPACT_STUDY_EXE=<pinned worker> python -B -m unittest -v study.test_compact.Delivery.test_current_streets study.test_cpu_save_spans` — tiny real turn/river all modes and existing Full save span/byte compatibility. No GPU/large-tree training. Full signed Product pin remains a separate integration gate.
