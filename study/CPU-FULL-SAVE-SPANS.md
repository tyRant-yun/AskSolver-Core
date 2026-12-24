# CPU Full save instrumentation and copy reduction (P0 candidate)

Status: local, unintegrated worktree based on Core `6960558`. No CPU/GPU solving, full study archive validation or performance benchmark was run. This is not a measured speedup.

## Scope and invariant

`study.compact.save_full` is the CPU flop-start Full fast path when the independent audit is off. It still consumes exactly the frozen physical FP32 spool; the same native FP64 evaluator, geometry, hand ordering, packing level, compressed frame order, SHA-256, format, write bounds, flush, fsync and atomic publication remain. The receipt alone adds `saveTimings`; persisted archive metadata and block layout do not include timings.

The new buffer path removes the second river-plane copy: `policy[start:end].view("u1").reshape(-1,4).T.copy()` creates the contiguous shuffled byte order. Passing that same buffer to the synchronous codec preserves its byte sequence and level 5; calling `tobytes()` first makes another full Python bytes object. The direct GPU path already provides a contiguous buffer at level 1. Independent GPU/RLP callers continue their old invocation; their measurements and mode are unchanged. ctypes libzstd can still copy internally; no claim is made about full backend-level zero-copy. Keep existing conservative capacity bound unchanged.

For a wide tree, one less Python bytes materialization per river block is a clear work reduction; real latency and peak RAM impact are not known.

## Time spans

All reported fields are elapsed seconds with monotonic clocks. A `*_task_s` is the sum of **individual task wall-clock elapsed spans** over groups, which may overlap among concurrent workers. It is not process CPU time or a decomposition that sums to writer wall time.

| Receipt field | Span |
| --- | --- |
| geometry_prepare_wall_s | reconstruct template, validate topology, build maps |
| spool_read_wall_s, spool_sha256_wall_s | synchronous reads and source digest updates; include root and group reads |
| group_encoder_prepare_wall_s | shared encoder geometry initialization |
| group_setup_task_s | per-group buffers and argument preparation |
| group_native_eval_task_s | native evaluator, including physical policy/EV/EQ/BR production |
| group_finite_check_task_s | finite result guard |
| group_front_pack_task_s | turn display planes shuffle and compression combined |
| group_shuffle_task_s, group_river_pack_task_s | separate river-plane contiguous copy and encoding |
| group_hash_task_s | block hashing |
| group_wait_wall_s | consumer waits for next ordered future, not overall queue latency |
| group_reduce_wall_s, group_write_wall_s | deterministic sum reduction and synchronous sink block writes plus index bookkeeping |
| group_pipeline_wall_s | entire ordered concurrent group pipeline; includes spool reads, concurrent tasks and write/wait, so do not add them |
| root_quality_pack_wall_s | final root quality replay and front compression |
| root_write_hash_wall_s | root block write, index bookkeeping and hash |
| manifest_encode_hash_wall_s, manifest_write_wall_s | manifest serialization/hash then write/footer |
| flush_wall_s, fsync_wall_s | file flush and fsync syscall in existing order |
| publication_wall_s | final context exit after publishing callback, including close/quota recheck and atomic publication |

`seconds` remains the entire save invocation wall time. Other uninstrumented work and scheduling overhead need not be zero; these spans are not a closed sum. All timing collection is optional in shared helpers; only the CPU fast path requests it.

## Verification and handoff

Run only `python -B -m unittest study.test_cpu_save_spans -v` during current no-real-computation restriction. Three synthetic tests passed on Python 3.14.3 stdlib zstd; the same three passed against the existing v0.3.4 packaged zstandard 0.25.0/NumPy 2.4.4. They compare frame bytes after identical byte shuffle, test ordering/reduction through mocked worker tasks, and test unchanged manifest/footer bytes and fsync call with a synthetic in-memory sink. They do not execute a hand evaluator or validate a real archive.

When real testing is authorized, compare original vs candidate from the **same immutable already-frozen policy**: archive SHA and byte-for-byte equality (same codec/version), root receipt/EV/BR, complete independent verification and random readback, time spans and peak memory. No need to retrain for this isolated experiment. Validate on wide SRP and 3bet and both narrow/wide banks. Only claim speedup after measuring.

Product integration after Core authorization: update the source pin and distribution, then extend the #133 bridge's local diagnostic allowlist to expose the known `saveTimings` keys, preserving missing fields as unknown and documenting overlapping task spans. The current published product does not surface these new subspans. Keep Core PR gated until real computation is authorized because existing Core PR CI executes solver correctness. No Core PR opened in this slice.

Core review: `study/parallel_full.py::_pack_river`, `Encoder.evaluate`, `write_groups`; `study/compact.py::save_full`; `study/capacity.py::Sink.finish`; `study/test_cpu_save_spans.py`.


## Bounded CPU shuffle workspace

On the compact CPU flop Full fast path, each active group reuses one private scratch array sized for its largest river policy block. Byte-plane order and compression settings are unchanged. Compressing each slice is synchronous and returns an independently owned frame; no result is allowed to alias the mutable workspace. This replaces 48 per-block ndarray **data buffer** allocations with one per group (small views still exist). The original reordered trunk input is also released before the group pipeline. These are mechanical allocation reductions, not measured speedups or a reason to change the memory admission bound. GPU direct, external RLP, precision and audits are unchanged.
