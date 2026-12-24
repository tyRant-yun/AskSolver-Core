# CPU Full save instrumentation (P0 candidate)

Status: instrumentation only. Scratch reuse, copy reduction and performance claims are deferred. The paired wide-range frozen writer experiment showed no clear end-to-end speedup or peak memory gain, despite local shuffle improvement.

## Scope and invariant

`study.compact.save_full` is the CPU flop-start Full fast path when the independent audit is off. It still consumes exactly the frozen physical FP32 spool; the same native FP64 evaluator, geometry, hand ordering, packing level, compressed frame order, SHA-256, format, write bounds, flush, fsync and atomic publication remain. The receipt alone adds `saveTimings`; persisted archive metadata and block layout do not include timings.

The CPU level-5 encoder retains its original contiguous transpose and explicit bytes conversion. The direct GPU level-1 path still takes the original buffer. Capacity bounds and compression input types are unchanged.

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

Run `python -B -m unittest study.test_cpu_save_spans -v` to verify original CPU/direct GPU frame bytes, unchanged queue order and reduction, and unchanged manifest/footer and fsync. These small tests do not prove real archive performance. The product reports optional timing fields only if present in the authenticated archive creation receipt. Use immutable policy input and paired writer tests before claiming speed gains.

Core review: `study/parallel_full.py::_pack_river`, `Encoder.evaluate`, `write_groups`; `study/compact.py::save_full`; `study/capacity.py::Sink.finish`; `study/test_cpu_save_spans.py`.

