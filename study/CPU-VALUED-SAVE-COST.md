# CPU valued S3 save: real work versus storing policy

## Observed production cost, no repeated solve

Core d3d7830 (the 0.3.8 CPU pin) and a121a38 are identical in these save sources before this patch. The user's already-running Compact U16 job had 576/705 combos, 8,026,974 public nodes, 20 training threads and 132 completed rounds. Only read-only resource and terminal timing fields were observed; no range, hand, private strategy, or actual archive bytes read and no new training.

The physical packed strategy has 4,508,745,948 slots, 9,017,491,896 bytes (8.398 GiB), decoded logical FP32 16.796 GiB. It produced a real 2,188,300,464-byte S3 Compact archive (2.038 GiB; advisory preflight estimated 4.368 GiB).

Native train 200.817s (step 174.848s, checks 25.966s), freeze 5.751s; these timers overlap with some other native timing keys. Post-train elapsed 706.859s. Actual separate save_total_wall 688.357s; save-progress reached 50/50. The following are selected terminal metrics, not an additive ledger where one timer includes another.

| Metric | seconds | Scope |
|---|---:|---|
| source_wait_wall |117.111|includes next raw source bank reading/evaluation |
| spool_bank_read |20.439|subset; packed read/decode/hash; not raw disk throughput |
| raw_eval |89.681|subset; original FP64 evaluator output to FP32 planes |
| bank_validate |14.394|finite plane / invalid strategy checks |
| front_pack |2.032|front strategy/value/action packing |
| river_policy_codec |188.334|quantization and entropy encoding |
| decoded_replay |82.261|fixed quantized strategy replay |
| river_residual |240.419|original vs decoded correction construction |
| river_compress |17.136|river packet compression |
| block_index_hash |2.206|dedup/hash/index |
| file_write |0.751|actual writer call time, OS cache may hide disk transfer |
| fsync |0.035|observed sync timing, not physical SSD benchmark |
| root_check |0.061|decoded root EV consistency |
| optional_verify |0.314|fresh root/profile/identity readback, not independent audit |
| fresh_root_summary |0.002|subset |
| catalog_publish |1.254|product registration |

Residual + policy codec 428.753s = 62.3% of save wall; both original evaluation and decoded replay together 171.942s = 25%. User's "writing" is mostly mathematics and encoding, not slow file write calls. The current receipt/telemetry does not separately measure physical disk throughput. Durable freeze write + one source capture read + one writer source read + output = ~27.23 GiB logical file bytes; this is not a measured physical transfer volume.

Template count 163,854 and N=39+49*163,815. Each dense bank has V=1,678,776,120 bytes of FP32 EV/EQ and P=400,353,492 bytes per policy or actionEV plane, B=V+2P=2,479,483,104 bytes (2.309 GiB). 49 raw evaluated banks generate 113.15 GiB logically in memory. Decoded replay allocation V+P over the groups is ~94.88 GiB (upper extent; projection skips turn outputs). Do not confuse this memory traffic with disk bytes. The actual save encoder is single worker. Serial reserve 7.059 GiB, conservative parallel reservation 18.547 GiB **per** group, almost exactly 8 dense banks + fixed scratch. Two groups alone require over 37 GiB before shared reserve; current production cannot fit that even if training memory has gone. The observed single Python process peak WS was 5.419 GiB; private memory sampled once was 3.943 GiB. These are not a peak private-commit proof for two group workers. No budget multiplier should be lowered merely to admit a second worker. At save time actual room 12,700,549,120 B and planned width one, without fallback.

## First principles / actual archive contracts

Native CFR training yields a frozen average strategy with game definition, starting weights, action tree and physical mapping. Save only these and reason about reach and fixed-policy EV/EQ later: full-tree values are derived, not mathematically necessary to persist the solution.

* Freeze native output: uint16 packed file. CPU durable seal consumes the source in order with raw/logical hashes, stores independent source receipt so save failure can resume without retraining. On save, PackedPhysicalPolicy binds prior raw/logical identities and must actually consume/verify every word before publishing. No separate third pre-scan in the normal valued route. Across capture+save the logical source read is 16.796 GiB and raw+promoted hash inputs total 50.389 GiB. These scans serve source recovery and integrity; changing them requires equivalent native capture proof, not skipping validation.
* stream_eval.evaluate runs raw fixed-policy evaluator (C++ FP64 recurrence, dense FP32 EV, EQ, strategy and actionEV output). Earlier patch already released physical raw before bank yield.
* archive._encode builds the original front, then encodes positive simplex river probabilities per river and retains codes. Replay.run on decoded/quantized policy produces necessary river correction reference. Earlier projection patch already avoided unnecessary turn display writes and large root summary; continuation and fixed policy computation remain. The original and decoded values then feed corrections, compressed residuals, ordered hash/index/dedup/commit. No new CFR in these stages.
* Compact physical-2: precomputed front, compressed river positive-simplex/2 + residual with EV/action EV maximum .001 bb, EQ .0001 fraction; positive strategy support protected. Standard physical-3 uses finer corrections (.0005 bb/.00001). Current Full (physical) stores lossless FP32 river strategy and front values, **not** a raw dump of every river EV/EQ; lossless fixed-policy river replay reconstructs values, dedicated writer avoids quantized residual but still needs front continuation. Readback and scope semantics differ; no all-street actions/ranges may be silently changed.
* Policy-lossless-1: distinct existing flop-only profile, chunked logical FP32 strategy (1MiB, Zstd1), source/hash/index/root policy readback, initial strategy and reach usable, EV/EQ explicitly null until fixed-policy query on demand. Can defer all large valued replay cost; UX may later incur memory/timeout or latency and storage size may be larger. Product 0.3.8 exposes it as strategy-first/EV-EQ as needed. Cannot silently redefine Compact or report lazy as valued. Potential packed uint16 direct-chunk future profile needs separate versioned reader/source exactness.
* Root and publication: only publish complete, authenticated profile/source, index/checksum and root semantic readback. The fresh default user path is writer/index + root readback and indexed-on-access, audit=false. Independent full byte scan / FP64 whole-tree numeric audit are separate explicit or trust-boundary requirements. Preserve failed/cancelled frozen source for recovery and tear down incomplete output. Deleting checksums or skipping source hash in the name of speed is not optimization.

## Low-risk first patch, reproducible contrast

The candidate preserves every S3 bit on controlled test geometry. A unique CPU producer allocated policy bank is now explicitly transferred to the non-audited flop Compact/Standard encoder instead of copied. Externally owned, audited, noncontiguous/read-only arrays still copy; generic default is unchanged. Root policy remains independently owned. The writer still orders reductions, blocks, hashes and publication. numpy corrections recycles scratch for subtract/divide/rint and error and builds monotonic distance without concat, preserving original operation/rounding and encoded integer data. Measured counters expose logical source/dense output bytes, exact packet write extent, owned/copy count/bytes/time, not physical disk traffic.

Same existing public test_compact.FRAME topology 87,967 nodes, synthetic deterministic 256/384 combo selections and policy generator (seed1225, values 0..4 including zeros). One 80,652,288 byte policy.f32 fixture SHA256 746a223f2bb7132a73781e48ead9d76987d6bea140fee1c42fafd11a36028328 used for all A/B saves; no training or private data. Native builds prewarmed outside timing; interleaved 3 base/candidate runs per mode. Peak process commit was measured by Windows GetProcessMemoryInfo PeakPagefileUsage. Shared host/caches are noise; no generalization to a huge tree.

| mode | baseline serial median | candidate serial median | residual baseline/candidate median | exact archive |
|---|---:|---:|---:|---|
| Compact |3.36586s|3.19576s|.55062/.44459s|10,557,825 bytes; 0c85c9ec415e3428e11fc5276ad23d25e2cfcbd3031838a60cb0885b8eb625ec|
| Standard |3.32024s|3.24664s|.50206/.43203s|19,330,136 bytes; bd408e57df9d09ec87a47ba6d8466d969676a7e2b889a44155f8845572246f14|

Candidate two-worker outputs matched those same bytes and SHA, Compact 1.803s, Standard 1.967s; tested actual reader byte and semantic readback on both. Candidate peak commit was only ~1–2 MiB lower on this small fixture; this does not support reducing production admission. First patch ~5.1% Compact total / 19.3% residual, ~2.2% Standard total / 13.9% residual. The 700s problem is not solved.

## Future work and acceptance

1. Use intent-driven strategy-first for very wide solves when user values fast first strategy/reach over immediate all-node EV/EQ. Measure both time to archive and first/second fixed-policy value query, storage and memory; do not conflate preserved strategy quality with immediate derived data coverage.
2. Add bounded native correction kernel and provably exact policy codec fast cases; retain integer wire format, exact rounding, positive support, ordered adaptive arithmetic coder context, precision thresholds and cancellation. Require differential oracle (zeros/strided/nonzero/ties/overflow) and frozen A/B byte equality. Test mixed/near pure cases. Reject any uncertain speed or semantic change.
3. Within-bank value streaming: obtain turn frontier/ordered chance contributions once, evaluate small 1–4 river slices raw and quantized, produce local residual packets, preserve both original and decoded continuation reductions and original front values. Do not naively call existing Layout(river) 48 times, each repeating turn prefix/reach or summing in different FP64 order. This requires a separate evaluator design and measured proof before implementation.
4. Only after measured and proven live-buffer reduction, sample free RAM+commit again after training, enforce byte-bounded queue/backpressure and safe 1→2+ admission based on actual new capacity. Current reservation must not be loosened blindly. No silent tree/pruning/precision reductions.
5. Representative public frozen small/medium A/B and exact write/read byte or declared semantic proof, all profiles, support/fold/call/blocker-sensitive EV/EQ, root identity, independent byte verification, failure/cancel/source tamper, partial cleanup and no lost durable source. Measure per-component times, whole wall, peak private commit, actual bytes and query-first latency, avoiding double-counting. Only after low-cost proof and separate authorization, reuse a representative frozen wide source. Never rerun user training merely to benchmark save.

Review code: study/candidate.py capacity/shared_save_buffers/refresh/serial_if_headroom_changed, cpu_frozen.py and frozen_policy.py source capture, compact.py source/save_shared/save_full, stream_eval.py/.cpp and replay.py evaluator, archive.py _encode/save_banks, codec.py corrections/policy/pack, storage_target.py, policy_archive.py, physical.py. Product desktop/compact-entry.py, runtime/engines/compact-trial.ts, storage-selection.ts and archive-query/archive-source explain real runtime/UX/timing and optional lazy values.

## Native codec follow-up — evidence, not a speculative rewrite

The bounded residual C++ two-pass prototypes were rejected and removed. Using the same 80.65MB synthetic source and Windows MinGW compiler flags without fast-math/FMA, a libm nearbyint-per-cell prototype passed deterministic and boundary byte/decoded equality (NaN/Inf, ties, signed zero, int32 limit, strided fallback), but Compact wall median was 9.763s and residual median 7.096s versus the first patch 3.196/.445s. Likely scalar libm overhead, not a new measurement of its inner CPU instructions. An IEEE binary32 ties-to-even fast-round version also passed edge tests but measured 3.738s/.904s; still slower than the vectorized NumPy implementation. Neither native residual kernel remains in the candidate.

The retained C++ policy shortcut skips q normalization and square roots for uniform rows because the original range coder consumes no q in that branch. It also normalizes a finite positive exactly-one-nonzero row to the mathematically identical unit vector, preserving the previously encoded q zeros and main action; near-pure rows must remain on the original path, including tiny positive support. The reader and entropy state/order do not change.

Independent microbenchmark, one unchanged public flop and 256/384 combo samples, 1024 synthetic decision rows (983,040 slots), six warmed runs per case, median milliseconds:

| Mode | Case | Before | After |
|---|---|---:|---:|
| Compact-v2 | uniform |3.358|1.693|
| Compact-v2 | pure |12.513|10.423|
| Compact-v2 | near-pure |16.895|16.479|
| Compact-v2 | mixed |35.705|33.058|
| Standard | uniform |3.953|1.769|
| Standard | pure |26.347|24.482|
| Standard | near-pure |25.235|24.196|
| Standard | mixed |51.511|52.099|

All eight full encoded buffers plus post-quantization FP32 bytes have identical SHA256 to the original codec; pinned golden vectors in test_policy_shortcut.py. The mixed Standard 1.1% increase is within small-run variation and no broad speed claim is made. A quantize-only run on the same frozen Medium Compact fixture measured 3.058s and codec phase .623s (first patch median .663s). Final paired serial runs were Compact 3.638s and Standard 3.532s on the shared host. This last pair was slower than the early first-patch medians, illustrating cache/load variation: the microbenchmark demonstrates fewer operations for selected rows, not a statistically established extra end-to-end speedup. Both final archives are still byte-for-byte identical to baseline. Negative native experiments were not kept as an execution branch.

Do not use these small numeric changes to declare the 688s valued archive solved. The biggest next research boundary is exact within-bank value/residual streaming (or reducing required initial value coverage), supported by actual wide-shape lifetime accounting and first-value UX benchmark. The original 8-bank admission multiplier stays unchanged.
