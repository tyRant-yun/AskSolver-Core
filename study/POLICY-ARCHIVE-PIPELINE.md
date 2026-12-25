# Lossless policy archive: bounded compression and verification experiment

Scope: the research physical-average policy archive (`policy-lossless-1`), not a new production default and not the separate representative/native GPU archive. One-MiB source chunks, frame layout, manifest fields, compression codec identity and decoded FP32 probabilities are unchanged. Default writer remains one worker, level 1, with no inline roundtrip; default verification remains full independent reconstruction and original policy SHA.

## Why this experiment

The authenticated field conversion from a frozen RLP took ~49.19s for 8.8077 GB → 3.1380 GB; its observed compression/hash span was ~33.56s, source validation/hash ~8.63s, and independent full decode verification ~35.13s. The input was already solved, so none was training. These are the historical single-run field observations, not a prediction of the new pipeline. No field archive is copied or reread by this experiment.

## Controlled writer options

`save_policy(..., workers=1|2|4, level=1|5, queue_bytes=128*MiB, verify_chunks=False)` and `save_rlp_policy(...)` allow explicitly requested bounded chunk encoding:

- One ordered source owner reads physical raw bytes once, verifies each authenticated RLP bank while consumed, updates the aggregate raw SHA, and writes chunk frames in offset order. Workers never own the file, manifest, source identity, or progress counter.
- Workers validate finite nonnegative FP32, apply exactly the existing byte-shuffle ordering, compress Zstd and hash their compressed frame. The shuffle uses a contiguous transpose buffer rather than strided tobytes followed by another copy. The frame is unchanged at the same compression level.
- At most the requested worker count (1/2/4) is pending, not an unbounded work queue. The explicit queue budget estimates raw, shuffle, frame output and validation/codec scratch separately: 16 MiB per level-1 task, 32 MiB per level-5 task; optional inline reconstruction raises these to 20/36 MiB. A request exceeding the budget is refused, never silently widened. This is a reservation for pipeline buffers, **not** a process-wide RSS/commit limit; geometry, interpreter and OS/codec allocations remain separate.
- Failure records the original exception, signals siblings, cancels not-yet-started work and does not publish a partial. An active codec call must return before the thread can join; work is bounded by a one-MiB frame, not asynchronous thread termination.
- Existing serial wall fields retain semantics when workers=1. Parallel numeric validation/compression/inline decode are summed task spans, not elapsed wall; the actual pipeline elapsed and ordered writer wait are separate. The compression task also exposes shuffle/Zstd/frame-SHA subspans, and independent decode exposes compressed SHA/Zstd/unshuffle/finite-check subspans plus ordered source-hash wall.

## Three distinct verification claims

1. **Full independent decode**, `PolicyStudy.verify(check=None, workers=1|2|4)` (default): authenticate manifest, every compressed chunk SHA, decode each exact frame, validate finite nonnegative values, reconstruct original-policy SHA in offset order. The optional bounded workers parallelize the per-chunk checks/decode; measured worker task times may overlap. This remains the import/audit and field-equivalence gate. It never generates EV.
2. **Compressed byte integrity only**, `PolicyStudy.verify_compressed(check=None)`: reread the authenticated manifest and every compressed chunk SHA, validate that the same open file identity/size persists. Its structured receipt explicitly says `decodedPolicyVerified: false` and exposes a **declared** raw policy digest, not proof of the decoded one. A different valid manifest can claim an incorrect source SHA while all compressed frames match; the negative test proves that compressed verification alone is not sufficient for imports or unknown archives. No implicit fallback to this method.
3. **Fresh authenticated write with inline exact roundtrip**, optional `verify_chunks=True`: each worker reconstructs its just-compressed chunk and compares exact uint32 words with that same immutable source chunk before any ordered write; this proves finite policy bits (including signed zero and tiny positive support) through the actual codec. Aggregate source SHA still proves the ordered input. The authenticated live writer receipt separately says `inlineRoundtripVerified: true` and identifies the exact manifest, full policy digest, bytes and encoded chunk count; later compressed-byte verification of the just-published artifact can establish the durable bytes match those already proven chunks. This is a **different combined trust path**, not an independently decoded on-disk audit. It is only a candidate for fresh writes if Product binds the trusted worker's actual receipt to the exact same output file identity/manifest and verifies every compressed frame, before registering; never authorize an arbitrary external receipt or a previously imported archive from this alone.

The encoded bytes and inline evidence are separate from persisted format. No change to a production trust gate is made here. No verification cost was moved to the first strategy or silently omitted: full independent decode still defaults, and inline exact verification is paid and timed inside the writer when requested. A byte-only report cannot substitute for the previous field full-decode pass.

## Reproducible acceptance

`python -B -m unittest -v study.test_policy_archive_pipeline study.test_policy_archive`

- Legacy shuffle/compression bytes equal, same-level one/four-worker and inline archive SHA identical, full parallel verifying exact physical policy and lazy strategy read unchanged.
- Compressed-only vs full identity negative: valid checksum/manifest with wrong declared original SHA passes **only byte integrity**; full reconstruction rejects it.
- Actual compressed byte corruption rejected by both, inline encoder fault rejected before publication, cancellation and queue limit prevent output; the existing real public GPU RLP bank authentication and strategy-path oracle remain passing.

Paired synthetic benchmark command (fresh output directory, no native solve):

`python -B -m study.bench_policy_archive_pipeline <fresh-output-folder>`

The generator uses public 87,967-node geometry with seeded 64/96 ranges, mixed random positive accumulators, zeros and tiny support; the same raw bytes are used for all cases. Each case is a fresh process, exact prior commit 05ba540 writer vs candidate, level1/5, workers1/2/4 and inline 2/4. Report archive bytes, source/archive SHA, wall and process CPU, actual queue occupancy/estimated buffer memory, measured fresh process RSS/private commit, independent full decode and compressed-byte-only time. Assert equal archive SHA at the same level, and independent decoded policy hash for every case. One case per configuration is only a smoke measurement; do not extrapolate to the customer's wide RLP or make a default choice without a repeated representative benchmark.

## Observed public paired sample

Windows, Python 3.14 stdlib/system Zstd, 20,163,072 source bytes, same synthetic 64/96 ranges and original policy SHA for every case. One observed sample per case; all same-level archive SHA values were identical. Legacy rows use the old 05ba540 writer; all checksum and full verify measurements use the candidate reader (legacy output with the same serial verifier supplies a controlled comparison). Later added per-component timings are available in the runner; the observations below predate those extra counters.

| Writer | Output bytes | Save ms | Full verify ms | Byte-only verify ms | OS peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| 05ba540 L1 | 12,868,137 | 76.9 | 62.0 | 8.0 | 45.5 |
| L1 1 worker | 12,868,137 | 72.7 | 62.3 | 7.5 | 45.2 |
| L1 2 workers | 12,868,137 | 49.9 | 34.9 | 8.9 | 48.4 |
| L1 4 workers | 12,868,137 | 38.9 | 24.1 | 7.0 | 52.4 |
| 05ba540 L5 | 12,819,327 | 107.6 | 61.8 | 8.0 | 48.4 |
| L5 1 worker | 12,819,327 | 107.1 | 61.2 | 8.0 | 46.3 |
| L5 2 workers | 12,819,327 | 68.8 | 34.8 | 8.5 | 52.5 |
| L5 4 workers | 12,819,327 | 50.9 | 44.2 | 7.1 | 62.7 |
| L1 2 workers + inline | 12,868,137 | 73.4 | 35.0 | 6.9 | 50.0 |
| L1 4 workers + inline | 12,868,137 | 51.4 | 22.4 | 7.2 | 56.5 |

L1 four-worker save wall was approximately half the original writer's wall in this small sample; strict parallel full verification 62.3→24.1ms compared with the same candidate serial verifier. Four-worker queue admission reserved 64 MiB for L1; the fresh process RSS observed only ~7.2 MiB above its candidate serial baseline. Private commit 805.1→814.7 MiB; that includes interpreter/NumPy baseline, not only archive buffers. L5 saved just 48,810 bytes (~0.38% of L1 output) and was slower. Inline four-worker writer plus compressed-byte verification was ~58.6ms compared to ~63.0ms for four-worker normal writer plus independent full verification; different guarantees, one tiny observation. The independent full mode remains the safer default; this experiment does **not** justify changing the default trust boundary merely to save ~4.4ms here.

Recommend further repeated representative frozen-policy evidence with 2/4 workers, realistic source entropy, real admission headroom, unchanged imported-file full verification and an explicit CPU budget/worker switch. Do not extrapolate these millisecond measurements to the 8.8GB field source or claim its new archive speed. The raw benchmark report is local `1225-policy-archive-pipeline-bench/comparison.json`.
