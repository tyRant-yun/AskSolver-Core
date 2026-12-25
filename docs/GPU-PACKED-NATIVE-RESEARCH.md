# GPU native packed average: opt-in research prototype

**Not a supported Product archive or default worker mode.** New standalone format `research-gpu-packed-native/1`, deliberately separate from `policy-lossless-1` (physical FP32) and legacy RLP/S3. The latter retain their existing wire bytes and semantics. No production worker, Product staging or release pin has been changed. This research branch must not be merged to a release merely because the small host tests pass.

## What actually runs

`cuda/worker/packed_native.py::write` accepts the existing live `Game`/physical `Tree`/resident training layout and an owner-thread `pull(bank, words)` callback (real future implementation: `solver.e.pull(solver.avg[bank], words)`). It writes the FP32 flop average and raw packed turn/river representative average words exactly once each; no regret, no physical float32 expansion, no intermediate RLP, no host EV/EQ/action-EV replay. A 1 MiB maximum chunk size, at most 16,384 chunks, exact planned archive bytes, per-chunk SHA-256, canonical manifest SHA, `fsync`, sibling partial, exclusive atomic publication and no overwrite form an independent format boundary. The writer decodes only one validation chunk at a time to check every actual code is finite/nonnegative and within the old round-dependent average bound; untouched packed padding is still hashed. Cancellation is cooperative before pull, each chunk and commit; a callback/D2H operation itself must return before cancellation completes. Errors/cancel leave no final archive or private partial. The trusted owner must keep the native policy alive until this freeze commits; this file has no persisted trainer/regrets/resume state.

The producer authenticates exact input bytes, algorithm, source build, round, public nodes and hand counts. Mapping descriptor uses the existing exact suit rules, deterministic code source SHA and SHA over physical decision slots, turn orbit representative/cards/permutation, both player's inverse maps, river/private-hand sharing map offsets/pitches and code counts. Preflight may compute `mapping_digest` once from its trusted layout and supply `expected_mapping_sha256` to the writer, which fails on any intervening change before pulling. Without that witness this research implementation reconstructs a second layout to confirm it, which is acceptable only on small fixtures; real admission must account for/eliminate that reconstruction. Decoder `_rebuild` regenerates the layout from the pinned game + recorded profile and rechecks detailed mapping SHA and geometry. Source implementation pin intentionally rejects changed algorithms; compatibility needs an explicit migration/version contract, not disabling verification.

`NativePolicy.query` uses the existing physical query path and reach engine (`reader.query` only adds an optional strategy callback; old callers and physical reading default unchanged). For a physical decision, it finds representative turn bank and source river ordinal, corresponding same-seat/board slot, maps the actual physical hand to that representative's compact lane, independently checks blocker masks and complete live pitch, then decodes just the action row from authenticated chunks. `raw_decision` preserves exact decoded FP32 accumulators per physical hand and blocked `None`; `decision` exposes the action-major dense FP32 adapter boundary with blocked zero padding, matching the interface needed by policy-only Study consumers. `strategy` has the same FP64/`fsum` normalization and all-zero uniform rule as RLP. The reader does not write/cache dense whole banks: 4 MiB maximum raw chunk cache, local bytes/chunk counters, held read-only Windows handle and source identity fence. Full geometry/maps are still reconstructed at open (not free); future native policy-only integration should use map sharing/memoization and a vectorized batched row adapter for expensive fixed-policy EV, never call Python per decision in a whole-tree numeric hot loop.

A pin plus authenticated chunks requested for a path is **not** a whole-file audit. `verify_all` separately authenticates and validates each chunk; an unrequested corrupt chunk causes failure there even though an earlier root query could succeed. Distinguish bytes verified, strategy ready, semantic value calculations pending, full verification and independent solver quality. This prototype has no EV/BR/NodeLock or managed Study identity. `policy-lossless-1` can later share `decision` adapter and lazy metrics logic, but must have a new encoding/profile/source identity and explicit product support, not pretend packed words are physical FP32.

## Evidence: controlled synthetic policy only

Existing `test_resident_layout.fixture` (137,849 public nodes, 3/4 combos); exact equal-weight club/diamond shared range and a negative-control asymmetry changed by 1e-8. Use deterministic codebook (zero, near-zero, multiple positive masses), 64 nominal rounds, fake pull returns bytes from host memory. The old physical exporter additionally ran against the existing prebuilt Windows `expand_average` / `valid_bank` DLL with no recompilation. Compare physical raw FP32 **bit patterns** and strategies for the root and multiple turn/river decisions on every one of 49 physical turns; compare physical query/reach/action order and blocked rows across real turn/river navigation including `3c,4d` / `3d,4c` and `Ac,Ad` / `Ad,Ac`. No positive support lost. Test corrupted root and untouched last chunk, wrong manifest/geometry/map/implementation/length, wrong native negative code, mismatched preflight mapping, explicit bound, cancel, and existing destination. Test fallback also uses the original scatter-map construction with a separate NumPy decoder if the native DLL is unavailable. No actual solver or GPU is run.

Single local host-only samples, 1 MiB default chunks, actual filesystem flush; old raw output includes no trailer and new archive includes trailer so byte comparison is slightly conservative. Fake readback bytes are counts, **not measured PCIe transfer time**. Times are not a production speed claim.

| | symmetric E6M9 + exact mappings | asymmetry negative control (E6M9, no symmetry) |
|---|---:|---:|
| physical avg payload | 1,434,780 B | 1,434,780 B |
| old physical export pull count incl. flop | 50 | 50 |
| old physical export pull bytes | 579,880 B | 717,552 B |
| native packed avg payload / new pull bytes | 390,200 B | 717,552 B |
| native pull count incl. flop | 37 | 50 |
| finished research file | 397,064 B | 726,169 B |
| new file vs old physical payload | 72.33% smaller | 49.39% smaller |
| first query chunk bytes (flop root) | 152 B | 152 B |
| root then first turn query total chunk bytes | 15,416 B | 15,416 B |
| example writer wall | 0.0104 s | 0.0067 s |
| old exporter wall (no old fsync/manifest) | 0.1031 s | 0.0035 s |

The unequal wall boundaries, tiny fixture and fake GPU imply no valid speedup claim. Exact counts and bytes are valid. `requirements` separates exact native payload, exact simulated readback, physical policy bytes, largest single representative pull, chunk count, a conservative *incremental* buffer/index estimate beyond the already resident layout, and disk upper bound. `write` computes exact final archive length (SHA fields are fixed width) and admits disk/cap **before pulling**, then verifies the exact length. Host admission for a real worker must combine actual layout footprint, GPU residency, mapping witness, source ownership, actual free RAM/commit and the largest pull; no host spill assumptions. Compression ratio is not relevant here: native code chunks are uncompressed, deliberately retaining original raw bytes. On the observed 8.807 GB physical export, with resident table state 4,625,974,736 bytes, raw native avg-only payload would be exactly 2,312,987,368 bytes before metadata, not a measured new archive size. No user 8.8 GB file was accessed.

### Run

From `cuda/worker`:

```powershell
python -B -m unittest test_packed_native test_reader_session -v
# Optional, use an existing matching evaluator DLL; never compile in these tests.
$env:ASKSOLVER_NATIVE_FIXTURE_DLL='C:/path/to/already-built/stream-....dll'
python -B -m unittest test_packed_native -v
python -B test_packed_native.py --benchmark
```

Before real integration: wire an explicit capability-gated draw-after-train callback while CUDA owner is alive; retain durable source identity on interruption and direct output failure; test real small CUDA solve/transfer/export/restart before a separately authorized wide frozen same-input benchmark; compare exact decoded physical policy and fixed-policy EV/BR with old independent evaluator across all required modes. Add documented mapping migration, off-table Study semantics and correct Product capability dispatch, old format readback, launch/lease/cancel integration and measured memory. Current native code freeze only proves policy availability, not precision or equilibrium independent audit. Do not replace Compact/Standard/Full stored-value semantics without user-facing format changes.
