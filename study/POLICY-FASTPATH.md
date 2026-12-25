# Policy-first archive: bounded lazy physical addressing (research)

## Know why / problem and evidence

The explicit `policy-lossless-1` archive already avoids EV/EQ replay at save. The actual writer at `study/candidate.py` (explicit PolicyOnly target) seals the native CPU policy and authenticates both the raw native and logical policy bytes; this remains a necessary durability boundary, not a redundant EV audit. The writer decodes each affected native chunk once into the lossless FP32 archive, with two workers where `policy_capacity` admits them. Its existing pre-publication `validate` opens the result and reads the root. `PolicyBlocks.bind()` previously constructed all 49 physical groups regardless of the first requested street, then the same geometry was constructed again on reopening. In wide ranges physical inverse-map construction touches 49×49×(OOP combos + IP combos) entries even for a root that needs none. `PolicyStudy.page()` also recomputed one opponent-mass array after summary had already computed both. The fix is to move unnecessary work out of the root path without silently changing archive content or skipping verification.

Prior decisions: [lossless policy archive](POLICY-LOSSLESS-RESEARCH.md), [bounded writer pipeline](POLICY-ARCHIVE-PIPELINE.md), [fixed-policy metrics](POLICY-VIEW-RESEARCH.md), [CPU native freeze](CPU-CANONICAL-FREEZE.md). Comparable primary upstream designs (conceptual reference only, no code copied): [postflop-solver `game/serialization.rs`](https://github.com/b-inary/postflop-solver/blob/main/src/game/serialization.rs) stores native strategy planes at river target and repopulates value planes at load; [file.rs](https://github.com/b-inary/postflop-solver/blob/main/src/file.rs) optionally uses multithread Zstd; [issue 41](https://github.com/b-inary/postflop-solver/issues/41) discusses single-stream decompression. [TexasSolver PokerSolver.cpp](https://github.com/bupticybee/TexasSolver/blob/master/src/runtime/PokerSolver.cpp), [PCfrSolver.cpp](https://github.com/bupticybee/TexasSolver/blob/master/src/solver/PCfrSolver.cpp) and [issue 202](https://github.com/bupticybee/TexasSolver/issues/202) expose strategy JSON rather than materialized numerical value planes; a full JSON traversal is not a compact random-access archive. None measures AskSolver's wide tree or proves a universally faster encoding.

## Know how / invariant-preserving changes

- `cuda/worker/game.py:Tree.layout_counts`: exact legal-row count = width minus the occurrence counts of the turn/river cards, plus their specific two-card combo if present. Precompute each seat's decision arities by bank/card ordinal. Bank byte bases therefore take O(hands + decisions + cards²), not O(cards²×hands + cards×decisions). Keep aggregate `turn_cells`/`river_cells` assertion. No card, blocker, hand, action, or street is dropped.
- `Tree.layout_dead`, `layout_inverse`, `layout_order`, `layout_group`: the existing eager GPU-host construction and new lazy reader share canonical deck ordinals and river-before-turn physical order. No independent format/address algorithm. `PolicyBlocks._policy_address` builds just a visited group, bounded by both 4 groups and 32 MiB conservative retained-map reserve; evict before allocating. Oversized single groups scan physical offsets and construct only the selected inverse row. This can increase repeated-tail latency, not silently allocate an oversized group or return an approximation. The 32 MiB is a map-cache reservation, not process RSS. Existing 4×1 MiB decoded-chunk LRU remains separate.
- `LogicalChunks.read`: owners of fresh contiguous FP32 chunks pass a read-only buffer view to the existing hash/codec pipeline instead of allocating another byte-string copy. Still writes identical logical FP32 chunk bytes; native u16/8 is **not** a new wire format, reads authenticate the same source and the raw logical digest. `PolicyStudy._policy_report` eliminates the repeated same-seat compatible-opponent mass calculation while preserving summary/page semantics, including ill-conditioned tiny support.
- No S3 valued archive codec, Standard/Compact/Full targets, `stream_eval`, candidate budget, source validation or lazy metric policy changed. The same archive can still reopen with old explicit policy reader. Root strategy must not call an evaluator. EV/EQ/actionEV remain `null`, `metricsState=not-materialized`; actual fixed-policy metrics are a separate capability and require explicit evaluation. Independent full verify still decompresses and hashes every chunk. Atomic/partial/cancellation/identity/checksum contracts remain in existing tests. This lane does not replace the valued archive path or publish a Product default.

## Evidence (final-code paired CPU host replay)

Exact comparison base `a121a3870497edadcb0fb5a92d520e75e0ddff5e`; candidate is this source commit. Linux shared cloud, Python with NumPy 2.3.5 / zstandard 0.25.0, no GPU, no training. Same deterministic public synthetic Jh9d2d frame, 256/384 private combos, 87,967 public nodes, native u16 40,326,144 B and logical FP32 80,652,288 B; full entropy including zero and unit cells generated by the runner, synthetic receipt fields only (not a claim of source convergence, EV or game-playing quality). Process fresh for each of three alternating baseline/candidate pairs with file cache not explicitly flushed. Source capture excluded from measured save, total independent verify explicitly measured later. Hard cap 100 MiB logical, two 16 MiB chunk reserves, 32 MiB map-cache cap; no user ranges or data and no real solver computation. Reproducible raw JSON: [final pairs and eager-map proof](policy-fastpath-results.json).

| Median, final 3 paired cases | Old | New |
|--|--:|--:|
| Durable policy save, with actual root open+readback and fsync | 674.86 ms | 389.37 ms |
| Pre-publish open | 293.88 ms | 12.31 ms |
| Fresh reader open | 302.17 ms | 10.88 ms |
| First root page after open | 5.42 ms | 8.84 ms |
| First selected river page, after first root | 8.81 ms | 18.45 ms |
| End-to-end open + root + selected river (median of totals) | 316.20 ms | 45.87 ms |
| Separate full archive verify | 171.19 ms | 217.64 ms |
| Peak RSS (fresh case, through verify) | 43.56 MiB | 42.20 MiB |
| Sampled private memory after first river | 42.18 MiB | 40.75 MiB |
| Sampled private memory after save | 37.60 MiB | 38.69 MiB |
| Stored archive | 35,760,027 B | 35,760,027 B |

Interpretation: measured 1.73× save, 27.8× cold open, 6.89× open-through-first-river, with a ~10 ms slower selected first river alone. This is deferred address generation, not faster independent integrity verification (shared cloud variance and no algorithm change on verify). RSS is ru_maxrss, private memory only sampled Linux `/proc/self/smaps_rollup`, not a private peak or a contractual process-memory upper bound. Individual save walls paired old/new: .663/.389, .723/.522, .675/.351s; do not extrapolate to the 400s user study. A prior pilot measured ~1.94× save before final shared helper refactor; use final-code numbers above. Real production Windows, wider groups, different storage/bandwidth/cache, raw GPU direct path and repeated 49-bank tail navigation remain unmeasured. The exact full eager old/new offsets/inverse arrays SHA were identical across all banks (see JSON); an isolated one-shot eager host elapsed .2765→.2688s is not a significant performance claim.

All 6 final cases preserve the exact same `sourcePolicySha256` (`c4a0a65e...b55b5eb`), trusted manifest SHA (`135c2a13...bbc49a4c`), archive SHA (`42e35468...264151`), root/river page SHA (`c80d826e...12bda`) and physical bytes. Writer source reads exactly 40,326,144 native bytes once, with no repeated capture inside save. Existing freeze seal before save is still an independent source-identity proof. Every case ran explicit full verification after first-page reads. The paired test compares actual entrypoints, not mock-only output.

### Reproduce (disposable checkouts, no user data)

From the candidate checkout with dependencies installed (same versions in both):

```sh
CANDIDATE="$PWD"
BASE="$(mktemp -d)/base"
git worktree add --detach "$BASE" a121a3870497edadcb0fb5a92d520e75e0ddff5e
FIXTURE="$CANDIDATE/target/public-policy-fastpath"
PYTHONPATH="$CANDIDATE" python -B "$CANDIDATE/study/bench_policy_fastpath.py" --generate "$FIXTURE" 256 384
for i in 1 2 3; do
  (cd "$BASE" && PYTHONPATH="$BASE" python -B "$CANDIDATE/study/bench_policy_fastpath.py" --case "$FIXTURE" "base-$i")
  (cd "$CANDIDATE" && PYTHONPATH="$CANDIDATE" python -B "$CANDIDATE/study/bench_policy_fastpath.py" --case "$FIXTURE" "new-$i")
done
```

The runner removes only its own completed temporary archive after collecting hashes; the immutable synthetic packed source remains in `target`. Compare full hashes for all cases before interpreting timings. To compare eager layout independently, deserialize the same frame via `compact.geometry`, call `tree.layouts`, then hash in bank order `struct.pack('<QQ',total,split)` followed by bytes of both seat offset arrays and both seat inverse arrays. Use separate checkout/process for each run.

### Tests and rollout boundary

- `python -B -m unittest -v study.test_policy_lazy_layout study.test_policy_archive study.test_policy_archive_native_cpu study.test_policy_archive_pipeline study.test_policy_views study.test_frozen_policy study.test_frozen_source_contract`: 25 tests, 23 pass, 2 skipped native worker not available. Includes exhaustive all-49 groups/all decision slots, independent brute blocker cardinalities, forced-cache-overflow single-row fallback, root no group layout, strategy query no native eval, native source hashes, wrong digest/changed source/atomic cancel, separate lazy values.
- `cd cuda/worker; env -u RUN_CUDA python -B -m unittest -v test_resident_layout.LayoutTests test_reader_session`: 14 tests, 12 pass, 2 skipped (CUDA and Windows sharing). Host-only physical-layout/reader compatibility; no new CUDA claim. Eager physical maps separate old/new SHA proof.
- Product currently pins a different Core source (`d3d7830` at coordination start). Update its worker source/build pin intentionally only after integrating this independent Core patch, check actual packaged save→library indexing→reopen→strategy→optional metrics UX and no silent fallback. Keep existing policy-only mode explicitly distinct. Full GPU production path and Windows limit cases require separate acceptance. This lane cannot alone claim faster Standard/Compact/Full.

Future targeted work only after measuring: native-packed on-disk format might avoid FP32 representation expansion and reduce traffic, but must be separately versioned (native byte/mapping digest + canonical logical digest, exact decoding, old format compatibility, bounded indexed random reads), not silently change `policy-lossless-1`. Focus on actual time and bytes after native freeze, then lazy metric path and sidecar cache when applicable. Do not remove integrity proof or fake unavailable EV/EQ in pursuit of responsiveness.
