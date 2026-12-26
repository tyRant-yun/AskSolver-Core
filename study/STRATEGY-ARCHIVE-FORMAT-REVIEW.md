# Complete strategy storage and open-time value computation: engineering review

This design distinguishes **solution**, **representation**, **query**, and
**evaluation**. User chose complete strategy-only new production archives;
A below is a safe current bridge, *not* a final codec selection.

## Minimal sufficient data

- Exact input board/start street, both physical combo weights, pot/stack,
  action sizing, ordering, min bet, explicit all-in and future chance semantics.
  Reconstruct a deterministic tree only with a pinned compatible topology
  algorithm and independent witness; otherwise store a versioned topology.
- A nonnegative average strategy representation for every legal decision
  across all physical public paths. Raw accumulators preserve zero-sum uniform
  fallback, tiny positive support and exact decoding. Legal suit mapping may
  remove equivalent copies only with exact input/range/tree symmetry.
- Stable physical addressing: source/format and card/order canonicalization,
  prefix/seat/action/hand identity, group and offset indexes, compressed chunk
  lengths/checksums, bounded indexes, no holes/trailing bytes. If compressed
  representative encoding, mapping identifies both turn and river-card
  permutation and private combo slot permutation; verify legality, support and
  alias ownership. No need to store path reach vectors: reconstruct reach from
  prior street/action strategies, board blockers and chance denominator by
  traversing authenticated ancestors; cache bounded only.
- A trusted manifest pin, game/context identity, raw/native/logical policy
  digest semantics, provenance (source commit, native build/decoder and writer
  identities, algorithm, training precision/rounds, topology, original quality
  and target), optional lock semantics as explicit constraint provenance. No
  fake RLP reference on a packed-native source.
- No mandatory EV, EQ, action EV, EQR, BR or best response tables. These
  evaluate the fixed frozen policy under the original model, not retrain it.
  Do not store duplicate strategy matrices, expanded suit copies or precomputed
  reach tables merely for UI convenience.

## Alternatives and measured evidence

A. Current **physical raw FP32 + 1MiB byte-shuffle/Zstd lossless**, existing
policy-lossless-1. CPU/ GPU share wire/index/reader/evaluator. GPU E6M9
decodes one representative and scatters one physical bank to existing writer
chunks. No whole-tree physical RLP, no value replay. Advantages: simple frozen
logical hash, exact old strategy parity, random row address independent of
training layout, cross-backend identical value query and release risk lower.
Cost: still D2H native staging, C++ scatter, duplicate physical suit copies
and expanded transient FP32 bank; compression may remove repeated patterns
cheaply but CPU path must decode/encode.

B. **native packed representative policy**. Existing separate research
research-gpu-packed-native/1 stores FP32 flop and E6M9 turn/river words,
authenticated mapping and original native descriptors. Do not call it the
existing physical FP32 format. Optionally compress *native* chunks losslessly
with a new version (today native staging is not compressed). Save could seal the
exact exported representation and avoid physical scatter/encoding. But
logical digest, portable mapping reconstruction, independent cross-version
reader, shape-aware direct random access and fixed-policy evaluator from native
must be proven; current native reader is strategy-only, not Product evaluator.
CPU native-width raw source is a different representation, so the right
long-term abstraction may be one archive envelope/strategy interface with
versioned encoding branches rather than one mandatory physical storage.
For CPU native 8/16/32 experiment, retain exact producer semantics, not an E6M9
label. Need prove precision and deterministic conversion before exposing.

C. **Optional quantized normalized probabilities** (FP16 or uint16 simplex,
etc). Not lossless relative to source accumulators. It changes support,
possibly default uniform fallback and deep-path mass. A positive-support
preserving quantizer could prevent hard support deletion with explicit
min-positive and normalization constraints, but still changes probabilities,
moves tiny absolute mass, and may amplify reach errors through multiple
streets. Use a separate new profile and require exact support/normalized
sum, individual and range reach deltas, EV/EQ/action EV, independent quality
loss and worst-case low-mass tests; never call such a profile lossless or use
it by default merely because values displayed below 0.1% are small.

### Paired host-only synthetic data (exact native source)

137,849 public nodes, logical policy 1,434,780B, deterministic shared and
asymmetric. Post-freeze A direct saves (three actual runs median):

| source | A policy bytes | B native bytes | A save | direct Standard save | dir Standard bytes |
|---|---:|---:|---:|---:|---:|
| shared |418,091|397,190|0.268 s|0.875 s|859,402|
| asymmetric |430,820|726,295|0.105 s|0.757 s|894,479|

B existing native stage bytes are before hypothetical native lossless
compression. Shared B saves about 5% beyond A; asymmetric B is 68.6% larger
than A. Thus "halfwidth native always smaller" is false. The native host
fixture generation itself took 0.173/0.067s in this test; that is not real
GPU D2H/training time. B's hypothetical *final* seal has no measured
production save gate and no on-demand metric parity yet; do not infer
zero-cost B production from these staging times.

Host call read medians in ms, three independent opens and root→turn→river:

| archive | open geometry | root | turn | river | warm river |
|---|---:|---:|---:|---:|---:|
| A shared |9.34|5.98|0.67|0.110|0.030|
| B shared |49.13|0.23|0.185|0.100|0.078|
| A asymmetric |9.39|6.28|0.73|0.091|0.027|
| B asymmetric |31.38|0.22|0.154|0.097|0.074|

Different reader APIs (A policy summary/page vs B worker query), host only,
not equivalent Product E2E. B mapping cold-open higher on these fixtures,
A root row includes its own processing. Neither is inherently fastest for
all trees. Real wide case requires actual application path and memory profile.
A exact physical chunk/bit parity to old full physical oracle is proven;
B native existing tests show physical strategy query parity, not value API.

For C, measured normalized rows from root and two turn groups (~6,750 rows
per source). FP16 max absolute probability error 0.00011162, p99 0.00005425,
yet loses 1,695/13,754 and 1,747/13,753 positive action supports; uint16
largest-remainder simplex max 0.00001017, p99 ~0.00000796 yet loses
2,640/13,754 and 2,697/13,753. These are synthetic distribution examples
not solver-wide error bounds. The support defect is enough to reject naive
quantization as default. No storage ratio or EV-loss claim for C because no
actual alternate encoded archive or transformed evaluator was built.

## Open-time fixed-policy computation

- At a particular node, derive exact conditioned ranges from selected
  ancestors and physical deals; evaluate only continuations of that node.
  No iterative regret minimization, no opponent reoptimization. EV is
  conditional expected value given saved policy; EQ is conditional showdown
  equity under the model, and action EV is the actual fixed-policy action
  expectation. Distinguish action recommendation/quality from these values.
- River: no chance branches below the node; one legal subtree, one physical
  board. Cost roughly decision/action slots×range width plus compatible
  opponent/hand rank sweeps; in compatible mass and rank sweeps use existing
  combinatorial blocker logic rather than naive private joint N² each node.
- Turn: may require up to 48 physical river continuations (44 compatible
  pair-wise rivers), conditional deck blockers; stream only current
  frontier sum + one river subtree rather than all value planes. The same
  physical river may appear repeatedly under distinct path/ranges; do not
  cache by board only. Flop: 49 physical turn candidates × 48 possible
  subsequent river cards, compatible ordered denominator 45×44, or fixed
  card-specific conditional probabilities. Exact flop value can require
  traversal through much of the tree; partition by turn/river frontier,
  bound memory/visit budget, prioritize selected descendants and report
  unavailability if resource admission fails. Exact chance picker alone
  uses parent compatible joint mass/card blockers and no child values.
- Existing A on-demand evaluator directly measured (shared/asym): root
  757.6/849.0ms, turn 9.83/11.29ms, river 0.454/0.439ms. Estimated work
  spaces ~35.15/17.32/16.78 MB respectively. One small frozen sample, not
  user-wide limits. This strongly motivates load strategy immediately,
  visible-node metrics asynchronous, river/turn prefetch cancellable when
  demonstrated useful, root background only with bounded resources.
- Separate worker queue for strategy vs values; identity-bound LRU keyed
  archive manifest + evaluator build + exact physical path + metrics scope,
  and no reuse based on board equivalence alone. Both seats can share
  result when evaluator genuinely produced both. Use memory-bounded
  frontier/result caches, no mandatory persistent EV planes. Persist
  optional evictable derived cache only with independent identity/version
  and explicit disk limits; it is never part of primary archive.
- Unknown/unreachable/blocked/true-zero are different; stale request
  completion cannot paint a new node. Readback failures and resource budget
  refusal are user-visible and retryable, not a silent valued fallback or
  metric zero. Preserve legacy true values from authenticated archives as
  a distinct reported origin.

## Version/migration/gates

Keep existing formats and readers: no automatic migration or deletion. A
future B codec must be additive, separately versioned and bidirectionally
tested; metadata records physical logical equivalence evidence without
requiring expensive full physical expansion during every normal read.
Any optional A↔B conversion uses a trusted input pin, a new output,
independent bytes/physical strategy checks, and explicit user choice.
New production chooses one verified strategy-only profile per capability;
unsupported backend/street/encoding stops before training. Preserve native
lease/source till durable Product registration, uncertain recovery via
exact target and full independent output byte verification. Legacy
Full/Standard/Compact value read remains available; no new production
implicit valued writer, no CFR on open.

## Reproduction and integration review

```sh
python -B -m study.benchmark_gpu_policy_frozen target/gpu-policy-format-fixtures --repeats 3
python -B -m study.benchmark_policy_formats target/gpu-policy-format-fixtures
```

The second command's alternative native/physical and rounding results are
measurements, not a recommendation to quantize. It samples positive-mass
action rows; genuinely zero-sum uniform fallback rows are not part of its
error distribution. Source bank and metadata are public synthetic fixtures.

Independent valued encoder optimization candidate 404f4e3 touches
`cuda/worker/worker.py` and `study/gpu_frozen.py`. This strategy-only lane
overlaps the former CLI dispatch and intentionally reuses the latter decoder;
reconcile shared worker diff explicitly, preserve valued internal capability,
and independently recompute policy encoder/library source hashes on the
integrated commit. Do not describe valued encoding improvements as the
new strategy save mechanism.
