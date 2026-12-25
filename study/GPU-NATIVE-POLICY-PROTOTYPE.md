# GPU native freeze → existing lossless policy archive (candidate)

**Opt-in Core production candidate, not deployed.** This is a dedicated GPU
storage target `policy-lossless-1`, not a new interpretation of Full, Standard,
Compact, or legacy RLP. The dedicated worker CLI shares verified native freeze/teardown, but does not modify
product save selectors, release pins, GPU training or native freeze encoding. No user archive or GPU solve
was used to establish the following evidence.

## Know why / know how

GPU direct Standard currently freezes E6M9 representatives to a private
native source, closes the device context, decodes physical policy banks,
materializes raw and quantized values, applies residual encoding, and publishes
valued S3. The last steps are real expensive computations, not necessary merely
to preserve a complete strategy. Moving them out of the default storage
contract is a different user-visible storage choice, not a silent Standard
optimization.

`gpu_policy_frozen.save_native_policy` reuses `NativePhysicalSource`'s
authenticated E6M9 native words, C++ decoder/scatter and source-policy checks.
It streams one representative and one decoded physical group through
`LogicalChunks` to the existing 1MiB `policy_archive._write_policy` encoder.
The latter uses the existing lossless byte-shuffled FP32 Zstandard format
and bounded ordered compression pipeline. There is no whole-tree FP32
intermediate, RLP intermediate, EV/EQ replay, best response or new training.
The native temporary file remains available for the producer to retire only
after its durable archive registration.

The output is bit-lossless **relative to decoded E6M9 average policy** (FP32
flop untouched), not relative to a separate all-FP32 training run. This preserves
physical suit and blocker mappings, action order, positive support and raw
accumulator zeroes. Exact normalization remains the existing policy reader's
read-time convention; no normalized action pool or hand merging is substituted.

The existing policy wire profile `resident-policy/1` describes the *logical
physical average* source kind, while `frozenSource.encoding` identifies the
actual packed-native producer. `sourceManifestSha256` is the pinned native
manifest and equals `nativeSourceManifestSha256`; no fake RLP
`provenance.manifestSha256` or NodeLock reference is present. The producer
receipt binds game/context, input, topology, public node count, mapping,
native bytes/descriptor, original quality basis, training layout, E6M9 precision,
source commit, worker build and encoder binary digest; physical bank hashes
and complete decoded FP32 SHA are bound from the actual authenticated stream.
The policy reader verifies the new provenance branch as well as the unchanged
indexed compressed chunks. CPU and old GPU RLP policy archives retain their
existing behavior.

The normal fresh publication includes writer/index and real strategy root
readback, not an independent whole-file scan or numerical quality assertion.
Explicit byte audit performs complete independent readback. Failed pin,
corruption, capacity or cancellation cannot publish a partial archive. The
original native source remains retained for diagnosed recovery. No raw
strategy data becomes zero merely because EV is not available.

## Existing evaluator and Product

The archive's `analysisProfile=fixed-policy-lazy/1` and strategy/reach-only
capabilities are identical to the CPU policy archive. Existing Product can
independently verify/import, navigate through flop/turn/river, request actual
EV/EQ/action EV explicitly and use true fixed-policy metrics from AI research
tools. It never retrains or synthesizes a guessed number. On-demand evaluation
has its own resource/time admission and may refuse a huge subtree; it is not
guaranteed instant or available for every giant flop. It does not provide a
whole-tree independent convergence certificate. Existing policy archive does
not provide bulk valued reports or RLP-referenced NodeLock. Keep the original
valued/NodeLock route available. A future native lock representation would
need a separate proof and contract.

## Deployment integration and acceptance boundaries

1. Core now provides `--direct-policy-study` on plan/preflight/solve, separate from S3 mode:
   `policy-lossless-1` must not become `--direct-study compact`. Plan/preflight
   uses `gpu_policy_frozen.requirements`, including conservative policy
   worst-case compressed size, native staging, queue and live RAM/commit quota.
   This prototype checks optional host allowance after native metadata rebuild;
   the real worker must also admit before training and before reopen.
2. Core reuses the existing exact-suit E6M9 freeze and verified teardown. A separate
   `asksolver-gpu-native-policy-recovery/1` lease binds policy target/profile, writer and
   current source; dedicated `resume-policy-study` rejects valued leases. A recovered
   output receives independent full byte readback, not implicit numerical audit. Native
   freeze/lease removal must occur only after durable
   Product registration, including uncertain recovery independent byte readback.
3. Product `resident-flop.ts` currently maps `StorageTargetExpectation.mode`
   to `--direct-study`. Policy and valued compact both report mode "compact",
   hence routing must discriminate `intent.profile` and capability, not mode.
   `publishNative` currently opens valued `StudyStream`; use the existing
   authenticated policy import/registration/mount instead, preserve source
   receipt, target witness, layout and actual archive identity, and keep
   legacy valued publication unchanged. Update bundled source manifest/capability
   files only with reviewed source and release gates.
4. Include "完整策略（按需 EV/EQ）" as a distinct UI capability. Show strategy
   ready immediately, value pending/unavailable explicitly. User-selected
   valued Full/Standard/Compact retain their promises. Default-choice policy
   belongs to a product decision with a real wide GPU save/reopen test.
5. If physical expansion itself becomes expensive, research a separately
   versioned native packed-on-disk archive (representative banks and mapping).
   This prototype intentionally does not redefine policy-lossless-1 or infer
   physical digest from unconsumed representatives.

## Host evidence reproduction

```sh
python -B -m unittest study.test_gpu_policy_frozen.NativePolicyDirect -v
python -B -m study.benchmark_gpu_policy_frozen target/gpu-native-policy-proof --repeats 3
```

This freezes deterministic 137,849-node shared and asymmetric synthetic
native sources (no device). Tests compare an independent old physical
scatter oracle, bytes of every chunk, node/seat strategies, reach, exact
chance menus and explicit EV/EQ/action EV against lossless valued Full
(tolerance 0.000002). Paired host save timing includes native source reopen,
decode, post-processing and atomic publication; excludes GPU training, device
transfer, real Windows setup and large user archives. Do not extrapolate these
times to the user's reported 3.39M-node/207s save.


The actual worker CLI has been tested using a deterministic small frozen
source and intentionally fake CUDA ownership/teardown, with real native
writer/reader, actual C++ decode, leases, and file publication. Success,
pre-freeze cancel, post-freeze cancel, source corruption, wrong profile/pin,
late promotion failure and no-training retry are covered. Real GPU execution,
native Windows build, Product registration/retirement, and large archive
performance still require integrated acceptance. See
[strategy-only ADR](ADR-STRATEGY-ONLY-PRODUCTION.md).
