# Research: lazy fixed-policy node values

This is a consumer experiment for `policy-lossless-1`, not a production
storage-mode change. It depends on the independent writer prototype. Old Full,
Standard, Compact and RLP dispatch and semantics remain untouched.

## Read versus evaluate

`python -m study.policy_view ARCHIVE TRUSTED_MANIFEST strategy` serves
newline-delimited requests `meta`, `node`, `range`, `chance`, `verify`.
Only a requested path's indexed average-policy rows are read, normalized and
multiplied into independent own reach; opponent-compatible masses and absolute
reach include public/private blockers and actual ordered deals. The chance
menu conserves reach. It does not run value or best-response traversal.
`valueStatus=deferred` means the value planes are not held, not that EV=0 or
that the hand is unreachable. The archive's `metricsState=not-materialized`
remains true even if a node has been evaluated in memory.

A separate trusted child
`python -m study.policy_view ARCHIVE TRUSTED_MANIFEST metrics` accepts
`metric-range` with physical path and seat. It computes fixed-policy EV,
checkdown EQ, EQR, action EV and loss against the frozen policy, including
counterfactual value for zero-probability legal actions at a reached node.
No CFR update, best response or new tree. A facing bet carries both original
committed amounts; starting with equal commitments changes EV. River queries
need only the selected subtree; turn queries select that subtree including
all legitimate 48 physical river outcomes. Flop proof uses one full bank at
a time, then its trunk; it is exact with a bounded frontier fallback; only resource-inadmissible partitions are rejected, never silently approximated. Each result binds manifest digest,
evaluator/reader/binary SHA-256, physical path and seat. Cache keys include
archive+evaluator+path, not just board or node index. Cache stores binary
metrics for both seats (8 MiB), never pending/error/cancelled results.
The archive filename and open-handle identity are rechecked around work.

Incremental evaluator admission bounds estimated workspace at 256 MiB and
visit cells per partition at 20 million and total streamed work at 24 billion; this is not an OS-enforced process memory cap.
The host serializes expensive evaluation globally, and a distinct strategy
child remains usable during it. In-process cancellation checks between bank
passes and scanning loops. Native invocation is synchronous, so the host can
terminate that read-only child for immediate cancellation. Production needs
dynamic host memory reservation, including initial geometry and both children,
and a larger, measured workload surface. No all-bank value replay occurs on a
strategy request. The initial public template/card mappings are still eager;
they must be measured on wide trees or made lazy before a low-latency claim.

## Proof gates

`python -B -m unittest study.test_policy_archive study.test_policy_views`
uses frozen synthetic physical average policy and authenticated RLP, compares
both seats against the old Full from the exact same source at flop, turn and
river, including facing a bet. Strategy/reach exact; EV/EQ/actionEV per combo
within absolute 2e-6 bb/fraction. Also rejects an under-budget request, no
cache fill on cancel, concurrent metrics dedup and stale archive cache reuse.
No solver training or CUDA required.

A separate existing CPU frozen native 87,967-node, 16×24-hand case was
converted and read (no training): 7 physical paths, both seats. Typical
warm-child strategy range 0.23–2.42 ms; cold fixed-policy flop evaluation
405–414 ms; turn 4.02 ms, facing bet 2.23 ms; river 0.55 ms, facing bet
0.51 ms. These are small-fixture measurements only. Not evidence that a
5.6M-node, 8.8GB raw GPU policy will evaluate a flop node within 256 MiB
or at the same latency. For a wide root value, next optimize actual physical
bank streaming and the native visitor to compute only requested outputs:
current Full evaluator measures EQ/display for every visited node although
only target EV/EQ/actionEV are needed. Bulk chance report/attribution and
Node Lock require later explicit contracts; do not return null as archived
evidence or train a replacement policy.

Historical Product PR #55 (8f4e2dd) measured real 6,586,392-node GPU live
policy: cold root ~52 s, turn ~2.85 s, repeat root cache 27 ms, no new archive;
parallel Full 193.05→35.01 s (identical bytes). These historical results, not
the tiny CPU witness, set the production UX and performance expectation.

### Partitioned fallback and next measured fixture

When whole-bank replay is not admitted, traverse only requested flop descendants
to their physical turn frontiers. Each turn root returns its centered,
opponent-reach-weighted vector; sum all legal physical turn deals, then replay
the flop prefix with the original chance denominator. A turn subtree that is
too large similarly splits at river frontiers and replays only the turn
prefix. All branches, including zero-frequency legal actions, participate.
The native wrapper returns centered vectors and supports a split frontier
array, so no reconstructed GTO policy, approximated EQ, or chance reweighting.
Only the originally requested node may be returned; omitted siblings do not
have complete metrics and must never be used for whole-tree quality.

Dynamic host available RAM/commit reserve is checked before each incremental
scratch allocation; per-partition estimates and total work guard are enforced.
The host can impose a lower trusted evaluator byte budget, never a renderer
value. This is an estimate, not a hard OS limit or guarantee of latency.
The initial geometry and rank preparation are not yet independently bounded
against an OS process hard cap.

Existing frozen medium case 87,967 nodes / 64x96 hands, raw 20,163,072 bytes,
policy archive 2,867,060 bytes: open geometry 44.8 ms; cold root strategy 4.35ms
authenticated one 1MiB chunk; root values 682.8ms bulk-bank estimate 48.77MiB;
turn 5.37ms, river 0.185ms; warm binary metrics 0.012–0.017ms. Facing flop bet
[0,1] forced frontier fallback 647ms estimate 34.06MiB vs bulk 667ms estimate
48.77MiB, per-row values and actions within 2e-6. These are not a real wide
workload. Forced split, direct bulk, both seats, facing bets and chance nodes
were differential-tested; low memory and cancel fail explicitly.

Production wide-root bottleneck remains native rank preparation / intermediate
display construction and potentially repeated chunk decode across path-order
versus physical-order reads. Future optimized visitor should propagate only
counterfactual vectors below requested node, compute checkdown EQ only for
requested node or showdown, keep no descendant display/action arrays, and
reuse authenticated contiguous physical banks/rank tables under admission.
