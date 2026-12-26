# NodeLock after complete strategy storage: explicit river window candidate

## Current behavior and why change

Product desktop/research_lock.py currently rebuilds an explicit bounded
window then calls Core study.solve for manual, EV-directed row locks and
aggregate action equality. Its reference validation compares source EV/action
EV to a reconstructed fixed-policy report, and its save always writes S1
valued via store.write(evaluate(...)). Product runtime/research/lock.ts
expressly rejects fixed-policy-lazy inputs and opens the derived artifact
through StudyS1. Merely enabling the UI would fail twice. Core GPU lock worker
is another path: lock_plan.py/lock_worker.py/lock_training.py bind a legacy
RLP plus explicit lock digest, solve a full GPU tree, and emit RLP. No
E6M9-native policy reference or policy-only output is yet proven for GPU
lock training, even though constrained GPU training exists. This proposal
does not change those internal paths or claim their parity.

## Candidate design

For a **river-only** window, use the same authenticated physical strategy
archive from CPU flop/turn/river or GPU flop. Select immutable manifest,
game/context IDs, exact physical ancestor/card/action path, actor,
actual public menu and live physical combo rows. Window root may be an
arbitrary decision including facing a bet or IP; rebase matched pot and
cumulative contributions, preserve the original street's action amount
offset and pair/blocker legality. The selected root and lock node must
be reachable decisions on the same river. All descendant actions must be
complete. Bound depth, nodes, pair cells, rounds, memory/work; reject unsupported.

The existing Core study.solve remains the bounded explicit constrained solver;
do not duplicate its algorithms. Reconstruct the river payoff model (fold
refund or showdown) from legal public state. Independently compare root and
lock-point both-seat physical joint mass/reach, strategy, EV/EQ and action EV
with the existing fixed-policy native evaluator before binding a constraint.
Report digest binds that exact evidence. No archived EV/EQ is needed. Manual
locks require positive compatible joint reach, correct actor combo and legal
actions; aggregate uses original reference joint mass equality, EV-directed
plan uses actual fixed-policy action EV. Response fixes one seat and finds
opponent BR, not an equilibrium. Aggregate is equilibrium only; freeze
necessary ancestors. Any subsequent re-solving is an explicit NodeLock
experiment, not archive open.

Derived encoding **policy-explicit-river-window/1**, common RLSTUDY3 atomic
publication, strategy-only. This differs deliberately from physically
generated raw FP32 policy: an arbitrary facing root cannot always be
encoded as a fresh standard GameSpec (actor, unmatched bet, legal tree);
the constraint solver's normalized output uses FP64, avoiding quantizing
its exact locks. Persist deterministic explicit topology (path, actor,
menu, paid CBB, terminal/folder), root board/pot/weights, exact normalized
FP64 decision rows in indexed Zstd blocks, compressed SHA and logical
policy SHA. No stored hand EV/EQ/action EV/terminal payoff matrices, no
legacy S1 or RLP. Position/actor and chip transition identities are
validated when reopening. Full constraint digest, reference archive
manifest/physical logical policy SHA, original game/context, reference
root/path, exact source encoding and reference report SHA retained.
Persist only solver quality scalars and target diagnostics as metadata:
original-reference weighted action target versus achieved along the
derived policy; reference joint masses retained for aggregate audit.
Do not infer whole-tree or unrestricted equilibrium from these scalars.

Reader strategy path reads necessary policy blocks and compatible reach;
no payoff/metric calculation. Metrics worker evaluates only selected
descendant river subtree under reopened fixed policy. Separate strategy/
metrics JSONL modes; cache one successful position with actual evaluator
identity. Resource admission, unknown/error and no CFR on open. True zero
stays distinct from null. No stale archive identity accepted.

## Core interface for Product integration (not yet wired)

Preview or explicit solve:
    python -B -m study.policy_lock_cli REFERENCE DIGEST --memory-bytes N --source-nodes N
Send one JSON request to stdin:
    {studyId,root,path,mode,rounds,rule,action:"preview"}
For solve additionally supply action:"solve", output:"<new absolute path>"
after authorized constraint preview. Same existing manual/EV/aggregate
rule objects. Returns {result} or typed resource/lock error. Host verifies
reference manifest and source node budget. Solve result includes layout,
archive digest/bytes, strategyEncoding, identity, original/relative paths,
constraint/target and quality receipt (full aggregate diagnostics in
transient receipt only). Protected atomic publication; cancellation does not
publish a partial target. No implicit existing-reference write.

Reader:
    python -B -m study.policy_window_view ARCHIVE DIGEST strategy|metrics
Ready {ready:true,profile:"fixed-policy-lazy/1",mode}; strategy accepts
meta,node,range,verify. Metrics accepts metric-range, provider
evaluation.method="explicit-river-window-fixed-policy/1", actual evaluator
SHA, archive SHA, cacheHit, route local. valueStatus deferred/ready; no river
chance menu. Meta scope=complete-subtree, mode=response/equilibrium,
sourceKind=locked-river-window/1, strategyEncoding=normalized-policy-fp64/1,
analysisProfile=fixed-policy-lazy/1.

Product must explicitly gate layout, enable lock on authenticated managed
exact physical policy references (not every file labeled FP32), use new
module for preview/run, verify manifest/receipt and referenceRoot/path/actor
before catalog publication, then open dedicated policy-only JSONL reader
rather than StudyS1. Generic PolicyArchiveReader schema accepts physical
sourceKind/FP32 and fixed-policy mode; add discriminated explicit branch
with normalized-policy-fp64/1 and actual evaluator method, not a false alias.
Catalog retains layout, reference IDs, quality origins. UI: selected actual
river root/target actor and combos, mode, intended and achieved frequency/
reference weights, frozen ancestors; strategy immediately, then current-node
EV/EQ. Preserve original archive and comparison identity. Don't show an
unrestricted GTO convergence claim for a tiny or response solve.
Product approval/cancellation/catalog/UI tests are a separate integration gate.

## Verified scope and gaps

Tiny synthetic current river facing root (3 explicit nodes), current turn
archive selecting river (6 nodes, 2-round equilibrium), and GPU E6M9
frozen strategy archive selecting river (12 nodes, exact CPU response;
no GPU training). Manual lock rows exactly equal on reopen. Every node/
both seats' on-demand fixed-policy EV/EQ/action EV/reach/frequencies
match independently evaluating actual derived solver policy; strategy
reads run with evaluator/showdown/solver forbidden. Aggregate/EV-guided
locks retain reference-weight target audit, reject wrong manifest/actor
encoding/invalid rule/corrupt chunk/resource refusal. Source byte SHA
unchanged. Tiny diagnostic gaps remain real (do not claim convergence).
Run: python -B -m unittest study.test_policy_lock.RiverPolicyLock -v.

No real GPU solve, wide user archives, CPU/GPU multi-street constraint
training or Product UI execution. No lock-again on a derived explicit
window yet; readable, but returning it as reference must be separately
implemented. Current host CLI reader reservation conservatively
overestimates public node count; wide original archives can be blocked
even when selected river is small. Optimize/admit verified source-template
geometry separately before promising large-archive locks. Product worker
termination remains cancellation boundary during actual constrained solve.
No silent valued fallback or new S1/RLP; old artifacts not deleted.

Dedicated CLI smoke/portable public evidence generation:
    python -B -m study.benchmark_policy_lock_fixture target/nodelock-policy-public
This executes actual preview and exact CPU response on a tiny synthetic
river-facing reference, checks unchanged original archive SHA, verifies
derived archive, and captures strategy/metric proof and both archives in
a public fixture ZIP. No model calls or GPU training.
