# ADR: new production saves are complete strategy; values are computed on open

Status: user product direction accepted; codec selection and deployment gates
remain under review. This contract supersedes any previous default of valued
Standard, Compact or Full for newly solved Product jobs. Preserve the old
valued read compatibility and internal experimental/explicit conversion tools.

## Decision and boundaries

1. Every new supported production solve publishes a complete saved average
   strategy over its actual action/chance tree, preserving legal physical
   paths, blockers, ranges and nonzero support. It publishes no mandatory
   EV/EQ/BR value planes. Runtime cannot silently fall back to valued storage
   or start another CFR solve after failure. Unsupported capability rejects
   before training, not after expensive compute.
2. Legacy valued Full/Standard/Compact/S1/S2/RLP imports and archives remain
   readable under their original semantics. Do not delete user files, rewrite
   existing digests or silently reinterpret legacy values as recomputed values.
3. Opening an archive returns strategy and reach quickly. Product starts
   fixed saved-policy EV/EQ/action EV evaluation automatically for the visible
   node, not for every tree node or every possible chance card. Reuse verified
   stored values for legacy valued archives; do not retrain. Cancel obsolete
   evaluation; foreground strategy reads must not queue behind values.
4. The result states: strategy/reach ready; value pending, ready from fixed
   policy, ready from legacy stored values, unavailable (resource/timeout/
   corrupted input/unsupported), and cancelled. True zero remains distinct
   from null/unavailable. Original solution quality/checkpoint is separate
   from fixed-policy conditional metrics, and no new convergence certificate
   follows from reopening or value evaluation.
5. A release advertises only physically tested source/reader/writer start
   streets and encodings. Pin actual executable, source commit, format,
   writer and evaluator algorithm identities, exact target profile, and
   authenticated preview/recovery receipts. No unsupported target substitution.
   Retain authenticated source/lease until durable catalog registration.
   On failure/cancel a recoverable immutable freeze is retried without CFR;
   uncertain recovery requires independent authenticated output readback.
6. Storage representation is not yet the architectural conclusion. Start with
   existing exact policy-lossless-1 as the low-risk compatible implementation;
   evaluate native representative on-disk and optional successor encodings
   separately. Existing codec identifiers are immutable wire contracts.

## Acceptance

- Same frozen source must retain exact logical policy and physical node/path,
  range, chance law, reach and strategy support. Validate source digest,
  structural coverage, mapping, legal cards, raw chunk checksums and root
  readback before publication; validate old archives unmodified.
- Compare EV/EQ/action EV from fixed policy against an independent exact
  reference on flop/turn/river, including blocked, tiny-mass, terminal and
  cancellation cases. Expose performance and peak-memory measurements on
  real representative large archives; small synthetic evidence alone is
  not sufficient for release/automatic default.
- Verify actual CLI plan/preflight/solve-save dispatch, fresh/failed/cancelled
  lease retry, Product catalog registration/open, on-demand metrics,
  logout/reload and no stale UI overwrites. Keep the compatibility read paths,
  no surprise wholesale migration. Quantization is opt-in research unless a
  separately versioned contract and end-to-end error/support gate justify it.
