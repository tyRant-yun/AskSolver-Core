# Current-turn/current-river complete strategy archive

Candidate extends the existing `policy-lossless-1` logical FP32 chunk
layout to supported CPU start streets. No new compression codec. Old flop
archives retain exactly their previous interpretation; current archives add
`meta.policyGeometry=current-street-physical/1` and must match exact starting
board length, CPU source kind, current tree and physical byte extent. Older
readers that only understand flop correctly reject current archives.

The CPU producer already freezes physical current-street order: a dense
root policy, then (turn-start only) each of 48 physical rivers in deck order.
Each river decision stores action-major words for only physically compatible
private hands. The current reader maps each node through its prefix action
arity counts and deck/blocker-specific pitches, then reconstructs exact
blocked zero padding. River-start is dense root only. No full FP32 spool
when packed source is used, and no EV/EQ replay on save. Reach uses
compatible joint mass with 44 legal private-conditioned rivers for turn
rather than incorrect flop denominator 45.

A direct turn's group template has a single representative chance edge, not
48 explicit successors. The fixed-policy evaluator therefore evaluates
physical river continuations individually, accumulates exact counterfactual
frontier sums and evaluates current trunk. It must **not** dispatch the
turn-start root into the flop evaluator or interpret one representative
river as all rivers. Direct river root uses the local evaluator.

Actual host proof `python -B -m unittest study.test_current_policy`:
public deterministic packed16 and raw FP32 same source, current-turn 1,506
nodes and current-river 18 nodes; actual compressed archive and independent
existing valued physical current archive. Exact chunk policy SHA, both
seats strategy/weights/joint mass/absolute reach, physical chance menu,
and explicit EV/EQ/action EV within 2e-6. The tiny river example's manifest
overhead means policy archive may be larger; do not promise universal size
reduction. Actual Windows CPU native job lifecycle and Product render
acceptance are required for release, not claimed here.
