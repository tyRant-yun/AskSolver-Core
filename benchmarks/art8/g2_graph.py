"""Batch independent G1 river blocks inside each physical turn schedule."""
from fixture import require

# grid.y is limited to 65535. Keep a tighter cap for Windows launches.
# A single batch covers each of 3BP1 (19968 rows) and BIG2 (36192 rows).
ROWS = 40960


def prepare(engine, options, row):
    require(options.river and engine.fused, "G2 graph requires G1 river")
    engine.batch_rows = ROWS
    # Only the original tile backend needs this global scratch allocation.
    # Leave the preflight bound conservative.
    engine.showdown_scratch = lambda width: None
    row["showdown_batch_rows"] = ROWS
