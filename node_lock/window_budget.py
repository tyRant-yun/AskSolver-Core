"""Cost the complete public traversal separately from private sequence updates."""

# Work is a bounded comparison metric, not bytes or a time estimate. Charge the
# same public walk in exact manual and model runs. Even a one-hand study with
# many chance paths consumes CPU and Python objects for each physical node.
MAX_WORK = 250_000_000
MAX_PAIRS = 20_000_000
PROTOCOL = "physical-window-work/1"


def per_node(widths):
    return 1024 + sum(widths)


def node_limit(widths):
    """Early traversal guard. Apply the combined work and RAM tests afterwards."""
    return MAX_WORK // per_node(widths)


def traversal(widths, nodes):
    return dict(protocol=PROTOCOL, widths=list(widths), work=nodes*per_node(widths))


def paired_work(walk, ends, actions, rounds):
    # Unit: a terminal or action cell in one side of the paired comparison.
    # Baseline + locked updates, plus two source/fixed assessments, four
    # restricted/unrestricted result audits and four observation profiles.
    return walk["work"] + (ends + actions) * (2*rounds + 10)
