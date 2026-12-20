"""Omit packed own-reach stores with no path to a consumer, after g2_fusion."""
from fixture import replace_once
from g2_fusion import _parents


def _live(tree, seat, width):
    # Keep all chance inputs so both seats still use the original deal jobs.
    # Tree.walk assigns parent indices before children. Only update_cfr_plus
    # reads own reach outside propagation, at this seat's decision parents.
    start = tree.ntrunk + tree.pad
    live = set()
    for k in reversed(range(len(tree.group))):
        node = tree.group[k]
        if node.kind == "c" or (node.kind == "d" and (
                node.seat == seat or any(j + tree.pad in live for _, j in node.edges))):
            live.add(k + start)
    return {i * width for i in live}


def _own(edges, live):
    # A zero child offset is impossible in the padded group. Never remove
    # actions from the policy denominator, even if just one destination lives.
    rows = _parents(edges)
    out = []
    for i in range(0, len(rows), 6):
        children = [x if x in live else 0 for x in rows[i + 2:i + 6]]
        if any(children):
            out.extend([rows[i], rows[i + 1], *children])
    return out


def bind(names):
    names.update(prune_live=_live, prune_own=_own)


def adapt(src):
    return replace_once(src,
        ("layers = []", "layers = []\n            live = prune_live(t, s, a) if g else None"),
        ("f, o, r, ch, re = levels[depth]",
         "f, o, r, ch, re = levels[depth]\n                if g:\n                    o = prune_own(o, live)"),
        ("block(fusion_parents(o) if g else o),", "block(o), len(o) // (6 if g else 5),"),
        ("for f, o, r, ch, re, ne, nr, nc in layers:",
         "for f, o, no, r, ch, re, ne, nr, nc in layers:"),
        ("jobs(ow, pro, a, ne, o,", "jobs(ow, e.pruned_own if g else pro, a, no, o,"))
