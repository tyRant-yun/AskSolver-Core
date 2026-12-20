"""Skip materialized reach copies whose only consumers recheck legality."""
from fixture import replace_once, require


def _sources(tree, seat, width):
    # A packed own reach has exactly two readers: pruned_own and G4's
    # reduce_row. Both check the inverse map for the current board. On
    # legal hands any earlier card mask is redundant, even across streets.
    pad = tree.pad
    start = tree.ntrunk + pad
    own = {tree.trunk[i].edges[0][1] + pad: i * width for i, _, _ in tree.frontier}
    deals = {}
    for i, node in enumerate(tree.group, start):
        if node.kind not in "dc":
            continue
        weighted = node.kind == "d" and node.seat == seat
        for _, child in node.edges:
            j = child + pad
            require(i < j and j not in own, "expected unique ordered reach parent")
            own[j] = j * width if weighted else own[i]
            if node.kind != "c":
                continue
            # Opponent reach is also read by terminals. Keep direct all-in
            # runouts. A decision can bypass the deal only when every path
            # first crosses a weighted river decision (train and frozen).
            root = tree.group[j - start]
            if root.kind == "d" and (root.seat != seat or all(
                    tree.group[k - tree.ntrunk].kind == "d"
                    and tree.group[k - tree.ntrunk].seat != seat for _, k in root.edges)):
                deals[j] = i
    live = {own[i] for i, n in enumerate(tree.group, start)
            if n.kind == "d" and n.seat == seat}
    return own, live, deals


def _redirect(rows, deals, width):
    # G3 already skips unweighted river actions. Its weighted parent may
    # now read the chance input itself, retaining the river mapper slot.
    for k in range(0, len(rows), 6):
        parent = rows[k] // width
        if parent in deals:
            require(rows[k + 1] >> 8, "missing river policy")
            rows[k] = deals[parent] * width
    return rows


def bind(names):
    names.update(reach_sources=_sources, redirect_reach=_redirect)


def adapt(src):
    return replace_once(src,
        ("levels = {}", "levels = {}\n            if g:\n                origin, live, bypass = reach_sources(t, s, a)"),
        ("live = prune_live(t, s, a) if g else None", ""),
        ("deal.extend((i, k + pad, r) for r, k in n.edges)",
         "deal.extend((i, k + pad, r) for r, k in n.edges if k + pad not in bypass)"),
        ("edges.extend([j * a, index])",
         "edges.extend([j * a, origin[i] if g and mine and k == 0 else index])"),
        ("""ow.extend(
                        [i * a, j * a, index if mine else 0xFFFFFFFF, n.offset, arity]
                    )""",
         """if not g or mine:
                        ow.extend([origin[i] if g else i * a, j * a,
                                   index if mine else 0xFFFFFFFF, n.offset, arity])"""),
        ("f = terminal_forward(f, alias, b)",
         "f = redirect_reach(terminal_forward(f, alias, b), bypass, b)"),
        ("""            jobs(
                ow, e.forward_cards, a, len(rows), desc, 3, lambda q: (own, h, q, U(a))
            )""", ""))


def update(src):
    # The packed EV and BR kernels use edge.x only. Trunk edges keep
    # their original policy indices. Only the first packed edge needs y.
    return replace_once(src, ("float reach = own[parent];",
                              "float reach = own[edges[row.y].y + hand];"))
