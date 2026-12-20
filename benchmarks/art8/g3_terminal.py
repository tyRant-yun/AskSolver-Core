"""Alias unweighted opponent reach across river actions, after G2 pruning."""
from hashlib import sha256

from fixture import WORKER, replace_once, require
from g2_fusion import _parents


def layout(g, t, row):
    # Turn and chance still materialize every input. River decisions never
    # deal another card. Group slots stay live until value reduction finishes.
    require(t.n <= 1 << 21 and len(g.cards) == 49, "terminal descriptor overflow")
    t.terminal_alias = [{}, {}]
    counts = dict(d=0, f=0, s=0)
    stores = 0
    for i, n in enumerate(t.group, t.ntrunk + t.pad):
        if n.kind != "d" or n.card < 0:
            continue
        alias = t.terminal_alias[n.seat]
        for _, child in n.edges:
            j = child + t.pad
            kind = t.group[child - t.ntrunk].kind
            require(i < j and kind in counts and j not in alias, "unexpected river tree")
            alias[j] = alias.get(i, i)
            counts[kind] += 1
            stores += g.widths[1 - n.seat]
    row.update(terminal_aliases_per_group=counts,
               terminal_store_bytes_saved_per_round=4 * stores * len(t.infos))


def _forward(edges, alias, width):
    # Keep weighted parents and their complete action lists. Redirect their
    # input if the previous decision was unweighted for this opponent.
    rows = _parents(edges)
    out = []
    for k in range(0, len(rows), 6):
        parent, packed = rows[k:k + 2]
        if rows[k + 2] // width in alias:
            require(packed >> 8 == 0, "weighted action cannot be aliased")
            continue
        i = parent // width
        out.extend([alias.get(i, i) * width, *rows[k + 1:k + 6]])
    return out


def bind(names):
    names["terminal_forward"] = _forward


def adapt(src):
    return replace_once(src,
        ("frontier = t.frontier",
         "frontier = t.frontier\n        alias = t.terminal_alias[s] if g else {}"),
        ("o = prune_own(o, live)",
         "o = prune_own(o, live)\n                    f = terminal_forward(f, alias, b)"),
        ("block(fusion_parents(f) if g else f),", "block(f),"),
        ("len(r) // 4 if g else len(f) // 5,", "len(f) // (6 if g else 5),"),
        ('"<IIff", i, ranks[n.card],', '"<IIff", i, ranks[n.card] | (alias.get(i, i) << 11),'),
        ('"<IIIfQ", i, 0, 0,', '"<IIIfQ", i, alias.get(i, i), 0,'))


def source(src):
    # 1176 physical boards fit in 11 bits. Keep the 16-byte batch stride.
    return replace_once(src,
        ("Row row = rows[blockIdx.y];",
         "Row row = rows[blockIdx.y];\n    unsigned input_slot = row.board >> 11;\n"
         "    row.board &= 2047u;"),
        ("reach += row.slot * v;", "reach += input_slot * v;"))


def _fold():
    # Word one was reserved. Word zero still selects the output slot.
    ptx = (WORKER / "kernels/fold.ptx").read_text("ascii")
    return replace_once(ptx, ("mul.lo.u32 %r5,%r4,%r1;",
                              "ld.global.u32 %r5,[%d8+4];\nmul.lo.u32 %r5,%r5,%r1;")).encode("ascii")


def prepare(engine, options, row):
    require(options.river and options.fusion and options.prune, "terminal requires G2 prune and river")
    image = _fold()
    row["terminal_fold_sha256"] = sha256(image).hexdigest()
    engine.fold_block = engine.d.function(engine.d.module_data(image), "fold_block")
