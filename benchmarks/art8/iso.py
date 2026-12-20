"""Exact weighted suit orbits for ART8. Only turn groups are shared.

Call plan(game, tree) before changing state precision. Apply adapt() to
the benchmark Solver source. Both Engine.cards and all river deals stay
physical. The production worker and archive format are unchanged.
"""

from array import array
from ctypes import c_uint as U
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _card(c, p):
    return (c & ~3) + p[c & 3]


def _mask(m, p):
    return (1 << _card((m & -m).bit_length() - 1, p)) | (1 << _card(m.bit_length() - 1, p))


def _symmetries(game):
    # Compare the original weights, before any FP32 conversion. A missing
    # hand or a one-bit weight difference on either side vetoes a permutation.
    ranges = [dict(zip(h, w, strict=True)) for h, w in zip(game.masks, game.weights, strict=True)]
    for p in permutations(range(4)):
        if any(_card(c, p) != c for c in game.board):
            continue
        if all(r.get(_mask(m, p)) == w for r in ranges for m, w in r.items()):
            yield p


class Orbits:
    def __init__(self, game):
        self.perms = list(_symmetries(game))
        positions = [{m: i for i, m in enumerate(ms)} for ms in game.masks]
        # Permutations always map physical -> representative, including
        # blockers, both private hands, and the river on policy expansion.
        maps = {
            p: [array("H", (pos[_mask(m, p)] for m in ms))
                for pos, ms in zip(positions, game.masks, strict=True)]
            for p in self.perms
        }
        self.canonical = [
            array("H", map(min, zip(*(v[s] for v in maps.values()), strict=True)))
            for s in range(2)
        ]
        self.cards, self.indices, self.inverse, self.suits = [], [], [], []
        self.members = []
        for i, c in enumerate(game.cards):
            rep, p = min((_card(c, p), p) for p in self.perms)
            if c == rep:
                self.cards.append(c)
                self.members.append([])
            k = self.cards.index(rep)
            self.indices.append(k)
            self.members[k].append(i)
            self.inverse.append(maps[p])
            self.suits.append(p)

    def collect(self, solver, s, k):
        e, t, d = solver.e, solver.tree, solver.d
        if k == 0 and s == 0:
            mod = d.module_data(e.iso_image)
            e.iso_collect = d.function(mod, "iso_collect")
            e.iso_flop = d.function(mod, "iso_flop")
            rows = array("I")
            for i, _, _ in t.frontier:
                rows.extend((i, t.trunk[i].edges[0][1] + t.pad))
            solver.iso_rows = e.upload(rows.tobytes())
        width = e.widths[s]
        lookup = array("H")
        for i in self.members[k]:
            lookup.extend(self.inverse[i][s])
        return d.invocation(e.iso_collect, width, len(t.frontier), solver.val,
                            solver.iso_rows, e.upload(lookup.tobytes()),
                            U(width), U(len(self.members[k])), U(k == 0))

    def sync_flop(self, solver, s):
        e = solver.e
        offsets = self.offsets[s]
        return solver.d.invocation(
            e.iso_flop, e.widths[s], len(offsets), solver.reg[0], solver.avg[0],
            e.upload(offsets.tobytes()), e.upload(self.canonical[s].tobytes()), U(e.widths[s])
        )


def plan(game, tree):
    """Build full CPU layouts once, keep only representative GPU banks."""
    if hasattr(tree, "iso") or game.cards != [i for i in range(52) if i not in game.board]:
        raise ValueError("plan once on the physical deck")
    if not hasattr(tree, "infos"):
        tree.layouts(game.masks, game.cards)
    if len(tree.infos) != 49 or tree.state != 8 * (tree.turn_cells + tree.river_cells):
        raise ValueError("expected physical FP32 layout")
    o = tree.iso = Orbits(game)
    o.full_infos = tree.infos
    n = len(o.cards)
    if n < 49:
        o.offsets = [array("I"), array("I")]
        for node in tree.trunk:
            if node.kind == "d":
                width = game.widths[node.seat]
                o.offsets[node.seat].extend(node.offset + a * width for a in range(len(node.edges)))
        old = tree.state + tree.map_bytes + tree.descriptors
        tree.infos = [o.full_infos[game.cards.index(c)] for c in o.cards]
        tree.turn_cells = tree.units[0] + sum(r[0] - r[1] for r in tree.infos)
        tree.river_cells = sum(r[1] for r in tree.infos)
        tree.state = 8 * (tree.turn_cells + tree.river_cells)
        # Retain the worker's padding bounds. Only remove per-group descriptors,
        # never the shared decision or river reduction descriptors. The ART8
        # showdown row is 16 bytes, compared to the worker's 12-byte minimum.
        per_group = sum({"c": 48 * 12, "s": 12, "f": 24}.get(x.kind, 0) for x in tree.group)
        tree.descriptors -= 2 * ((49 - n) * (per_group + len(tree.frontier) * 12)
                                 + 49 * 200 * len(tree.frontier))
        tree.descriptors += 8 * len(tree.frontier) + 4 * sum(map(len, o.offsets))
        tree.map_bytes = tree.map_bytes // 49 * n + 2 * (49 + 1) * sum(game.widths)
        tree.estimate += tree.state + tree.map_bytes + tree.descriptors - old
    return dict(iso_turn_groups=n, iso_permutations=len(o.perms),
                iso_training_nodes=len(tree.trunk) + n * len(tree.group),
                iso_fp32_MiB=tree.estimate / 2**20, iso_state_MiB=tree.state / 2**20)


def adapt(src):
    """Patch just the group schedule, turn-to-flop collection and trunk update."""
    edits = [
        ("for k, c in enumerate(e.cards):",
         "orbit = getattr(tree, 'iso', None)\n"
         "            for k, c in enumerate(orbit.cards if orbit else e.cards):"),
        ("if g and t.trunk:\n            # Same local slots",
         "if g and t.trunk and len(t.infos) < 49:\n"
         "            bw.append(t.iso.collect(self, s, g - 1))\n"
         "        elif g and t.trunk:\n            # Same local slots"),
        ("seq.extend(back + upd)",
         "seq.extend(back + upd)\n"
         "            if orbit and len(orbit.cards) < 49:\n"
         "                seq.append(orbit.sync_flop(self, s))"),
    ]
    for old, new in edits:
        if src.count(old) != 1:
            raise ValueError(f"unexpected Solver contract {old!r}")
        src = src.replace(old, new)
    return src


def expand(game, tree, index, raw):
    """Expand one representative FP32 bank to physical game.cards[index].

    For every public turn line the template has 48 identical river subtrees.
    Grouping slots by deal ordinal preserves their order within each subtree
    and across lines, including distinct lines with equal pots.
    """
    import numpy as np

    o = tree.iso
    if not 0 <= index < 49:
        raise IndexError(index)
    k, c = o.indices[index], game.cards[index]
    n, _, src, smap = tree.infos[k]
    m, _, dst, dmap = o.full_infos[index]
    if n != m or raw.dtype != np.float32 or raw.shape != (n,):
        raise ValueError("expected representative FP32 bank")
    if c == o.cards[k]:
        return raw
    source_cards = [r for r in game.cards if r != o.cards[k]]
    source_ord = [0] + [
        1 + source_cards.index(_card(r, o.suits[index])) for r in game.cards if r != c
    ]
    result = np.empty_like(raw)
    slots = [[[] for _ in range(49)] for _ in range(2)]
    for s, slot, card, arity, _ in tree.dec:
        slots[s][card].append((slot, arity))
    for s, width in enumerate(game.widths):
        for target, source in enumerate(source_ord):
            live = np.asarray(dmap[s])[target * width:(target + 1) * width] != 65535
            hands = np.asarray(o.inverse[index][s])[live]
            order = np.asarray(smap[s])[source * width:(source + 1) * width][hands]
            pitch = len(order)
            if not pitch:
                continue
            if not np.array_equal(np.sort(order), np.arange(pitch)):
                raise ValueError("inconsistent blocker permutation")
            for (i, a), (j, b) in zip(slots[s][target], slots[s][source], strict=True):
                if a != b:
                    raise ValueError("river action order")
                left, right = dst[s][2 * i], src[s][2 * j]
                data = raw[right:right + a * pitch].reshape(a, pitch)
                result[left:left + a * pitch] = data[:, order].ravel()
    return result


def image(folder):
    from emit import compile_source
    return compile_source((HERE / "iso.cu").read_text("ascii"), folder.resolve()).encode("ascii")


if __name__ == "__main__":
    import argparse
    import sys
    from hashlib import sha256

    sys.path.insert(0, str(HERE.parent / "profiling"))
    from emit import LIB

    parser = argparse.ArgumentParser(description="Build the ART8 suit reduction kernels offline")
    parser.add_argument("--bin", type=Path, default=LIB)
    opts = parser.parse_args()
    code = image(opts.bin)
    print(sha256(code).hexdigest())
