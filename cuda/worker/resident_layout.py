"""Exact turn orbits and per-bank physical export, adapted from ART8 iso.py."""
from copy import copy, deepcopy
from game import HERE, check
import e6m9
from array import array
from ctypes import c_uint as U
from itertools import permutations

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
        self.maps = maps = {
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

    def collect(self, solver, s, k, frontier, pad):
        e, d = solver.e, solver.d
        if not hasattr(self, "rows"):
            mod = d.module(HERE / "kernels" / "turn_iso.ptx")
            e.iso_collect = d.function(mod, "iso_collect")
            e.iso_flop = d.function(mod, "iso_flop")
            self.rows, self.lookups = {}, {}
        if pad not in self.rows:
            rows = array("I")
            for i, _, _ in frontier:
                rows.extend((i, solver.tree.trunk[i].edges[0][1] + pad))
            self.rows[pad] = e.upload(rows.tobytes())
        width = e.widths[s]
        if (s, k) not in self.lookups:
            lookup = array("H")
            for i in self.members[k]:
                lookup.extend(self.inverse[i][s])
            self.lookups[s, k] = e.upload(lookup.tobytes())
        return d.invocation(e.iso_collect, width, len(frontier), solver.val,
                            self.rows[pad], self.lookups[s, k],
                            U(width), U(len(self.members[k])), U(k == 0))

    def sync_flop(self, solver, s):
        e = solver.e
        offsets = self.offsets[s]
        return solver.d.invocation(
            e.iso_flop, e.widths[s], len(offsets), solver.reg[0], solver.avg[0],
            e.upload(offsets.tobytes()), e.upload(self.canonical[s].tobytes()), U(e.widths[s])
        )


def _reduce(game, tree):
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
        # never the shared decision or river reduction descriptors.
        per_group = sum({"c": 48 * 12, "s": 12, "f": 24}.get(x.kind, 0) for x in tree.group)
        tree.descriptors -= 2 * ((49 - n) * (per_group + len(tree.frontier) * 12)
                                 + 49 * 200 * len(tree.frontier))
        tree.descriptors += 8 * len(tree.frontier) + 4 * sum(map(len, o.offsets))
        tree.map_bytes = tree.map_bytes // 49 * n + 2 * (49 + 1) * sum(game.widths)
        tree.estimate += tree.state + tree.map_bytes + tree.descriptors - old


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


def _batch(tree):
    """Reuse reach and value rows across disjoint continuations of the flop.

    Each continuation is one contiguous complete subtree. Action indices and
    the physical slot numbers stay global. Only scratch indices are rebased.
    """
    starts = [tree.trunk[i].edges[0][1] - tree.ntrunk for i, _, _ in tree.frontier]
    starts.append(len(tree.group))
    lengths = [b - a for a, b in zip(starts, starts[1:])]
    check(starts[0] == 0 and min(lengths) > 0, "noncontiguous turn subtrees")
    limit = max(max(lengths), (len(tree.group) + 2) // 3)
    batches = []
    first = 0
    for j in range(1, len(starts)):
        if starts[j] - starts[first] > limit:
            batches.append((starts[first], starts[j-1], tree.frontier[first:j-1]))
            first = j-1
    batches.append((starts[first], starts[-1], tree.frontier[first:]))
    for lo, hi, _ in batches:
        check(all(lo <= child-tree.ntrunk < hi for node in tree.group[lo:hi]
                  for _, child in node.edges), "cross-batch dependency")
    saved = len(tree.group) - max(hi-lo for lo, hi, _ in batches)
    tree.n -= saved
    tree.reach_words -= saved * max(tree.widths)
    tree.workspace -= saved * 8 * max(tree.widths)
    tree.estimate -= saved * 8 * max(tree.widths)
    tree.batches = batches


def _rivers(game, tree):
    """Within each representative turn, keep one bank per river orbit.

    CPU maps still resolve every physical slot for export. The device inverse
    marks the duplicate rows dead so no two updates can touch the same cell.
    """
    o = tree.sharing
    slots = [[[] for _ in range(49)] for _ in range(2)]
    for s, slot, card, arity, _ in tree.dec:
        slots[s][card].append((slot, arity))
    tree.rivers = {}
    for k, turn in enumerate(o.cards):
        perms = [p for p in o.perms if _card(turn, p) == turn]
        if len(perms) == 1:
            continue
        cards = [r for r in game.cards if r != turn]
        mapping = [min((cards.index(_card(r, p)), p) for p in perms) for r in cards]
        skip = {i for i, (j, _) in enumerate(mapping) if i != j}
        if not skip:
            continue
        total, split, src, inv = tree.infos[k]
        index = [x[:] for x in src]
        mapped = [x[:] for x in inv]
        # Each row is contiguous. Assign offsets to live rows, then point
        # omitted rows at the corresponding slot of the canonical subtree.
        pos = 0
        for s, slot, card, arity, _ in tree.dec:
            if card-1 not in skip:
                index[s][2*slot] = pos
                pos += arity * (index[s][2*slot+1] & 65535)
        gpu = []
        for s, width in enumerate(game.widths):
            device = inv[s][:]
            lookup = array("I")
            for i, (j, p) in enumerate(mapping):
                hands = o.maps[p][s]
                lookup.extend((j << 16) | h for h in hands)
                if i == j:
                    continue
                for (a, na), (b, nb) in zip(slots[s][i+1], slots[s][j+1], strict=True):
                    check(na == nb and (index[s][2*a+1] & 65535) ==
                          (index[s][2*b+1] & 65535), "river symmetry mismatch")
                    index[s][2*a] = index[s][2*b]
                part = slice((i+1)*width, (i+2)*width)
                mapped[s][part] = array("H", (inv[s][(j+1)*width+h] for h in hands))
                device[part] = array("H", [65535])*width
            # Force identical turn policies across suit-equivalent hands
            # before the opponent sweep, including near rounding ties.
            canonical = map(min, zip(*(o.maps[p][s] for p in perms), strict=True))
            sync = array("H", (inv[s][h] for i, h in enumerate(canonical) if inv[s][i] != 65535))
            offsets = array("I")
            for slot, arity in slots[s][0]:
                offsets.extend(index[s][2*slot] + a*len(sync) for a in range(arity))
            extra = 4*(len(lookup)+len(offsets)) + 2*len(sync)
            tree.map_bytes += extra
            tree.estimate += extra
            gpu.append((device, lookup, sync, offsets))
        tree.rivers[k] = skip, gpu
        tree.infos[k] = pos, split-(total-pos), index, mapped
        tree.river_cells -= total-pos


def _private_hands(game, tree):
    """Share only hands related by permutations fixing all five board cards.

    Forward and frozen policies expand all physical lanes. Training updates
    receive a separate inverse with non-representatives disabled. Chance
    collection maps each physical hand back to its evaluated representative.
    """
    o = tree.sharing
    tree.writers = {}
    for k, (skip, gpu) in tree.rivers.items():
        turn = o.cards[k]
        cards = [r for r in game.cards if r != turn]
        total, split, index, mapped = tree.infos[k]
        pitches = [[], []]
        for s, width in enumerate(game.widths):
            inverse, lookup, _, _ = gpu[s]
            writer = inverse[:]
            for i, river in enumerate(cards):
                begin = (i+1)*width
                if i not in skip:
                    maps = [o.maps[p][s] for p in o.perms
                            if _card(turn, p) == turn and _card(river, p) == river]
                    lane = 0
                    for h, rep in enumerate(map(min, zip(*maps, strict=True))):
                        if inverse[begin+h] == 65535:
                            continue
                        if h == rep:
                            writer[begin+h] = inverse[begin+h] = lane
                            lane += 1
                        else:
                            writer[begin+h] = 65535
                            inverse[begin+h] = inverse[begin+rep]
                            lookup[i*width+h] = (i << 16) | rep
                    pitches[s].append(lane)
                else:
                    src = lookup[i*width] >> 16
                    pitches[s].append(pitches[s][src])
                for h in range(width):
                    code = lookup[i*width+h]
                    ord_, hand = code >> 16, code & 65535
                    # With three interchangeable suits, an omitted river
                    # can map to a hand which is itself non-canonical.
                    if i != ord_:
                        code = lookup[ord_*width+hand]
                        lookup[i*width+h] = code
                        hand = code & 65535
                    lane = writer[(1+ord_)*width+hand]
                    check((lane == 65535) == (mapped[s][begin+h] == 65535), "private blockers")
                    mapped[s][begin+h] = lane
            tree.writers[k, s] = writer
            tree.map_bytes += len(writer)*2
            tree.estimate += len(writer)*2
        bases = {}
        pos = 0
        for s, slot, card, arity, _ in tree.dec:
            off = index[s][2*slot]
            pitch = pitches[s][card-1] if card else index[s][2*slot+1] & 65535
            if card-1 not in skip:
                if pitch:
                    bases[off] = pos
                pos += arity*pitch
            index[s][2*slot] = bases[off] if pitch else 0
            index[s][2*slot+1] = (card << 16) | pitch
        for s, (_, _, sync, offsets) in enumerate(gpu):
            if sync:
                offsets[:] = array("I", (index[s][2*slot] + a*len(sync)
                    for side, slot, card, arity, _ in tree.dec if side == s and not card
                    for a in range(arity)))
        tree.infos[k] = pos, split-(total-pos), index, mapped
        tree.river_cells -= total-pos

    # Forward reach only needs rows at roots, chance deals and weighted
    # children. After terminal evaluation the actor can reuse that region.
    groups = getattr(tree, "batches", [(0, len(tree.group), tree.frontier)])
    rows = max(len(frontier) + sum(len(n.edges) for n in tree.group[lo:hi]
               if n.kind == "c" or (n.kind == "d" and n.seat == side))
               for lo, hi, frontier in groups for side in (0, 1))
    words = (tree.ntrunk+tree.pad+rows+3*tree.ntrunk)*max(tree.widths)
    check(words <= tree.reach_words, "reach layout overflow")
    saved = 4*(tree.reach_words-words)
    tree.reach_words = words
    tree.workspace -= saved
    tree.estimate -= saved


def _select_compact(game, base):
    # Only the river groups below mutate inverse maps, indices and scatter
    # tables. Keep the original available for an exact byte comparison.
    candidate = copy(base)
    candidate.infos = base.infos.copy()
    candidate.rivers = deepcopy(base.rivers)
    for k in candidate.rivers:
        candidate.infos[k] = deepcopy(base.infos[k])
    _private_hands(game, candidate)
    banks = 8 * sum(e6m9.words(a[0]) - e6m9.words(b[0])
                    for a, b in zip(base.infos, candidate.infos, strict=True))
    reach = base.workspace - candidate.workspace
    maps = candidate.map_bytes - base.map_bytes
    if banks + reach <= maps:
        base.selection["reason"] = "no-net-saving"
        return base
    candidate.selection = dict(reason="compact", tableBytesSaved=banks,
                               reachBytesSaved=reach, extraMapBytes=maps,
                               cellsSaved=base.river_cells-candidate.river_cells,
                               netBytesSaved=banks+reach-maps)
    return candidate


def prepare(game, physical, iso, compact, batches=False, g6=False, fused=False, river_iso=False,
            hand_iso=False, *, auto_layout=False, auto_compact=False):
    """Keep the physical tree intact for RLP validation, reader and Study."""
    physical.layouts(game.masks, game.cards)
    train = copy(physical)
    if iso:
        _reduce(game, train)
        if len(train.infos) < 49:
            train.sharing = train.iso
    if auto_layout:
        # Both preflight and solve use the actual tree and weighted suit orbits.
        # Explicit research flags keep their original strict requirements.
        g6 = max(game.widths) <= 800 and train.n < 2**21
        fused = g6 and all(len(n.edges) <= 11 for n in train.group if n.kind == "d")
        batches = hasattr(train, "sharing") and bool(train.frontier)
        river_iso = fused and batches
    if batches:
        check(hasattr(train, "sharing"), "frontier batches require active turn sharing")
        _batch(train)
    if river_iso:
        check(fused and hasattr(train, "sharing"), "river sharing requires fused reach and active turn sharing")
        _rivers(game, train)
    if auto_compact:
        check(auto_layout and compact and not hand_iso, "invalid automatic compact layout")
        train.selection = dict(reason="river-unavailable", netBytesSaved=0)
        if river_iso:
            train = _select_compact(game, train)
    if hand_iso:
        check(river_iso, "hand sharing requires river sharing")
        _private_hands(game, train)
    train.e6m9 = compact
    if compact:
        size = 8 * (train.units[0] + sum(e6m9.words(r[0]) for r in train.infos))
        train.estimate += size - train.state
        train.state = size
    check(not fused or g6, "fused reach requires G6")
    if g6:
        check(compact and max(game.widths) <= 800 and train.n < 2**21, "G6 layout unsupported")
        check(not fused or all(len(n.edges) <= 11 for n in train.group if n.kind == "d"),
              "unsupported fused arity")
        train.g6, train.fused = True, fused
        scratch = 4 * 1024 * 4 * (3 * max(game.widths) + 53)
        lookup = 4 * 1176 * sum(2*v + 27 - (v+2)//3 + 2*h
                                for h, v in (game.widths, game.widths[::-1]))
        groups = len(train.infos)
        leaf = sum({"f": 24, "s": 12}.get(n.kind, 0) for n in train.group)
        reduction = 2 * (groups-1) * leaf - groups * (49*8+48*4)
        train.descriptors -= reduction
        train.workspace -= scratch
        train.static -= lookup
        train.estimate -= scratch + lookup + reduction
    return train


def description(physical, train, iso, compact):
    extra = {}
    if hasattr(train, "writers"):
        extra["riverHandMapping"] = "exact-suits-compact-reach/1"
    if hasattr(train, "rivers"):
        extra["riverMapping"] = "exact-suits/1"
        extra["riverGroups"] = 48 * len(train.infos) - sum(len(skip) for skip, _ in train.rivers.values())
    if getattr(train, "g6", False):
        extra["showdown"] = "g6-no-rake/1"
        extra["propagation"] = "parent-fused/1" if train.fused else "edge/1"
    if hasattr(train, "batches"):
        extra["frontierBatches"] = [hi-lo for lo, hi, _ in train.batches]
    return dict(**extra, version="resident-dcfr-layout/1", turnMapping="exact-suits/1" if iso else "physical/1",
                turnGroups=len(train.infos), turnRiverStorage="e6m9-weyl/1" if compact else "fp32",
                residentTableBytes=train.state, physicalPolicyBytes=physical.state // 2,
                archiveAverageEncoding="little-endian-fp32")


def validate(game, physical, summary):
    info = summary.get("trainingLayout")
    compact = summary["algorithm"] == e6m9.ALGORITHM
    if info is None:
        check(not compact, "missing E6M9 layout")
        return
    iso = info["turnMapping"] == "exact-suits/1"
    train = prepare(game, physical, iso, compact, "frontierBatches" in info,
                    "showdown" in info, info.get("propagation") == "parent-fused/1",
                    "riverMapping" in info, "riverHandMapping" in info)
    check((iso or compact) and info == description(physical, train, iso, compact)
          and summary["gpu"]["state_bytes"] == train.state
          and summary["estimatedGpuBufferBytes"] == train.estimate, "invalid training layout")


def bank(game, train, solver, group, n):
    """Pull at most one representative bank, decoding and scattering on host."""
    e = solver.e
    if not n:
        return b""
    if not group:
        return e.pull(solver.avg[0], n)
    orbit = getattr(train, "sharing", None)
    index = group - 1
    k = orbit.indices[index] if orbit else index
    check(train.infos[k][0] == n, "turn bank size mismatch")
    ptr = solver.avg[k + 1]
    if getattr(train, "e6m9", False):
        raw = e6m9.decode(memoryview(e.pull(ptr, e6m9.words(n))).cast("B"), n)
    else:
        raw = e.pull(ptr, n)
    if orbit and game.cards[index] != orbit.cards[k]:
        import numpy as np
        return expand(game, train, index, np.frombuffer(raw, dtype="<f4"))
    return raw
