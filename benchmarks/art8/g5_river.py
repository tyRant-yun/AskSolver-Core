"""G5 river: materialize only G4 prefixes addressed by this board's queries."""
from copy import copy

from fixture import replace_once, require


def _compact(h, v, lookup):
    import numpy as np

    ids, segments, query = lookup
    words = (v + 2) // 3
    old = np.frombuffer(ids, "<u4").reshape(-1, words + v + 26)
    n = len(old)
    rows = np.arange(n)[:, None]
    seg = np.frombuffer(segments, "<u4").reshape(n, 53, 2).copy()
    q = np.frombuffer(query, "<u4").reshape(n, h, 4).copy()
    low = q[:, :, :3] & 4095
    high = q[:, :, :3] >> 12
    carry = 3*v + 53
    # Keep every list's zero sentinel, including empty lists. In particular
    # a live query's first blocker field must never become the dead code 0.
    start = seg[:, 1:, 0].copy()
    used = np.zeros((n, carry+1), dtype=bool)
    used[rows, start] = True
    for keys in (low, high):
        used[rows, keys.reshape(n, -1)] = True
    used[:, 0] = used[:, carry] = False
    offsets = 1 + used.cumsum(axis=1, dtype=np.uint32)
    capacity = int(offsets.max()) + 1
    require(capacity < 4096, "river prefix capacity")
    offsets[:, 0] = 0
    offsets[:, carry] = 1
    q[:, :, :3] = offsets[rows[:, :, None], low] | (offsets[rows[:, :, None], high] << 12)

    # Each packed global triple gains one word with three 10-bit destinations.
    # Zero means no write. Interleave the words into aligned uint2 loads.
    packed = np.zeros((n, 2*words + v + 26 + (v & 1)), dtype="<u4")
    pos = np.arange(1, 3*words + 1)
    dst = np.where(used[:, pos] & (pos <= seg[:, :1, 1]), offsets[:, pos], 0)
    require(dst.max() < 1024, "river global prefix")
    packed[:, :2*words:2] = old[:, :words]
    packed[:, 1:2*words:2] = dst[:, ::3] | dst[:, 1::3] << 10 | dst[:, 2::3] << 20

    # Each blocker list has <=51 hands. The six free bits of its uint16 IDs
    # hold a local destination, relative to the remapped list sentinel.
    for card in range(1, 53):
        base, info = seg[:, card, 0], seg[:, card, 1]
        length = info & 65535
        require(length.max() <= 51, "river blocker length")
        k = np.arange(1, int(length.max()) + 1)
        i, j = np.nonzero(k <= length[:, None])
        p = base[i] + j + 1
        sentinel = offsets[np.arange(n), base]
        local = np.where(used[i, p], offsets[i, p] - sentinel[i], 0)
        loc = (info[i] >> 16) + j + 1
        packed.view("<u2")[i, loc + 2*words] = old.view("<u2")[i, loc] | local << 10
        base[:] = sentinel
        info[:] += 2*words << 16
    return [a.tobytes() for a in (packed, seg, q)], capacity


def pack(g, ranks, row):
    result = copy(ranks)
    tables = [_compact(g.widths[s], g.widths[1-s], ranks.lookup[s]) for s in (0, 1)]
    result.lookup = [t[0] for t in tables]
    g.river_capacity = max(t[1] for t in tables)
    extra = sum(len(new[0]) - len(old[0]) for new, old in zip(result.lookup, ranks.lookup))
    require(extra <= row["river_lookup_bytes_saved"], "river tables exceed admission plan")
    row["river_lookup_bytes_saved"] -= extra
    row.update(river_prefix_slots=g.river_capacity,
               river_prefix_slots_g4=3*max(g.widths) + 54,
               river_prefix_extra_bytes=extra)
    return result


def source(src, g):
    return replace_once(src,
        ("sum[3 * RIVER_WIDTH + 54]", f"sum[{g.river_capacity}]"),
        ("((v + 2) / 3 + v + 26)", "(2 * ((v + 2) / 3) + v + 26 + (v & 1))"),
        ("unsigned ids = p <= n ? idx[k / 3 + t] : v * 0x100401u;",
         """uint2 pair = p <= n ? reinterpret_cast<const uint2 *>(idx)[k / 3 + t]
                                    : uint2{v * 0x100401u, 0};
                unsigned ids = pair.x;
                unsigned i0 = pair.y & 1023u, i1 = (pair.y >> 10) & 1023u, i2 = pair.y >> 20;"""),
        ("if (p <= n) sum[p]", "if (i0) sum[i0]"),
        ("if (p + 1 <= n) sum[p + 1]", "if (i1) sum[i1]"),
        ("if (p + 2 <= n) sum[p + 2]", "if (i2) sum[i2]"),
        ("sum[3 * v + 53] = carry;", "sum[1] = carry;"),
        ("float w = wt[list_ids[k]];", "unsigned entry = list_ids[k];\n                float w = wt[entry & 1023u];"),
        ("sum[s.x + k] = x;", "if (entry >> 10) sum[s.x + (entry >> 10)] = x;"))


def report_reuse():
    """One turn group reuses its local slot numbers, never another group's data."""
    from collections import Counter
    from types import SimpleNamespace
    from backend import layout
    from fixture import configuration, read_pack

    options = SimpleNamespace(iso=True, compact=True, g3_terminal=True, g4_schedule=True)
    games = read_pack()
    for key in ("3BP1", "BIG2", "SRP1"):
        g, t, row = configuration(key, games)
        layout(g, t, row, options)
        require(not any(n.kind == "s" for n in t.trunk), "unexpected trunk showdown")
        for seat, alias in enumerate(t.terminal_alias):
            counts = Counter((n.card, alias.get(i, i))
                             for i, n in enumerate(t.group, t.ntrunk + t.pad) if n.kind == "s")
            require(all(c >= 0 for c, _ in counts), "missing river")
            groups = len(t.infos)
            print(key, seat, dict(groups=groups, rows=groups * counts.total(),
                                  distinct=groups * len(counts), max_uses=max(counts.values())))


if __name__ == "__main__":
    report_reuse()
