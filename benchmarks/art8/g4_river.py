"""ART8 G4 showdown. Pre-resolve inclusive prefixes and pack immutable gathers."""
from copy import copy

from fixture import replace_once, require


def _tables(hands, opp, columns):
    import numpy as np

    h, v = len(hands), len(opp)
    require(0 < min(h, v) and max(h, v) <= 800, "ART8 river width")
    index, segments, query = (np.frombuffer(c, dtype="<u4") for c in columns)
    stride = 3 * v + 53
    index = index.reshape(-1, stride)
    n = len(index)
    seg = segments.reshape(n, 53, 2)
    q = query.reshape(n, h, 6)
    start, size = seg[:, :, 0], seg[:, :, 1]
    require(index.max() < v and start.max() < stride and size.max() <= v
            and not start[:, 0].any() and (start + size).max() < stride
            and (size[:, 1:].sum(axis=1) == 2 * size[:, 0]).all()
            and (start[:, 1:] == (start + size + 1)[:, :-1]).all(), "bad river lists")

    # G3 reads three consecutive hands per lane. Padding aliases wt[v] = 0.
    words = (v + 2) // 3
    compact = np.zeros((n, words + v + 26), dtype="<u4")
    ids = np.full((n, 3 * words), v, dtype="<u4")
    ids[:, :v] = np.where(np.arange(v) < size[:, :1], index[:, 1:v+1], v)
    compact[:, :words] = ids[:, ::3] | ids[:, 1::3] << 10 | ids[:, 2::3] << 20
    # The 52 blocker lists include their own sentinels. Their prefix positions
    # are unchanged, only the physical ID stream moves and narrows to uint16.
    cols = np.arange(2*v + 52) + start[:, 1:2]
    compact.view("<u2")[:, 2*words:] = np.take_along_axis(index, cols, axis=1)
    meta = seg.copy()
    meta[:, 1:, 1] |= (start[:, 1:] - start[:, 1:2] + 2*words) << 16

    # An aligned uint4 replaces six query words plus a separate hero load.
    # Packed prefix coordinates use 12 bits each (3 * 800 + 53 < 4096).
    a = [(m & -m).bit_length() for m in hands]
    b = [m.bit_length() for m in hands]
    pos = {m: i for i, m in enumerate(opp)}
    require(all(0 < x < y <= 52 for x, y in zip(a, b)), "bad hand")
    out = np.empty((n, h, 4), dtype="<u4")
    out[:, :, 3] = [x | y << 6 | pos.get(m, v) << 12 for x, y, m in zip(a, b, hands)]
    live = q[:, :, 1] != 0
    require(q.max() < stride and not q[~live].any(), "bad river query")
    for j, card in enumerate(([0], a, b)):
        lo, hi = q[:, :, j], q[:, :, j+3]
        base = start[:, card]
        end = base + size[:, card]
        high = np.where(hi == base, end, hi - 1)
        require((~live | ((base <= lo) & (lo <= high) & (high <= end))).all(),
                "bad prefix boundary")
        if j == 0:
            # The last partial triple can round differently from warp carry.
            high = np.where(hi == 0, stride, high)
        out[:, :, j] = np.where(live, lo | high << 12, 0)
    return [x.tobytes() for x in (compact, meta, out)]


def pack(g, ranks, row):
    result = copy(ranks)
    result.lookup = [_tables(g.masks[s], g.masks[1-s], ranks.lookup[s]) for s in (0, 1)]
    saved = sum(len(old) - len(new) for before, after in zip(ranks.lookup, result.lookup)
                for old, new in zip(before, after))
    require(saved > 0, "packed tables exceed original plan")
    row["river_lookup_bytes_saved"] = saved
    return result


def source(src):
    return replace_once(src,
        ("sum[3 * RIVER_WIDTH + 53]", "sum[3 * RIVER_WIDTH + 54]"),
        ("total[0] = carry;", "total[0] = carry;\n                sum[3 * v + 53] = carry;"),
        ("float wt[RIVER_WIDTH];", "float wt[RIVER_WIDTH + 1];"),
        ("unsigned start[53], positive[53];", "unsigned positive[53];"),
        ("idx += row.board * (3 * v + 53);", "idx += row.board * ((v + 2) / 3 + v + 26);"),
        ("query += row.board * h * 6;", "query += row.board * h * 4;"),
        ("bool active = false;", "if (!t) wt[v] = 0;\n    bool active = false;"),
        ("""float a = p <= n ? wt[idx[p]] : 0;
                float b = p + 1 <= n ? wt[idx[p + 1]] : 0;
                float c = p + 2 <= n ? wt[idx[p + 2]] : 0;""",
         """unsigned ids = p <= n ? idx[k / 3 + t] : v * 0x100401u;
                float a = wt[ids & 1023u];
                float b = wt[(ids >> 10) & 1023u];
                float c = wt[ids >> 20];"""),
        ("start[list] = s.x;", """const unsigned short *list_ids =
                reinterpret_cast<const unsigned short *>(idx) + (s.y >> 16);
            s.y &= 65535u;"""),
        ("wt[idx[s.x + k]]", "wt[list_ids[k]]"),
        ("""const uint2 *q = reinterpret_cast<const uint2 *>(query) + 3 * hand;
            uint2 lo = q[0], mid = q[1], hi = q[2];
            const unsigned *f = hero + 3 * hand;
            unsigned a = f[0] + 1, b = f[1] + 1;
            double same = f[2] < v ? wt[f[2]] : 0;""",
         """uint4 q = reinterpret_cast<const uint4 *>(query)[hand];
            unsigned a = q.w & 63u, b = (q.w >> 6) & 63u;
            double same = wt[q.w >> 12];"""),
        ("if (lo.y &&", "if (q.y &&"),
        ("""// q[3:6] point at the first stronger opponent or the list's
                // sentinel if none. Prefix before that opponent includes ties.""",
         "// Both endpoints are inclusive prefix indices, resolved on the host."),
        ("""double high = mid.y ? sum[mid.y - 1] : total[0];
                double high_a = hi.x != start[a] ? sum[hi.x - 1] : total[a];
                double high_b = hi.y != start[b] ? sum[hi.y - 1] : total[b];""",
         """double high = sum[q.x >> 12];
                double high_a = sum[q.y >> 12];
                double high_b = sum[q.z >> 12];"""),
        ("sum[lo.x]", "sum[q.x & 4095u]"),
        ("sum[lo.y]", "sum[q.y & 4095u]"),
        ("sum[mid.x]", "sum[q.z & 4095u]"))
