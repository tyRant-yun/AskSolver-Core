"""Align E6M9 action rows to 32-byte sectors and preserve physical hand lanes."""
from array import array

from fixture import replace_once, require
from state import words


def _pitch(width):
    return (width + 15) & ~15


def layout(g, t, row):
    # Keep the original infos for the independent physical replay. Each
    # representative uploads an identically sized mapper and inverse table.
    sides = [array("I", [0]) * (2 * slots) for slots in t.slots]
    cells = 0
    for river in (True, False):
        for seat, slot, ordinal, count, _ in t.dec:
            if bool(ordinal) != river:
                continue
            pitch = _pitch(g.widths[seat])
            sides[seat][2 * slot] = cells
            sides[seat][2 * slot + 1] = (ordinal << 16) | pitch
            cells += count * pitch
        if river:
            split = cells
    require(cells < 2**31, "aligned bank overflow")
    t.aligned_infos = []
    for _, _, _, maps in t.infos:
        inverse = [array("H", (65535 if x == 65535 else i % width
                               for i, x in enumerate(m)))
                   for width, m in zip(g.widths, maps, strict=True)]
        t.aligned_infos.append((cells, split, sides, inverse))

    previous = 8 * (t.units[0] + sum(words(n) for n, *_ in t.infos))
    require(t.state == previous, "alignment requires two compact banks")
    extra = 8 * (words(cells) * len(t.infos) + t.units[0]) - previous
    require(extra >= 0, "aligned state shrank")
    t.estimate += extra
    t.state += extra
    row.update(aligned_extra_bytes=extra, aligned_cells=cells * len(t.infos))


def adapt(src):
    return replace_once(src, ("for n, _, index, inverse in tree.infos:",
                              "for n, _, index, inverse in tree.aligned_infos:"))


def _selectors(t):
    # A host-only lookup for replay. Each 16-cell sector chooses a mask
    # from its seat and board. Iterate in Tree.layouts' compact row order.
    import numpy as np
    blocks = [_pitch(w) // 16 for w in t.widths]
    selectors = array("H")
    for river in (True, False):
        for seat, _, ordinal, count, _ in t.dec:
            if bool(ordinal) != river:
                continue
            first = 49 * blocks[0] * seat + ordinal * blocks[seat]
            selectors.extend(array("H", range(first, first + blocks[seat])) * count)
    return np.frombuffer(selectors, dtype="<u2")


def restore(t, k, encoded):
    """Discard alignment padding and blocked cells before decode and iso.expand."""
    import numpy as np
    require(encoded.dtype == np.dtype("<u2") and encoded.shape == (t.aligned_infos[k][0],),
            "unexpected aligned bank")
    if not hasattr(t, "sector_selectors"):
        t.sector_selectors = _selectors(t)
    masks = []
    for width, inverse in zip(t.widths, t.infos[k][3], strict=True):
        live = np.zeros((49, _pitch(width)), dtype=bool)
        live[:, :width] = np.asarray(inverse).reshape(49, width) != 65535
        masks.append(live.reshape(-1, 16))
    keep = np.concatenate(masks)[t.sector_selectors].ravel()
    result = encoded[keep]
    require(len(result) == t.infos[k][0], "wrong number of compact cells")
    return result
