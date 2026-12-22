"""Bounded, ordered RLP export. CUDA calls stay on the owning thread."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from hashlib import sha256

import numpy as np

import audit
import e6m9
from game import check
from resident_layout import _card


class Decoder:
    def __init__(self, game, train, ranks):
        self.game, self.train = game, train
        self.orbit = getattr(train, "sharing", None)
        self.decode = np.frombuffer(e6m9._table(), dtype=np.float32)
        self.expand = ranks.lib.expand_average
        p, i = C.c_void_p, C.c_int
        self.expand.argtypes = [p, p, p, i, i, p, i, p, i]
        self.slots = []
        for seat in (0, 1):
            by_card = [[] for _ in range(49)]
            for s, slot, card, arity, _ in train.dec:
                if s == seat:
                    by_card[card].append((slot, arity))
            self.slots.append([np.asarray(rows, dtype="<u4").reshape(-1, 2) for rows in by_card])

    def mapping(self, index, k, dense=None):
        o, g = self.orbit, self.game
        _, _, src, smap = self.train.infos[k]
        if o:
            _, _, dst, dmap = o.full_infos[index]
            cards = [r for r in g.cards if r != o.cards[k]]
            ordinals = [0] + [1 + cards.index(_card(r, o.suits[index])) for r in g.cards
                              if r != g.cards[index]]
        else:
            dst, dmap, ordinals = src, smap, range(49)
        runs, perms, offset = [], [], 0
        for s, width in enumerate(g.widths):
            left = np.asarray(dst[s]).reshape(-1, 2)
            right = np.asarray(src[s]).reshape(-1, 2)
            live = np.asarray(dmap[s]).reshape(-1, width) != 65535
            permutation = np.asarray(o.inverse[index][s]) if o else np.arange(width)
            mapped = np.asarray(smap[s]).reshape(-1, width)
            for target, source in enumerate(ordinals):
                order = mapped[source, permutation]
                valid = order[live[target]]
                pitch = int(valid.max())+1 if len(valid) else 0
                check((pitch == len(valid) or hasattr(self.train, "writers")) and
                      np.array_equal(np.unique(valid), np.arange(pitch)), "bad blocker permutation")
                if dense is None:
                    order = valid
                else:
                    check(np.all(order[~live[target]] == 65535), "invalid dead hand")
                n = len(order)
                if not n:
                    continue
                a, b = self.slots[s][target], self.slots[s][source]
                check(np.array_equal(a[:, 1], b[:, 1]), "river action mismatch")
                check(np.all((right[b[:, 0], 1] & 65535) == pitch), "bad source pitch")
                rows = np.empty((len(a), 6), dtype="<u4")
                rows[:, 5] = pitch
                rows[:, 0] = (left[a[:, 0], 0] if dense is None else dense[s][a[:, 0]])
                rows[:, 1] = right[b[:, 0], 0]
                rows[:, 2], rows[:, 3], rows[:, 4] = offset, n, a[:, 1]
                runs.append(rows)
                perms.append(order)
                offset += n
        return np.concatenate(runs), np.concatenate(perms)

    def physical(self, raw, index, k, offsets, length):
        """Fuse decoding, both suit permutations and blocker padding."""
        if not length:
            return np.empty(0, dtype="<f4")
        runs, order = self.mapping(index, k, offsets)
        data = np.empty(length, dtype="<f4")
        check(self.expand(data.ctypes.data, raw.buffer_info()[0], self.decode.ctypes.data,
                          length, self.train.infos[k][0], runs.ctypes.data, len(runs),
                          order.ctypes.data, len(order)), "bad direct scatter")
        return data

    def run(self, raw, n, index, k):
        if index < 0 or not n:
            data = raw
        else:
            data = np.empty(n, dtype="<f4")
            runs = order = None
            if self.orbit and (self.game.cards[index] != self.orbit.cards[k]
                               or k in getattr(self.train, "rivers", {})):
                runs, order = self.mapping(index, k)
            check(self.expand(data.ctypes.data, raw.buffer_info()[0], self.decode.ctypes.data, n,
                              self.train.infos[k][0],
                              runs.ctypes.data if runs is not None else None,
                              len(runs) if runs is not None else 0,
                              order.ctypes.data if order is not None else None,
                              len(order) if order is not None else 0), "bad export scatter")
        return data, sha256(data).hexdigest()


def write(fp, game, physical, train, ranks, solver, poll, rounds):
    decoder = Decoder(game, train, ranks)
    hashes, pending = [], deque()

    def decode(raw, n, index, k):
        data, checksum = decoder.run(raw, n, index, k)
        audit.validate_bank(ranks, data, n, rounds)
        return data, checksum

    with ThreadPoolExecutor(2) as pool:
        for group, n in enumerate(audit.bank_sizes(physical)):
            poll()
            index = group-1
            k = decoder.orbit.indices[index] if group and decoder.orbit else index
            size = train.infos[k][0] if group else n
            check(size == n or k in getattr(train, "rivers", {}), "turn bank size mismatch")
            raw = solver.e.pull(solver.avg[k+1], e6m9.words(size) if group else n) if n else b""
            pending.append(pool.submit(decode, raw, n, index, k))
            del raw
            while len(pending) >= 2 or (group == 49 and pending):
                data, checksum = pending.popleft().result()
                check(fp.write(data) == memoryview(data).nbytes, "short policy write")
                hashes.append(checksum)
                del data
    return hashes


def verify(fp, tree, ranks, hashes, rounds, poll):
    def validate(data, checksum):
        check(sha256(data).hexdigest() == checksum, "policy checksum mismatch")
        check(ranks.lib.valid_bank(data.ctypes.data, len(data), rounds), "invalid average policy")

    pending = deque()
    with ThreadPoolExecutor(2) as pool:
        for n, checksum in zip(audit.bank_sizes(tree), hashes, strict=True):
            poll()
            data = np.fromfile(fp, "<f4", n)
            check(len(data) == n, "short policy bank")
            pending.append(pool.submit(validate, data, checksum))
            del data
            if len(pending) == 2:
                pending.popleft().result()
        while pending:
            pending.popleft().result()
