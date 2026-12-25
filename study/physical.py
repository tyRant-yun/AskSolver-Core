"""Address S3 through the same node, page and report API as S2."""
from array import array
from collections import OrderedDict
from contextlib import contextmanager
from hashlib import sha256
import struct
from threading import RLock

import numpy as np

from . import codec
from .capacity import directory, FORMAT, MIB, check_physical_block_size
from .replay import Layout, Replay
from .store import _check
from .stream_reader import StreamStudy


_HASH_CHUNK = 1 << 20
# The two caches share the previous decoded-bank retention budget.
_CACHE_BYTES = 32*MIB


class PhysicalBlocks:
    def __init__(self, path, digest):
        self.fp = open(path, "rb", buffering=0)
        self.lock = RLock()
        self.cache = OrderedDict()
        self.used = 0
        self.policy_cache = OrderedDict()
        self.policy_used = 0
        self.temporary_policy = None
        self.policy_sessions = 0
        try:
            obj, end, self.digest = directory(self.fp, digest)
            self.meta = obj["meta"]
            self.mode = obj["storageMode"]
            layout = obj["layout"]
            self.current = layout == "current-1"
            self.adaptive = layout == "physical-2"
            self.corrections = codec.LEGACY_CORRECTIONS
            if layout == "physical-3":
                _check(self.mode == "standard" and self.meta.get("strategyEncoding") ==
                       "river-positive-simplex/1", "unknown Standard stream")
                self.corrections = codec.STANDARD_CORRECTIONS
            elif self.adaptive:
                _check(self.mode == "compact" and self.meta.get("strategyEncoding") ==
                       "river-positive-simplex/2", "unknown Compact stream")
            else:
                _check(self.current or layout == "physical", "bad physical layout")
            _check(self.meta["storage"] == FORMAT and
                   self.mode == self.meta["storageMode"], "bad physical layout")
            self.index = {}
            offset = 8
            for group, river, length, checksum in obj["blocks"]:
                _check(all(type(n) is int for n in (group, river, length)) and
                       0 <= group <= 49 and 0 <= river <= (48 if group else 0)
                       and (group, river) not in self.index
                       and isinstance(checksum, str) and len(checksum) == 64, "bad S3 block")
                check_physical_block_size(length)
                self.index[group, river] = offset, length, checksum
                offset += length
            count = (49 if len(self.meta["spec"]["board"]) == 4 else 1) if self.current else 2402
            _check(offset == end and len(self.index) == count, "missing block or trailing bytes")
        except BaseException:
            self.fp.close()
            raise

    def bind(self, game, tree):
        _check(self.current == (len(game.board) > 3), "layout and start street disagree")
        if self.current:
            _check(set(self.index) == {(i,0) for i in range(tree.groups+1)}, "bad current banks")
        self.game, self.tree = game, tree
        self.width = sum(tree.widths)
        self.geometry = []
        for nodes in (tree.trunk, tree.group):
            counts, slots = [0]*49, [0]*49
            locations, actions = [], {}
            offset = 0
            for n in nodes:
                c = n.card + 1
                locations.append((c, counts[c]))
                counts[c] += 1
                if n.kind == "d":
                    actions[offset] = c, slots[c]
                    size = len(n.edges) * tree.widths[n.seat]
                    slots[c] += size
                    offset += size
            self.geometry.append((locations, actions, counts, slots))
        self.slice = self.replay = None
        self.policy_context = None
        self.policy_nodes = None

    def size(self, group, name):
        trunk = group == 0
        if name == "values":
            return 2*self.width*len(self.tree.trunk if trunk else self.tree.group)
        return self.tree.units[int(not trunk)]

    def _raw(self, key):
        pos, size, checksum = self.index[key]
        with self.lock:
            self.fp.seek(pos)
            data = self.fp.read(size)
        _check(len(data) == size and sha256(data).hexdigest() == checksum, "corrupt S3 block")
        return data

    def verify(self, check=None):
        with self.lock:
            directory(self.fp, self.digest)
        scratch = None
        for key, (pos, size, checksum) in self.index.items():
            if check:
                check()
            if size <= _HASH_CHUNK:
                self._raw(key)
                continue
            # Checksum-only verification must not retain a whole legal 128 MiB
            # block merely to hash it. Share one buffer between large blocks.
            if scratch is None:
                scratch = memoryview(bytearray(_HASH_CHUNK))
            digest = sha256()
            remaining = size
            with self.lock:
                self.fp.seek(pos)
                while remaining:
                    chunk = scratch[:min(remaining, _HASH_CHUNK)]
                    _check(self.fp.readinto(chunk) == len(chunk), "corrupt S3 block")
                    digest.update(chunk)
                    remaining -= len(chunk)
            _check(digest.hexdigest() == checksum, "corrupt S3 block")
        return True

    def verify_semantic(self, check=None):
        # Read back each block with its geometry; discard the previous cache
        # so dependent front blocks cannot hide a changed source.
        with self.lock:
            directory(self.fp, self.digest)
            self._clear_cache()
            # The root and one turn parent are retained for this verification
            # pass, independent of the interactive LRU's single-block limit.
            # This avoids 48 repeated parent decodes per group on large trees.
            def validated(key, parent=None):
                if check:
                    check()
                policy, values, actions = self._decode(*key, parent_policy=parent)
                _check(all(np.isfinite(x).all() for x in (policy, values, actions))
                       and np.all(policy >= 0), "invalid decoded S3 plane")
                equity = values.reshape(-1, 2, self.width)[:, 1]
                # Native replay clamps equities; bounded codec corrections do too.
                _check(np.min(equity, initial=0) >= 0 and np.max(equity, initial=1) <= 1, "decoded equity outside [0, 1]")
                return policy

            top = validated((0, 0))
            if self.tree.groups:
                self.slice = Layout(self.tree) if self.current else Layout(self.tree, river=1)
                self.replay = Replay(self.game, self.tree, top)
            del top
            try:
                for group in range(1, self.tree.groups + 1):
                    parent = validated((group, 0))
                    if not self.current:
                        for river in range(1, 49):
                            validated((group, river), parent)
                    del parent
            finally:
                self.slice = self.replay = None
            return True

    @staticmethod
    def _unpack_dense_policy(data, size):
        raw = codec.unpack(data, size * 4)
        _check(len(raw) == size * 4, "wrong policy length")
        return codec.unshuffle(raw, "<f4")

    def policy_for_quality(self, group, river, layout):
        # Flop-start Full river blocks store only physical FP32 policy. The
        # quality pass already replays the complete bank for EV and BR; no
        # display planes, residuals or parent reach are needed to read it.
        if not (self.mode == "full" and not self.current and river):
            return self._block(group, river)[0]
        _, _, counts, slots = self.geometry[1]
        size = slots[river]
        _check(size == len(layout.slots[river]) and counts[river] == len(layout.rows[river]),
               "river shape mismatch")
        return self._unpack_dense_policy(self._raw((group, river)), size)

    def _compressed_policy(self, group, river, data, size):
        """Read the exact existing river codec without a Replay or full Layout."""
        if self.mode == "full":
            return self._unpack_dense_policy(data, size), None
        _check(len(data) >= 4, "short policy")
        length, = struct.unpack_from("<I", data)
        if self.adaptive and not length:
            _check(len(data) > 6, "short reference")
            key = data[4], data[5]
            _check(key in self.index and key[1] and
                   self.index[key][0] < self.index[group, river][0], "bad reference")
            src = self._raw(key)
            n, = struct.unpack_from("<I", src)
            _check(0 < n < len(src)-4, "invalid policy owner")
            code, length = src[4:4+n], 2
        else:
            _check(0 < length < len(data)-4, "bad policy size")
            code = data[4:4+length]
        if self.policy_context is None:
            self.policy_context = codec.PolicyCodecContext(self.game)
            # The native policy_codec walks decisions in physical template order
            # and consumes only kind/actor/count. No edge, value or slot arrays.
            self.policy_nodes = np.asarray(
                [(ord(n.kind), n.seat, 0, 0, 0, len(n.edges), 0, 0)
                 for n in self.tree.group if n.card == 0 and n.kind == "d"],
                dtype="<i4").reshape(-1, 8)
        policy = np.zeros(size, "<f4")
        codec.policy(self.policy_context, group, river, self.policy_nodes, policy,
                     "compact-v2" if self.adaptive else self.mode, code)
        return policy, length

    def _policy_decode(self, group, river):
        data = self._raw((group, river))
        _, _, counts, slots = self.geometry[int(bool(group))]
        size = slots[river]
        if self.current and group:
            return self._unpack_dense_policy(data, size)
        if not river:
            # Historical front frames interleave all planes in one hashed zstd
            # frame; decompression is bounded by geometry. Unshuffle ONLY policy.
            total = counts[river]*2*self.width
            n = (2*size+total)*4
            raw = memoryview(codec.unpack(data, n))
            _check(len(raw) == n, "wrong front block length")
            return codec.unshuffle(raw[:4*size], "<f4")
        return self._compressed_policy(group, river, data, size)[0]

    def _evict_for(self, size):
        # Preserve the bounded cache on an oversized temporary decode.
        if size > _CACHE_BYTES:
            return False
        while self.policy_cache and self.used + self.policy_used + size > _CACHE_BYTES:
            _, old = self.policy_cache.popitem(last=False)
            self.policy_used -= old.nbytes
        while self.cache and self.used + self.policy_used + size > _CACHE_BYTES:
            _, old = self.cache.popitem(last=False)
            self.used -= sum(a.nbytes for a in old)
        return True

    @contextmanager
    def policy_session(self):
        # The caller owns one transient oversize policy bank, only while
        # projecting one strategy request. No oversize cross-request retention.
        with self.lock:
            self.policy_sessions += 1
            try:
                yield
            finally:
                self.policy_sessions -= 1
                if not self.policy_sessions:
                    self.temporary_policy = None

    def _policy_block(self, group, river):
        key = group, river
        if self.temporary_policy is not None:
            if self.temporary_policy[0] == key:
                return self.temporary_policy[1]
            self.temporary_policy = None
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key][0]
        if key in self.policy_cache:
            self.policy_cache.move_to_end(key)
            return self.policy_cache[key]
        block = self._policy_decode(group, river)
        if self._evict_for(block.nbytes):
            self.policy_cache[key] = block
            self.policy_used += block.nbytes
        elif self.policy_sessions:
            self.temporary_policy = (key, block)
        return block

    def _decode(self, group, river, *, parent_policy=None):
        data = self._raw((group, river))
        _, _, counts, slots = self.geometry[int(bool(group))]
        size = slots[river]
        total = counts[river]*2*self.width
        if self.current and group:
            if self.slice is None:
                self.slice = Layout(self.tree)
                self.replay = Replay(self.game, self.tree, self._policy_block(0, 0))
            policy = self._unpack_dense_policy(data, size)
            self.replay.sums.fill(0)
            values, actions = self.replay.run(self.slice, group, policy)
            return policy, values.ravel(), actions
        if not river:
            n = (2*size+total)*4
            raw = memoryview(codec.unpack(data, n))
            _check(len(raw) == n, "wrong front block length")
            return (codec.unshuffle(raw[:4*size], "<f4"),
                    codec.unshuffle(raw[4*size:4*(size+total)], "<f4"),
                    codec.unshuffle(raw[4*(size+total):], "<f4"))
        if self.slice is None:
            self.slice = Layout(self.tree, river=1)
            self.replay = Replay(self.game, self.tree, self._policy_block(0, 0))
        layout = self.slice
        rows, ix = layout.rows[1], layout.slots[1]
        _check(size == len(ix) and total == len(rows)*2*self.width, "river shape mismatch")
        policy, length = self._compressed_policy(group, river, data, size)
        combined = np.empty(layout.length, "<f4")
        combined[layout.slots[0]] = (self._policy_block(group, 0) if parent_policy is None else parent_policy)
        combined[ix] = policy
        self.replay.sums.fill(0)
        v, a = self.replay.run(layout, group, combined, river)
        values, actions = v[rows], a[ix]
        if self.mode != "full":
            residual = memoryview(codec.unpack(data[4+length:], 12+8*(total+size)))
            planes = (values[:, 0], values[:, 1], actions)
            for target, (step, _) in zip(planes, self.corrections, strict=True):
                residual = codec.restore(residual, target, step)
            _check(not residual, "extra correction bytes")
            np.clip(values[:, 1], 0, 1, out=values[:, 1])
        return policy, values.ravel(), actions

    def _block(self, group, river):
        key = group, river
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        block = self._decode(group, river)
        size = sum(a.nbytes for a in block)
        if size <= _CACHE_BYTES:
            previous = self.policy_cache.pop(key, None)
            if previous is not None:
                self.policy_used -= previous.nbytes
            if self._evict_for(size):
                self.cache[key] = block
                self.used += size
        return block

    @staticmethod
    def _copy_slice(plane, pos, count):
        result = array("f")
        result.frombytes(plane[pos:pos+count].tobytes())
        return result

    def read(self, group, name, offset, count):
        locations, actions, _, _ = self.geometry[int(bool(group))]
        if name == "values":
            river, row = locations[offset // (2*self.width)]
            pos = 2*self.width*row
        else:
            river, pos = actions[offset]
        with self.lock:
            plane = (self._policy_block(group, river) if name == "strategies" else
                     self._block(group, river)[("strategies", "values", "action_ev").index(name)])
            return self._copy_slice(plane, pos, count)

    def node_values(self, group, value_offset, value_count, action_offset, action_count):
        """One owned decode, both small slices; oversized whole bank not retained."""
        locations, actions, _, _ = self.geometry[int(bool(group))]
        river, row = locations[value_offset // (2*self.width)]
        with self.lock:
            _, values, action_ev = self._block(group, river)
            result = self._copy_slice(values, 2*self.width*row, value_count)
            action = None
            if action_count:
                other, pos = actions[action_offset]
                _check(other == river, "inconsistent node plane address")
                action = self._copy_slice(action_ev, pos, action_count)
            return result, action

    def _clear_cache(self):
        self.cache.clear()
        self.policy_cache.clear()
        self.used = self.policy_used = 0
        self.temporary_policy = None

    def close(self):
        self._clear_cache()
        self.fp.close()


class Physical(StreamStudy):
    def __init__(self, path, digest):
        super().__init__(path, digest, backend=PhysicalBlocks)

    def verify(self, check=None):
        if self._blocks is None:
            raise ValueError("closed study")
        return self._blocks.verify(check)

    def verify_semantic(self, check=None):
        """Full decode and geometric readback; not a solver quality audit."""
        if self._blocks is None:
            raise ValueError("closed study")
        return self._blocks.verify_semantic(check)
