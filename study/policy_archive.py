"""Research only: immutable lossless average policy, lazy metrics.

Explicit APIs; intentionally not selected by the production S3 dispatcher.
Supports flop-start physical-average/2 only. No evaluation or CFR on save.
"""
from array import array
from collections import OrderedDict
from hashlib import sha256
from itertools import chain, accumulate
from math import fsum
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np

from . import codec, compact
from .capacity import Budget, FORMAT, MIB, directory, publish, check_physical_block_size
from .store import _check
from .stream_reader import StreamStudy, _actions, _opponents

LAYOUT = "policy-lossless-1"
PROFILE = "fixed-policy-lazy/1"
CHUNK = MIB
CODEC = "fp32-byte-shuffle-zstd/1"


def _hex(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _witness_sha(tree):
    h = sha256()
    for n in chain(tree.trunk, tree.group):
        if n.kind == "d":
            fields = ["d", n.seat, n.amount, *(k for k, _ in n.edges)]
        elif n.kind == "f":
            fields = ["f", n.seat, int(2*n.amount)]
        elif n.kind == "c":
            fields = ["c", n.amount]
        else:
            fields = ["s", int(2*n.amount)]
        h.update((" ".join(map(str, fields)) + "\n").encode("ascii"))
    return h.hexdigest()


def _write_policy(fp, expected, output, finalize, *, budget, cancel, progress, level, start,
                  authenticate=None):
    _check(type(level) is int and level in (1, 5), "unsupported prototype compression level")
    timing = dict(geometry_prepare_wall_s=perf_counter()-start, raw_read_wall_s=0.,
                  validate_hash_wall_s=0., compress_wall_s=0., write_wall_s=0.)
    # Bound concurrent memory to a few MiB and disk to worst-case compressed
    # growth. Actual Sink quota still fences every write and atomic rename.
    count = (expected+CHUNK-1)//CHUNK
    estimate = expected + count*(CHUNK//255+1024) + MIB
    source_hash, blocks, offset = sha256(), [], 0
    with publish(output, "compact", estimate, budget, cancel) as sink:
        while offset < expected:
            sink.check()
            tick = perf_counter()
            raw = fp.read(min(CHUNK, expected-offset))
            timing["raw_read_wall_s"] += perf_counter()-tick
            _check(len(raw) == min(CHUNK, expected-offset), "truncated policy chunk")
            tick = perf_counter()
            data = np.frombuffer(raw, "<f4")
            _check(np.isfinite(data).all() and np.all(data >= 0), "invalid policy accumulator")
            if authenticate is not None:
                authenticate(raw)
            source_hash.update(raw)
            timing["validate_hash_wall_s"] += perf_counter()-tick
            tick = perf_counter()
            compressed = codec.pack(codec.shuffle(data), level=level)
            checksum = sha256(compressed).hexdigest()
            timing["compress_wall_s"] += perf_counter()-tick
            tick = perf_counter()
            sink.write_block(compressed)
            blocks.append([offset, len(raw), len(compressed), checksum])
            offset += len(raw)
            timing["write_wall_s"] += perf_counter()-tick
            if progress:
                progress(offset, expected)
        meta = finalize(source_hash.hexdigest())
        meta.update(storageMode="compact", strategyEncoding="raw-average-fp32",
                    analysisProfile=PROFILE, capabilities=["strategy", "reach"],
                    metricsState="not-materialized")
        digest = sink.finish(dict(storageMode="compact", layout=LAYOUT, meta=meta,
                                  codec=CODEC, compressionLevel=level, chunkBytes=CHUNK,
                                  policyBytes=expected, blocks=blocks,
                                  maximumError=dict(strategy=0., normalization=0.)), timings=timing)
        size = sink.tell()
        tick = perf_counter()
    timing["publication_wall_s"] = perf_counter()-tick
    return dict(layout=LAYOUT, manifestSha256=digest, gameId=meta["gameId"],
                archiveBytes=size, policyBytes=expected, provenance=meta["provenance"],
                sourceKind=meta["sourceKind"], qualityBasis=meta["qualityBasis"],
                sourceQuality=meta["sourceQuality"], metricsState="not-materialized",
                maximumError=dict(strategy=0., normalization=0.),
                seconds=perf_counter()-start, saveTimings=timing)


def save_policy(frame, folder, output, provenance, *, budget=Budget(), cancel=None,
                progress=None, level=1):
    """Authenticated producer handoff, no evaluation; flop CPU physical-average/2."""
    start = perf_counter()
    folder, output = Path(folder), Path(output)
    game, tree = compact.geometry(frame)
    _check(len(game.board) == 3 and tree.groups == 49, "prototype supports flop-start only")
    topology = compact.witness(tree, folder / "topology.tsv")
    source = folder / "policy.f32"
    initial = source.stat()
    expected = 4*(tree.turn_cells+tree.river_cells)
    _check(initial.st_size == expected and expected > 0, "bad frozen policy length")
    pins = dict(inputSha256=sha256(frame).hexdigest(), topologySha256=topology)
    _check(all(provenance.get(k, v) == v for k, v in pins.items()), "frozen source identity mismatch")
    with source.open("rb") as fp:
        def finalize(digest):
            _check(not fp.read(1), "trailing policy bytes")
            compact._unchanged(source, initial)
            pins["policySha256"] = digest
            _check(provenance.get("policySha256", digest) == digest, "frozen source identity mismatch")
            meta = compact.metadata(game, tree, dict(provenance, **pins))
            source_quality = {k: provenance[k] for k in ("scoreSource", "evCbb", "brCbb", "halfCbb",
                              "targetCbb", "targetMet", "solverTargetMet", "stop", "rounds") if k in provenance}
            return dict(meta, sourceKind="cpu-physical-average/2", qualityBasis="training-source",
                        sourceQuality=source_quality)
        return _write_policy(fp, expected, output, finalize, budget=budget, cancel=cancel,
                             progress=progress, level=level, start=start)


def save_rlp_policy(source, digest, output, *, algorithm=None, budget=Budget(), cancel=None,
                    progress=None, level=1):
    """Convert only the authenticated RLP policy bytes; no GPU, no value replay.

    Each original bank is verified exactly on the stream into chunks before
    publication, not a separate full pre-scan. A chunk may span two banks.
    """
    from . import rlp
    from .stream import _meta
    source = Path(source)
    _check(source.suffix.lower() == ".rlp" and _hex(digest), "trusted RLP manifest required")
    start = perf_counter()
    reader = rlp._reader(algorithm)
    with reader.open_session_archive(source) as fp:
        identity = reader.file_identity(fp)
        game, tree, summary, hashes = reader._manifest(fp, digest)
        _check(algorithm is None or summary["algorithm"] == algorithm, "unexpected RLP algorithm")
        sizes = [4*n for n in reader.bank_sizes(tree)]
        _check(len(sizes) == len(hashes) and all(_hex(h) for h in hashes), "invalid RLP bank digests")
        expected = sum(sizes)
        bank, left, h = 0, sizes[0], sha256()
        def advance_empty_or_complete():
            nonlocal bank, left, h
            while bank < len(sizes) and left == 0:
                _check(h.hexdigest() == hashes[bank], "RLP bank checksum mismatch")
                bank += 1
                if bank < len(sizes):
                    left, h = sizes[bank], sha256()
        def authenticate(raw):
            nonlocal left
            view = memoryview(raw)
            at = 0
            advance_empty_or_complete()
            while at < len(view):
                _check(bank < len(sizes), "extra RLP policy bytes")
                n = min(left, len(view)-at)
                h.update(view[at:at+n])
                left -= n
                at += n
                advance_empty_or_complete()
        def finalize(policy_digest):
            advance_empty_or_complete()
            _check(bank == len(sizes) and fp.tell() == expected and
                   reader.file_identity(fp) == identity, "RLP source changed or incomplete")
            meta = _meta(game,tree,summary)
            meta["provenance"].update(policySha256=policy_digest, topologySha256=_witness_sha(tree),
                                      sourceManifestSha256=digest, backend="resident-gpu")
            checkpoint = summary.get("gpu", {})
            source_quality = dict(quality=summary["quality"], rounds=checkpoint.get("rounds"),
                                  stopReason=summary.get("stopReason"), checkpointHalfPct=checkpoint.get("half_pct"))
            return dict(meta, sourceKind="resident-policy/1", qualityBasis="gpu-checkpoint-not-evaluated",
                        sourceQuality=source_quality)
        return _write_policy(fp, expected, Path(output), finalize, budget=budget, cancel=cancel,
                             progress=progress, level=level, start=start, authenticate=authenticate)


class PolicyBlocks:
    """Chunk-authenticated physical read. No implicit evaluation on strategy access."""
    def __init__(self, path, digest):
        _check(_hex(digest), "trusted policy manifest required")
        self.fp = open(path, "rb", buffering=0)
        self.lock = RLock()
        self.cache = OrderedDict()
        self.loads = 0
        try:
            obj, end, self.digest = directory(self.fp, digest)
            _check(obj.get("layout") == LAYOUT and obj.get("storageMode") == "compact"
                   and obj.get("codec") == CODEC and obj.get("compressionLevel") in (1,5)
                   and obj.get("chunkBytes") == CHUNK, "wrong policy-only layout")
            self.meta = obj["meta"]
            _check(self.meta.get("analysisProfile") == PROFILE and
                   self.meta.get("strategyEncoding") == "raw-average-fp32" and
                   self.meta.get("metricsState") == "not-materialized" and
                   self.meta.get("qualityBasis") in ("training-source", "gpu-checkpoint-not-evaluated") and
                   self.meta.get("sourceKind") in ("cpu-physical-average/2", "resident-policy/1") and
                   self.meta.get("capabilities") == ["strategy", "reach"], "incorrect policy-only capabilities")
            cpu = self.meta["sourceKind"] == "cpu-physical-average/2"
            _check((cpu and self.meta["qualityBasis"] == "training-source") or
                   (not cpu and self.meta["qualityBasis"] == "gpu-checkpoint-not-evaluated" and
                    self.meta["sourceQuality"].get("quality") == "not-evaluated"), "source quality mislabeled")
            self.policy_bytes = obj["policyBytes"]
            _check(type(self.policy_bytes) is int and 0 < self.policy_bytes and self.policy_bytes % 4 == 0,
                   "invalid physical policy length")
            _check(_hex(self.meta["provenance"].get("policySha256")), "missing policy source hash")
            self.index = []
            raw_offset, file_offset = 0, 8
            _check(len(obj["blocks"]) == (self.policy_bytes+CHUNK-1)//CHUNK, "wrong chunk count")
            for offset, raw, compressed, checksum in obj["blocks"]:
                _check(type(raw) is int and type(offset) is int and offset == raw_offset and
                       raw == min(CHUNK, self.policy_bytes-offset) and _hex(checksum), "invalid policy chunk index")
                check_physical_block_size(compressed)
                _check(compressed <= raw+raw//255+1024, "invalid chunk length")
                self.index.append((file_offset, compressed, raw, checksum))
                raw_offset += raw
                file_offset += compressed
            _check(raw_offset == self.policy_bytes and file_offset == end, "incomplete policy chunk coverage")
        except BaseException:
            self.fp.close()
            raise

    def bind(self, game, tree):
        _check(len(game.board) == 3 and tree.groups == 49, "prototype supports flop-start only")
        _check(tree.nodes == self.meta["provenance"]["nodes"] and
               _witness_sha(tree) == self.meta["provenance"]["topologySha256"] and
               self.policy_bytes == 4*(tree.turn_cells+tree.river_cells), "policy topology mismatch")
        self.game, self.tree = game, tree
        tree.layouts(game.masks, game.cards)
        self.bases = list(accumulate([tree.units[0], *(x[0] for x in tree.infos)], initial=0))
        self.offset_map = []
        for nodes, base in ((tree.trunk, 0), (tree.group, tree.ntrunk)):
            offset, lookup = 0, {}
            for i, n in enumerate(nodes, base):
                if n.kind != "d":
                    continue
                lookup[offset] = (i, n)
                offset += len(n.edges)*game.widths[n.seat]
            self.offset_map.append(lookup)

    def size(self, group, name):
        nodes = self.tree.group if group else self.tree.trunk
        return 2*sum(self.game.widths)*len(nodes) if name == "values" else self.tree.units[int(bool(group))]

    def _chunk(self, index, *, retain=True):
        if retain and index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        offset, size, raw, checksum = self.index[index]
        self.fp.seek(offset)
        data = self.fp.read(size)
        _check(len(data) == size and sha256(data).hexdigest() == checksum, "corrupt policy chunk")
        decoded = codec.unpack(data, raw)
        _check(len(decoded) == raw, "wrong policy chunk length")
        values = codec.unshuffle(decoded, "<f4")
        _check(np.isfinite(values).all() and np.all(values >= 0), "invalid policy accumulator")
        self.loads += 1
        if retain:
            self.cache[index] = values
            while len(self.cache) > 4:
                self.cache.popitem(last=False)
        return values

    def physical_words(self, offset, count):
        _check(type(offset) is int and type(count) is int and 0 <= offset <= self.policy_bytes//4
               and 0 <= count <= self.policy_bytes//4-offset, "invalid policy byte range")
        out = np.empty(count, "<f4")
        at = 0
        with self.lock:
            while at < count:
                index, local = divmod(4*(offset+at), CHUNK)
                block = self._chunk(index)
                n = min(count-at, len(block)-local//4)
                _check(n > 0, "invalid policy chunk address")
                out[at:at+n] = block[local//4:local//4+n]
                at += n
        return out

    def decision(self, group, index, node):
        w, k = self.game.widths[node.seat], len(node.edges)
        _check(type(group) is int and 0 <= group <= self.tree.groups and type(index) is int, "invalid policy group")
        nodes, local = (self.tree.group, index-self.tree.ntrunk) if group else (self.tree.trunk,index)
        _check(0 <= local < len(nodes) and nodes[local] is node and node.kind == "d", "wrong physical decision identity")
        if not group:
            return self.physical_words(node.offset, w*k)
        _, _, offsets, inv = self.tree.infos[group-1]
        slot = self.tree.keys[index]
        local, packed = offsets[node.seat][2*slot:2*slot+2]
        ordinal, pitch = divmod(packed, 65536)
        inverse = np.asarray(inv[node.seat][ordinal*w:(ordinal+1)*w])
        keep = inverse != 65535
        out = np.zeros((k,w), "<f4")
        raw = self.physical_words(self.bases[group]+local, pitch*k)
        out[:,keep] = raw.reshape(k,pitch)[:,inverse[keep]]
        return out.ravel()

    def read(self, group, name, offset, count):
        _check(name == "strategies", "fixed-policy metrics not materialized")
        _check(type(group) is int and 0 <= group <= self.tree.groups and type(offset) is int and
               type(count) is int and offset in self.offset_map[int(bool(group))], "invalid strategy address")
        i, n = self.offset_map[int(bool(group))][offset]
        _check(count == len(n.edges)*self.game.widths[n.seat], "wrong strategy row size")
        values = self.decision(group,i,n)
        result = array("f")
        result.frombytes(values.tobytes())
        return result

    def verify(self, check=None):
        with self.lock:
            directory(self.fp, self.digest)
            self.cache.clear()
            source = sha256()
            for i in range(len(self.index)):
                if check:
                    check()
                source.update(self._chunk(i, retain=False))
        _check(source.hexdigest() == self.meta["provenance"]["policySha256"], "policy source hash mismatch")
        return True

    def close(self):
        self.cache.clear()
        self.fp.close()


class PolicyStudy(StreamStudy):
    """Strategy-first API; normal S3 readers do not silently accept this layout."""
    def __init__(self,path,digest):
        super().__init__(path,digest,backend=PolicyBlocks)

    def policy_summary(self,path):
        key = self._key(path)
        p = self._position(key)
        n = self._node(p.index)
        masks = self._game.masks
        opponents = [_opponents(masks[s],masks[1-s],p.reach[1-s],p.dead) for s in (0,1)]
        joint = [[w*o for w,o in zip(ws,opp)] for ws,opp in zip(p.reach,opponents)]
        mass = fsum(joint[0]); chance = (1,45,1980)[len(p.board)-3]
        actor = n.seat if n.kind == "d" else None
        actions = _actions(n) if actor is not None else []
        frequencies = None
        if actor is not None and mass:
            weights = joint[actor]; total = fsum(weights)
            frequencies = [fsum(w*row[a] for w,row in zip(weights,p.mix) if w)/total for a in range(len(actions))]
        return dict(gameId=self.meta["gameId"],path=list(path),board=list(p.board),
                    kind={"d":"decision","c":"chance"}.get(n.kind,"terminal"),actor=actor,
                    actions=actions,potBb=(self._game.pot+sum(p.paid))/100,
                    absoluteReach=mass/self._initial/chance if path else 1.,frequencies=frequencies,
                    ev=[None,None],eq=[None,None],metricsState="not-materialized")

    def policy_page(self,path,seat,start=0):
        _check(type(seat) is int and seat in (0,1) and type(start) is int and start>=0, "invalid seat/offset")
        s = self.policy_summary(path); p=self._position(self._key(path)); w=self._game.widths[seat]
        masks=self._game.masks
        opp=_opponents(masks[seat],masks[1-seat],p.reach[1-seat],p.dead)
        rows=[]
        for j in range(start,min(start+100,w)):
            mix=p.mix[j] if s["actor"]==seat else None
            rows.append(dict(combo=self._game.hands[seat][j],reach=p.reach[seat][j],
                             opponentMass=opp[j],jointMass=p.reach[seat][j]*opp[j],
                             strategy=mix.copy() if mix else None,ev=None,eq=None,actionEv=None))
        return dict(s,seat=seat,start=start,total=w,rows=rows)

    summary = policy_summary
    page = policy_page


def open_policy(path,digest):
    return PolicyStudy(path,digest)
