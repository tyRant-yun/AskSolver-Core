"""Research only: immutable lossless average policy, lazy metrics.

Explicit APIs; intentionally not selected by the production S3 dispatcher.
Supports flop-start physical-average/2 only. No evaluation or CFR on save.
"""
from array import array
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from itertools import chain, accumulate
from math import fsum
from pathlib import Path
from os import fstat
from threading import RLock, Event, Lock
from sys import getsizeof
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
DEFAULT_QUEUE_BYTES = 128*MIB
MAX_LAYOUT_CACHE_BYTES = 32*MIB
MAX_LAYOUT_CACHE_GROUPS = 4


def _queue_config(workers, level, inline, queue_bytes):
    _check(type(workers) is int and workers in (1, 2, 4), "unsupported chunk worker width")
    _check(type(queue_bytes) is int and 0 < queue_bytes <= 512*MIB, "invalid chunk queue budget")
    # raw + contiguous shuffle + compressed output + optional decoded/raw
    # comparison arrays and boolean masks; codec workspace reserve is distinct.
    # This is a conservative admission estimate, not a process RSS ceiling.
    per_chunk = (8 if not inline else 12)*CHUNK + (8 if level == 1 else 24)*MIB
    _check(workers*per_chunk <= queue_bytes, "chunk encoder queue budget")
    return per_chunk


class _ChunkAbort:
    def __init__(self, external=None):
        self.external=external
        self.event=Event()
        self.lock=Lock()
        self.first=None

    def cancelled(self):
        return self.event.is_set() or (self.external is not None and self.external())

    def check(self):
        if self.cancelled():
            raise InterruptedError("policy chunk pipeline cancelled")

    def fail(self, exc):
        with self.lock:
            if self.first is None:
                self.first=exc
                self.event.set()
            return self.first


@contextmanager
def _chunk_pool(workers, abort, pending):
    pool=ThreadPoolExecutor(workers) if workers>1 else None
    try:
        yield pool
    except BaseException as exc:
        cause=abort.fail(exc)
        for _,future in pending:
            future.cancel()
        if cause is exc:
            raise
        raise cause from None
    finally:
        if pool is not None:
            pool.shutdown(wait=True,cancel_futures=abort.event.is_set())


def _encode_one(raw, level, inline, abort):
    try:
        abort.check()
        tick=perf_counter()
        values=np.frombuffer(raw,"<f4")
        _check(np.isfinite(values).all() and np.all(values>=0),"invalid policy accumulator")
        validation=perf_counter()-tick
        tick=perf_counter()
        # The byte order is exactly codec.shuffle(values), but the contiguous
        # transpose is passed straight as a buffer (no extra .tobytes copy).
        shuffled=np.ascontiguousarray(values.view("u1").reshape(-1,4).T)
        shuffled_at=perf_counter()
        compressed=codec.pack(memoryview(shuffled).cast("B"),level=level)
        packed_at=perf_counter()
        checksum=sha256(compressed).hexdigest()
        hashed_at=perf_counter()
        compression=hashed_at-tick
        detail=dict(shuffle_task_s=shuffled_at-tick,zstd_compress_task_s=packed_at-shuffled_at,
                    compressed_hash_task_s=hashed_at-packed_at)
        roundtrip=0.
        if inline:
            tick=perf_counter()
            decoded=codec.unpack(compressed,len(raw))
            restored=codec.unshuffle(decoded,"<f4")
            _check(len(decoded)==len(raw) and
                   np.array_equal(restored.view("<u4"),np.frombuffer(raw,"<u4")),
                   "lossless policy roundtrip mismatch")
            roundtrip=perf_counter()-tick
        abort.check()
        return compressed,checksum,validation,compression,roundtrip,detail
    except BaseException as exc:
        abort.fail(exc)
        raise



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
                  authenticate=None, workers=1, queue_bytes=DEFAULT_QUEUE_BYTES, verify_chunks=False,
                  validate=None):
    _check(type(level) is int and level in (1, 5), "unsupported prototype compression level")
    _check(type(verify_chunks) is bool, "invalid inline verification choice")
    per_chunk=_queue_config(workers,level,verify_chunks,queue_bytes)
    timing = dict(geometry_prepare_wall_s=perf_counter()-start, raw_read_wall_s=0.,
                  validate_hash_wall_s=0., write_wall_s=0., encoder_workers=workers,
                  chunk_queue_reserved_bytes=per_chunk*workers, maximum_pending_chunks=0,
                  encode_wait_wall_s=0., encode_validate_task_s=0., compress_task_s=0.,
                  inline_decode_task_s=0.,shuffle_task_s=0.,zstd_compress_task_s=0.,compressed_hash_task_s=0.)
    if workers==1:
        timing["compress_wall_s"]=0.
    count = (expected+CHUNK-1)//CHUNK
    estimate = expected + count*(CHUNK//255+1024) + MIB
    source_hash, blocks, offset = sha256(), [], 0
    abort=_ChunkAbort(cancel)
    pending=deque()
    with publish(output, "compact", estimate, budget, abort.cancelled) as sink:
        def write(item,result):
            nonlocal offset
            pos,size=item
            compressed,checksum,validation,compression,roundtrip,detail=result
            for key,value in detail.items():timing[key]+=value
            _check(pos==offset,"out-of-order policy chunk")
            timing["encode_validate_task_s"]+=validation
            timing["compress_task_s"]+=compression
            timing["inline_decode_task_s"]+=roundtrip
            if workers==1:
                # Old serial names remain wall-time observations.
                timing["validate_hash_wall_s"]+=validation
                timing["compress_wall_s"]+=compression
            tick=perf_counter()
            sink.write_block(compressed)
            blocks.append([pos,size,len(compressed),checksum])
            offset+=size
            timing["write_wall_s"]+=perf_counter()-tick
            if progress:
                progress(offset,expected)

        def consume():
            item,future=pending.popleft()
            tick=perf_counter()
            try:
                result=future.result()
            finally:
                timing["encode_wait_wall_s"]+=perf_counter()-tick
            write(item,result)

        submitted=0
        pipeline_started=perf_counter()
        with _chunk_pool(workers,abort,pending) as pool:
            while submitted<expected:
                sink.check()
                tick=perf_counter()
                size=min(CHUNK,expected-submitted)
                raw=fp.read(size)
                timing["raw_read_wall_s"]+=perf_counter()-tick
                _check(len(raw)==size,"truncated policy chunk")
                tick=perf_counter()
                if authenticate is not None:
                    authenticate(raw)
                source_hash.update(raw)
                timing["validate_hash_wall_s"]+=perf_counter()-tick
                item=(submitted,size)
                submitted+=size
                if pool is None:
                    timing["maximum_pending_chunks"]=1
                    write(item,_encode_one(raw,level,verify_chunks,abort))
                else:
                    pending.append((item,pool.submit(_encode_one,raw,level,verify_chunks,abort)))
                    timing["maximum_pending_chunks"]=max(timing["maximum_pending_chunks"],len(pending))
                    if len(pending)==workers:
                        consume()
                del raw
            while pending:
                consume()
        timing["encode_pipeline_wall_s"]=perf_counter()-pipeline_started
        _check(offset==expected,"incomplete policy chunks")
        meta = finalize(source_hash.hexdigest())
        meta.update(storageMode="compact", strategyEncoding="raw-average-fp32",
                    analysisProfile=PROFILE, capabilities=["strategy", "reach"],
                    metricsState="not-materialized")
        digest = sink.finish(dict(storageMode="compact", layout=LAYOUT, meta=meta,
                                  codec=CODEC, compressionLevel=level, chunkBytes=CHUNK,
                                  policyBytes=expected, blocks=blocks,
                                  maximumError=dict(strategy=0., normalization=0.)), timings=timing)
        size = sink.tell()
        if validate is not None:
            tick = perf_counter()
            validate(sink.fp.name, digest)
            timing["independent_readback_wall_s"] = perf_counter()-tick
        sink.check()
        tick = perf_counter()
    timing["publication_wall_s"] = perf_counter()-tick
    return dict(layout=LAYOUT, manifestSha256=digest, gameId=meta["gameId"],
                archiveBytes=size, policyBytes=expected, provenance=meta["provenance"],
                sourceKind=meta["sourceKind"], qualityBasis=meta["qualityBasis"],
                sourceQuality=meta["sourceQuality"], metricsState="not-materialized",
                maximumError=dict(strategy=0., normalization=0.),
                seconds=perf_counter()-start, saveTimings=timing,
                writerVerification=dict(sourcePolicyShaComputed=True,sourceBankShaAuthenticated=authenticate is not None,
                                        inlineRoundtripVerified=verify_chunks,encodedChunkCount=len(blocks)))



def save_policy(frame, folder, output, provenance, *, budget=Budget(), cancel=None,
                progress=None, level=1, workers=1, queue_bytes=DEFAULT_QUEUE_BYTES,
                verify_chunks=False, frozen_source=None, validate=None):
    """Authenticated CPU producer handoff; no EV replay or physical temporary conversion.

    Old physical-average/2 callers remain readable. Native-width callers must
    provide the trusted sealed source receipt and matching original raw/descriptor
    pins; PackedPhysicalPolicy authenticates the actual sequential consumption.
    """
    from .frozen_source import bind_consumed_policy, canonical_sha, validate_frozen_receipt
    from .frozen_policy import PackedPhysicalPolicy, FORMAT as PACKED_FORMAT, DATA as PACKED_DATA

    start = perf_counter()
    folder, output = Path(folder), Path(output)
    game, tree = compact.geometry(frame)
    _check(tree.groups == {3:49,4:48,5:0}.get(len(game.board)), "unsupported policy start street")
    topology = compact.witness(tree, folder / "topology.tsv")
    expected = 4*(tree.turn_cells+tree.river_cells)
    encoding = provenance.get("policySourceEncoding", "physical-average/2")
    _check(encoding in ("physical-average/2", PACKED_FORMAT), "unknown policy source encoding")
    native = encoding == PACKED_FORMAT
    source = folder / (PACKED_DATA if native else "policy.f32")
    initial = source.stat()
    _check(expected > 0 and (native or initial.st_size == expected), "bad frozen policy length")
    pins = dict(inputSha256=sha256(frame).hexdigest(), topologySha256=topology)
    _check(all(provenance.get(k, v) == v for k, v in pins.items()), "frozen source identity mismatch")
    if frozen_source is not None:
        sealed = validate_frozen_receipt(frozen_source)
        meta = compact.metadata(game, tree, dict(provenance, **pins))
        _check(sealed["backend"] == "cpu" and sealed["encoding"] == encoding
               and sealed["inputSha256"] == pins["inputSha256"]
               and sealed["topologySha256"] == topology and sealed["gameId"] == meta["gameId"]
               and sealed["publicNodes"] == tree.nodes and sealed["scope"] == meta["scope"]
               and sealed["sourceCommit"] == provenance.get("sourceCommit")
               and sealed["buildSha256"] == provenance.get("candidateSha256")
               and sealed["algorithm"] == meta["provenance"]["algorithm"]
               and sealed["rounds"] == provenance.get("rounds")
               and sealed["artifactBytes"] == initial.st_size
               and sealed["logicalPolicyBytes"] == expected
               and sealed["policySha256"] == provenance.get("policySha256"),
               "frozen source receipt mismatch")
        _check(sealed["artifactSha256"] == provenance.get("nativePolicySha256" if native else "policySha256")
               and sealed["mappingSha256"] == provenance.get("nativePolicyDescriptorSha256"),
               "frozen source raw or descriptor mismatch")
        quality_fields = ("evCbb", "brCbb", "trainingEvCbb", "trainingBrCbb", "halfCbb", "rounds",
                          "stop", "targetCbb", "targetMet", "solverTargetMet", "auditRequested", "scoreSource")
        _check(all(k in provenance for k in quality_fields) and
               canonical_sha({k: provenance[k] for k in quality_fields}) == sealed["sourceQualitySha256"]
               and sealed["qualityBasis"] == ("physical-source" if provenance["scoreSource"] == "physical" else "training-source"),
               "frozen source quality mismatch")
    else:
        sealed = None
    _check(not native or sealed is not None, "native policy requires trusted frozen source receipt")

    def metadata(digest, extra):
        pins["policySha256"] = digest
        _check(provenance.get("policySha256", digest) == digest, "frozen source identity mismatch")
        binding = bind_consumed_policy(sealed, digest, expected) if sealed is not None else {}
        _check(all(provenance.get(k, v) == v for k, v in binding.items()), "frozen source binding changed")
        meta = compact.metadata(game, tree, {**provenance, **pins, **extra, **binding})
        source_quality = {k: provenance[k] for k in ("scoreSource", "evCbb", "brCbb", "halfCbb",
                          "targetCbb", "targetMet", "solverTargetMet", "stop", "rounds") if k in provenance}
        # This layout contains the same *logical* physical-average/2 FP32 stream
        # even when the producer stage used native width. The source encoding
        # and raw/descriptor hashes stay in frozenSource and provenance.
        if len(game.board)>3:
            meta["policyGeometry"]="current-street-physical/1"
        return dict(meta, sourceKind="cpu-physical-average/2", qualityBasis="training-source",
                    sourceQuality=source_quality)

    if native:
        class LogicalChunks:
            """Convert only the currently requested chunk; never a full FP32 spool."""
            def __init__(self, packed):
                self.packed = packed

            def read(self, size):
                _check(type(size) is int and size >= 0 and size % 4 == 0, "invalid policy chunk read")
                # A new contiguous array per call; workers hold this read-only view
                # until ordered consumption, not a reused mutable buffer.
                return memoryview(self.packed.read_words(size//4)).cast("B").toreadonly()

        with PackedPhysicalPolicy(folder, expected//4, provenance["bits"]) as packed:
            exact = {k: provenance[k] for k in ("policySha256", "nativePolicySha256",
                                                "nativePolicyDescriptorSha256", "nativePolicy")}
            packed.bind_expected(exact)

            def finalize(digest):
                consumed = packed.finish()
                _check(consumed["policySha256"] == digest, "native policy stream digest mismatch")
                compact._unchanged(source, initial, packed)
                return metadata(digest, consumed)

            result = _write_policy(LogicalChunks(packed), expected, output, finalize,
                                   budget=budget, cancel=cancel, progress=progress, level=level,
                                   start=start, workers=workers, queue_bytes=queue_bytes,
                                   verify_chunks=verify_chunks, validate=validate)
            result.update(mode="compact", nodes=tree.nodes)
            result["nativeFreezeRead"] = packed.stats.copy()
            result["writerVerification"]["frozenRawAndLogicalAuthenticated"] = True
            return result

    with source.open("rb") as fp:
        handle_identity = _file_identity(fp, source)
        _check(handle_identity==(initial.st_dev,initial.st_ino,initial.st_size,initial.st_mtime_ns),
               "frozen source identity mismatch")

        def finalize(digest):
            _check(not fp.read(1), "trailing policy bytes")
            compact._unchanged(source, initial)
            _check(_file_identity(fp, source) == handle_identity, "frozen source identity mismatch")
            return metadata(digest, {})

        result = _write_policy(fp, expected, output, finalize, budget=budget, cancel=cancel,
                               progress=progress, level=level, start=start, workers=workers,
                               queue_bytes=queue_bytes, verify_chunks=verify_chunks, validate=validate)
        if sealed is not None:
            result["writerVerification"]["frozenRawAndLogicalAuthenticated"] = True
        result.update(mode="compact", nodes=tree.nodes)
        return result

def save_rlp_policy(source, digest, output, *, algorithm=None, budget=Budget(), cancel=None,
                    progress=None, level=1, workers=1, queue_bytes=DEFAULT_QUEUE_BYTES,
                    verify_chunks=False, validate=None):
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
        source_identity = _file_identity(fp,source)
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
                   reader.file_identity(fp) == identity and _file_identity(fp,source)==source_identity,
                   "RLP source changed or incomplete")
            meta = _meta(game,tree,summary)
            meta["provenance"].update(policySha256=policy_digest, topologySha256=_witness_sha(tree),
                                      sourceManifestSha256=digest, backend="resident-gpu")
            checkpoint = summary.get("gpu", {})
            source_quality = dict(quality=summary["quality"], rounds=checkpoint.get("rounds"),
                                  stopReason=summary.get("stopReason"), checkpointHalfPct=checkpoint.get("half_pct"))
            return dict(meta, sourceKind="resident-policy/1", qualityBasis="gpu-checkpoint-not-evaluated",
                        sourceQuality=source_quality)
        return _write_policy(fp, expected, Path(output), finalize, budget=budget, cancel=cancel,
                             progress=progress, level=level, start=start, authenticate=authenticate,
                             workers=workers, queue_bytes=queue_bytes, verify_chunks=verify_chunks, validate=validate)


def _decode_one(data, raw, checksum, timings=None):
    t=perf_counter() if timings is not None else None
    _check(sha256(data).hexdigest()==checksum,"corrupt policy chunk")
    if timings is not None:
        now=perf_counter();timings["verify_compressed_hash_task_s"]=now-t;t=now
    decoded=codec.unpack(data,raw)
    _check(len(decoded)==raw,"wrong policy chunk length")
    if timings is not None:
        now=perf_counter();timings["verify_zstd_decode_task_s"]=now-t;t=now
    values=codec.unshuffle(decoded,"<f4")
    if timings is not None:
        now=perf_counter();timings["verify_unshuffle_task_s"]=now-t;t=now
    _check(np.isfinite(values).all() and np.all(values>=0),"invalid policy accumulator")
    if timings is not None:
        timings["verify_finite_check_task_s"]=perf_counter()-t
    return values


def _file_identity(fp,path=None):
    def key(s):
        return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
    info=key(fstat(fp.fileno()))
    _check(info==key(Path(fp.name if path is None else path).stat()),"policy archive handle changed")
    return info


class PolicyBlocks:
    """Chunk-authenticated physical read. No implicit evaluation on strategy access."""
    def __init__(self, path, digest, *, admission=None):
        _check(_hex(digest), "trusted policy manifest required")
        self.fp = open(path, "rb", buffering=0)
        self.lock = RLock()
        self.cache = OrderedDict()
        self.loads = 0
        try:
            if admission is not None:
                admission.index(self.fp)
                self.template_guard = admission.template
            obj, end, self.digest = directory(self.fp, digest)
            if admission is not None:
                admission.source(obj['meta']['provenance']['nodes'])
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
            provenance = self.meta["provenance"]
            if "frozenSource" in provenance:
                from .frozen_source import bind_consumed_policy
                binding = bind_consumed_policy(provenance["frozenSource"], provenance["policySha256"], self.policy_bytes)
                frozen = binding["frozenSource"]
                _check(all(provenance.get(k) == v for k, v in binding.items()) and
                       frozen["gameId"] == self.meta["gameId"] and
                       frozen["inputSha256"] == provenance["inputSha256"] and
                       frozen["topologySha256"] == provenance["topologySha256"] and
                       frozen["publicNodes"] == provenance["nodes"] and
                       frozen["scope"] == self.meta["scope"], "policy frozen source mismatch")
            # GPU direct-native writer keeps this same logical policy wire
            # format, but cannot masquerade as an RLP source. Bind its separate
            # source/mapping/quality evidence before interpreting any chunk.
            native_source = provenance.get("producer") == "gpu-native-frozen-policy/1"
            if native_source or provenance.get("frozenSource",{}).get("encoding") == "research-gpu-packed-native/1":
                from .frozen_source import canonical_sha
                _check(native_source and "frozenSource" in provenance and not cpu and
                       frozen["backend"] == "gpu" and frozen["encoding"] == "research-gpu-packed-native/1" and
                       frozen["artifactSha256"] == provenance.get("sourceManifestSha256") == provenance.get("nativeSourceManifestSha256") and
                       frozen["mappingSha256"] == provenance.get("mappingSha256") and
                       frozen["buildSha256"] == provenance.get("buildSha256") and
                       frozen["algorithm"] == provenance.get("algorithm") and frozen["rounds"] == provenance.get("rounds") and
                       "manifestSha256" not in provenance and "nodeLock" not in self.meta and
                       _hex(provenance.get("nativeBankDescriptorsSha256")) and _hex(provenance.get("encoderSha256")) and
                       frozen["trainingLayoutSha256"] == canonical_sha(provenance.get("trainingLayout")) and
                       frozen["precisionSha256"] == canonical_sha({"flop":"fp32","turnRiver":"e6m9"}),
                       "native policy source provenance mismatch")
                quality = provenance.get("sourceQuality")
                _check(frozen["sourceQualitySha256"] == canonical_sha(quality if quality is not None else {"basis":"not-evaluated"}) and
                       frozen["qualityBasis"] == ("gpu-checkpoint-not-evaluated" if quality is not None else "not-evaluated") and
                       self.meta["sourceQuality"] == dict(quality="not-evaluated",rounds=frozen["rounds"],
                           stopReason=quality["stopReason"] if quality else None,
                           checkpointHalfPct=quality["halfPct"] if quality else None),
                       "native policy source quality mismatch")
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
        self.current = len(game.board)>3
        _check(tree.groups == {3:49,4:48,5:0}.get(len(game.board)), "unsupported policy start street")
        _check((self.current and self.meta.get("policyGeometry")=="current-street-physical/1" and
                self.meta["sourceKind"]=="cpu-physical-average/2") or
               (not self.current and "policyGeometry" not in self.meta), "policy geometry and start street disagree")
        _check(tree.nodes == self.meta["provenance"]["nodes"] and
               _witness_sha(tree) == self.meta["provenance"]["topologySha256"] and
               self.policy_bytes == 4*(tree.turn_cells+tree.river_cells), "policy topology mismatch")
        self.game, self.tree = game, tree
        # Root strategy requires no physical turn mapping at all.
        if self.current:
            # Direct turn source stores one river per physical deck ordinal,
            # decisions in group template order, action-major compatible rows.
            # The order is exactly remaining.evaluate_current's producer order.
            self.current_masks=[np.asarray(m,dtype="uint64") for m in game.masks]
            self.current_prefix={}
            actions=[0,0]
            for index,node in enumerate(tree.group,tree.ntrunk):
                if node.kind=="d":
                    self.current_prefix[index]=tuple(actions)
                    actions[node.seat]+=len(node.edges)
            self.current_pitches=[tuple(int(np.count_nonzero((m & np.uint64(1<<card))==0))
                                         for m in self.current_masks) for card in game.cards] if tree.groups else []
            counts=[sum(a*w for a,w in zip(actions,pitches)) for pitches in self.current_pitches]
            self.bank_counts=[]
            self.bases=list(accumulate([tree.units[0],*counts],initial=0))
        else:
            self.bank_counts = tree.layout_counts(game.masks, game.cards)
            self.bases = list(accumulate([tree.units[0], *(x[0] for x in self.bank_counts)], initial=0))
        _check(self.bases[-1]*4==self.policy_bytes,"policy bank extent mismatch")
        self.layout_cache = OrderedDict()
        self.layout_cache_bytes = 0
        self.layout_cache_peak_bytes = 0
        self.layout_builds = 0
        # Bounds cover map/inverse arrays plus conservative container overhead.
        self.layout_group_bytes = 0 if self.current else 8192+2*(8*sum(tree.slots)+2*len(game.cards)*sum(game.widths))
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

    def _raw_chunk(self,index):
        offset,size,raw,checksum=self.index[index]
        self.fp.seek(offset)
        data=self.fp.read(size)
        _check(len(data)==size,"corrupt policy chunk")
        return data,raw,checksum

    def _chunk(self, index, *, retain=True):
        if retain and index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        data,raw,checksum=self._raw_chunk(index)
        values=_decode_one(data,raw,checksum)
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

    def _policy_address(self, group, seat, slot):
        tree,g=self.tree,self.game
        total,split,pitches=self.bank_counts[group-1]
        with self.lock:
            if group in self.layout_cache:
                self.layout_cache.move_to_end(group)
                layout=self.layout_cache[group]
            elif self.layout_group_bytes <= MAX_LAYOUT_CACHE_BYTES:
                while self.layout_cache and (len(self.layout_cache)>=MAX_LAYOUT_CACHE_GROUPS or
                        self.layout_cache_bytes+self.layout_group_bytes>MAX_LAYOUT_CACHE_BYTES):
                    self.layout_cache.popitem(last=False)
                    self.layout_cache_bytes-=self.layout_group_bytes
                layout=tree.layout_group(g.masks,g.cards,g.cards[group-1])
                _check(layout[0]==total and layout[1]==split,"policy bank layout mismatch")
                retained = getsizeof(layout)+sum(getsizeof(side)+sum(getsizeof(row) for row in side)
                                                   for side in layout[2:])
                _check(retained<=self.layout_group_bytes,"policy layout cache bound exceeded")
                self.layout_cache[group]=layout
                self.layout_cache_bytes+=self.layout_group_bytes
                self.layout_cache_peak_bytes=max(self.layout_cache_peak_bytes,self.layout_cache_bytes)
                self.layout_builds+=1
            else:
                # Oversized individual bank: address only the selected row in
                # physical order, without allocating an oversized group map.
                local=0
                for s,k,ordinal,arity in tree.layout_order():
                    pitch=pitches[s][ordinal]
                    if (s,k)==(seat,slot):
                        dead=tree.layout_dead(g.cards,g.cards[group-1])[ordinal]
                        inverse,actual=tree.layout_inverse(g.masks[seat],dead)
                        _check(actual==pitch,"policy row pitch mismatch")
                        return local,pitch,np.asarray(inverse)
                    local+=arity*pitch
                raise ValueError("invalid policy slot")
            _,_,offsets,inv=layout
            local,packed=offsets[seat][2*slot:2*slot+2]
            ordinal,pitch=divmod(packed,65536)
            _check(pitch==pitches[seat][ordinal],"policy row pitch mismatch")
            w=g.widths[seat]
            return local,pitch,np.asarray(inv[seat][ordinal*w:(ordinal+1)*w])

    def decision(self, group, index, node):
        w, k = self.game.widths[node.seat], len(node.edges)
        _check(type(group) is int and 0 <= group <= self.tree.groups and type(index) is int, "invalid policy group")
        nodes, local = (self.tree.group, index-self.tree.ntrunk) if group else (self.tree.trunk,index)
        _check(0 <= local < len(nodes) and nodes[local] is node and node.kind == "d", "wrong physical decision identity")
        if not group:
            return self.physical_words(node.offset, w*k)
        if self.current:
            pitches=self.current_pitches[group-1]
            local=sum(a*p for a,p in zip(self.current_prefix[index],pitches))
            pitch=pitches[node.seat]
            keep=(self.current_masks[node.seat] & np.uint64(1<<self.game.cards[group-1]))==0
            _check(int(np.count_nonzero(keep))==pitch,"current policy row pitch mismatch")
            out=np.zeros((k,w),"<f4")
            raw=self.physical_words(self.bases[group]+local,k*pitch)
            out[:,keep]=raw.reshape(k,pitch)
            return out.ravel()
        slot = self.tree.keys[index]
        local, pitch, inverse = self._policy_address(group,node.seat,slot)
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

    def verify_compressed(self,check=None):
        """Every compressed chunk + manifest, without decoding policy values.

        Explicit byte-integrity evidence only; callers must not relabel this
        as independent verification of the declared original-policy SHA.
        """
        with self.lock:
            initial=_file_identity(self.fp)
            directory(self.fp,self.digest)
            self.cache.clear()
            for i in range(len(self.index)):
                if check:check()
                data,_,checksum=self._raw_chunk(i)
                _check(sha256(data).hexdigest()==checksum,"corrupt policy chunk")
            _check(_file_identity(self.fp)==initial,"policy archive changed during verification")
        return dict(kind="compressed-byte-integrity/1",manifestSha256=self.digest,
                    declaredPolicySha256=self.meta["provenance"]["policySha256"],
                    compressedBytes=sum(x[1] for x in self.index),archiveBytes=initial[2],
                    verifiedChunks=len(self.index),compressedShaVerified=True,decodedPolicyVerified=False)

    def verify(self, check=None, *, workers=1, queue_bytes=DEFAULT_QUEUE_BYTES, timings=None):
        """Independent full decode; verify every reconstructed source byte."""
        per_chunk=_queue_config(workers,1,True,queue_bytes)
        times={} if timings is None else timings
        times.update(verify_workers=workers,verify_queue_reserved_bytes=per_chunk*workers,
                     verify_maximum_pending_chunks=0,verify_decode_task_s=0.,verify_wait_wall_s=0.,
                     verify_raw_read_wall_s=0.,verify_source_hash_wall_s=0.,
                     verify_compressed_hash_task_s=0.,verify_zstd_decode_task_s=0.,
                     verify_unshuffle_task_s=0.,verify_finite_check_task_s=0.)
        start=perf_counter()
        with self.lock:
            initial=_file_identity(self.fp)
            directory(self.fp,self.digest)
            self.cache.clear()
            source=sha256()
            abort=_ChunkAbort()
            pending=deque()
            def decoded(data,raw,checksum):
                try:
                    abort.check()
                    t=perf_counter()
                    detail={}
                    value=_decode_one(data,raw,checksum,detail)
                    abort.check()
                    return value,perf_counter()-t,detail
                except BaseException as exc:
                    abort.fail(exc);raise

            def reduce(result):
                value,elapsed,detail=result
                times["verify_decode_task_s"]+=elapsed
                for key,amount in detail.items():times[key]+=amount
                t=perf_counter()
                source.update(value)
                times["verify_source_hash_wall_s"]+=perf_counter()-t
                self.loads+=1

            def consume():
                _,future=pending.popleft()
                t=perf_counter()
                try:result=future.result()
                finally:times["verify_wait_wall_s"]+=perf_counter()-t
                reduce(result)

            with _chunk_pool(workers,abort,pending) as pool:
                for i in range(len(self.index)):
                    if check:check()
                    abort.check()
                    t=perf_counter()
                    data,raw,checksum=self._raw_chunk(i)
                    times["verify_raw_read_wall_s"]+=perf_counter()-t
                    if pool is None:
                        times["verify_maximum_pending_chunks"]=1
                        reduce(decoded(data,raw,checksum))
                    else:
                        pending.append((i,pool.submit(decoded,data,raw,checksum)))
                        times["verify_maximum_pending_chunks"]=max(times["verify_maximum_pending_chunks"],len(pending))
                        if len(pending)==workers:consume()
                    del data
                while pending:
                    if check:check()
                    consume()
            _check(source.hexdigest()==self.meta["provenance"]["policySha256"],"policy source hash mismatch")
            _check(_file_identity(self.fp)==initial,"policy archive changed during verification")
        times["verify_full_wall_s"]=perf_counter()-start
        return True

    def close(self):
        self.cache.clear()
        if hasattr(self,"layout_cache"):
            self.layout_cache.clear()
            self.layout_cache_bytes=0
        self.fp.close()


class PolicyStudy(StreamStudy):
    """Strategy-first API; normal S3 readers do not silently accept this layout."""
    def __init__(self,path,digest,*,admission=None):
        def open_blocks(path, digest):
            return PolicyBlocks(path, digest, admission=admission)
        super().__init__(path,digest,backend=open_blocks)

    def verify(self, check=None, *, workers=1, queue_bytes=DEFAULT_QUEUE_BYTES, timings=None):
        if self._blocks is None:
            raise ValueError("closed study")
        return self._blocks.verify(check,workers=workers,queue_bytes=queue_bytes,timings=timings)

    def verify_compressed(self, check=None):
        if self._blocks is None:
            raise ValueError("closed study")
        return self._blocks.verify_compressed(check)

    def _policy_report(self,path):
        key = self._key(path)
        p = self._position(key)
        n = self._node(p.index)
        masks = self._game.masks
        opponents = [_opponents(masks[s],masks[1-s],p.reach[1-s],p.dead) for s in (0,1)]
        joint = [[w*o for w,o in zip(ws,opp)] for ws,opp in zip(p.reach,opponents)]
        mass = fsum(joint[0]); chance = (1,45,1980)[len(p.board)-3] if len(self._game.board)==3 else (44 if p.group else 1)
        actor = n.seat if n.kind == "d" else None
        actions = _actions(n) if actor is not None else []
        frequencies = None
        if actor is not None and mass:
            weights = joint[actor]; total = fsum(weights)
            frequencies = [fsum(w*row[a] for w,row in zip(weights,p.mix) if w)/total for a in range(len(actions))]
        summary = dict(gameId=self.meta["gameId"],path=list(path),board=list(p.board),
                    kind={"d":"decision","c":"chance"}.get(n.kind,"terminal"),actor=actor,
                    actions=actions,potBb=(self._game.pot+sum(p.paid))/100,
                    absoluteReach=mass/self._initial/chance if path else 1.,frequencies=frequencies,
                    ev=[None,None],eq=[None,None],metricsState="not-materialized")
        return summary,p,opponents

    def policy_summary(self,path):
        return self._policy_report(path)[0]

    def policy_page(self,path,seat,start=0):
        _check(type(seat) is int and seat in (0,1) and type(start) is int and start>=0, "invalid seat/offset")
        s,p,opponents=self._policy_report(path); w=self._game.widths[seat]
        opp=opponents[seat]
        rows=[]
        for j in range(start,min(start+100,w)):
            mix=p.mix[j] if s["actor"]==seat else None
            rows.append(dict(combo=self._game.hands[seat][j],reach=p.reach[seat][j],
                             opponentMass=opp[j],jointMass=p.reach[seat][j]*opp[j],
                             strategy=mix.copy() if mix else None,ev=None,eq=None,actionEv=None))
        return dict(s,seat=seat,start=start,total=w,rows=rows)

    summary = policy_summary
    page = policy_page


def open_policy(path,digest,*,admission=None):
    return PolicyStudy(path,digest,admission=admission)
