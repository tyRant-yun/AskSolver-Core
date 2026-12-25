"""Internal E6M9 frozen source -> existing valued S3 Standard/Compact.

This is an export adapter, not a new Study encoding. CUDA teardown occurs before
opening the native source. Only one native representative and one decoded
physical bank are expanded at a time; no whole-tree physical spool is written.
"""
from array import array
from ctypes import c_int, c_void_p
from hashlib import sha256
from math import prod
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys

import numpy as np

from .archive import estimate, save_banks
from .capacity import Budget, MIB
from .store import _check
from .stream import _meta, _shapes
from .stream_eval import _library, evaluate
from .policy_archive import _witness_sha

PRODUCER = "gpu-native-frozen-s3/1"
MODES = ("full", "standard", "compact")
_RESERVE = 768 * MIB


def _gpu():
    # The installed worker uses sibling imports, and the decoder is its exact
    # physical policy export implementation. Host-only callers use the same code.
    root = str(Path(__file__).resolve().parents[1] / "cuda" / "worker")
    sys.path.insert(0, root)
    try:
        import audit, export_fast, packed_native
        return audit, export_fast, packed_native
    finally:
        sys.path.pop(0)


def requirements(physical, train, mode):
    _check(mode in MODES, "direct native S3 requires a valued archive mode")
    audit, _, native = _gpu()
    plan = native.requirements(physical, train)
    group = tuple(_shapes(physical))[1]
    values, policy, _ = (prod(shape) * 4 for shape in group)
    raw = 4 * max(audit.bank_sizes(physical))
    largest = plan["largestPullBytes"]
    # Conservative incremental serial bank bound: native copy + physical raw
    # + raw and quantized display/EV planes + codec/residual/copy/metadata.
    # Includes no pretend whole-tree FP32 reservation or unbounded futures.
    task = largest + raw + 4 * values + 8 * policy + 128 * MIB
    return dict(mode=mode, archiveEstimateBytes=estimate(physical, mode),
                nativeStagingUpperBytes=plan["diskUpperBytes"],
                estimatedTemporaryPeakBytes=plan["diskUpperBytes"]+estimate(physical, mode)+64*1024,
                nativePolicyReadbackBytes=plan["rawReadbackBytes"],
                physicalPolicyBytes=plan["physicalAverageBytes"],
                largestNativeBankBytes=largest, largestPhysicalBankBytes=raw,
                estimatedBankHostBytes=task,
                reopenHostEstimateBytes=plan["reopenEstimateBytes"] + task,
                encoderWorkers=1)


def encoder_identity():
    lib = _library()
    root = Path(__file__).resolve().parent
    _,export,native=_gpu()
    h = sha256()
    for path in (root/"gpu_frozen.py",root/"archive.py",root/"parallel_full.py",root/"stream_eval.py",
                 root/"replay.py",root/"codec.py",root/"capacity.py",root/"physical.py",
                 root/"frozen_source.py",root/"storage_target.py",Path(export.__file__),
                 Path(native.__file__),Path(lib._name)):
        h.update(sha256(path.read_bytes()).digest())
    return h.hexdigest()


def check_host(plan, room):
    # Room is measured after GPU teardown and before rebuilding geometry.
    # Host callers without the Windows monitor may pass their own bound.
    _check(type(room) is int and room >= 0, "invalid native study host allowance")
    _check(plan["reopenHostEstimateBytes"] <= room - _RESERVE,
           "insufficient host RAM or commit for native study replay")


class NativePhysicalSource:
    """One-use sequential compact physical source for stream_eval.evaluate."""
    def __init__(self, db, poll=lambda: None):
        self.db, self.poll = db, poll
        self.audit, export, _ = _gpu()
        lib = _library()  # same worker C++ scorer and scatter; no CUDA DLL needed
        lib.valid_bank.argtypes = [c_void_p, c_int, c_int]
        self.ranks = SimpleNamespace(lib=lib)
        self.decoder = export.Decoder(db.game, db.train, self.ranks)
        self.sizes = self.audit.bank_sizes(db.physical)
        self.raw_hash = sha256()
        self.bank_hashes = []
        self.seen_representatives = set()
        self.cached_key = None
        self.cached = None
        self.top_raw = self._native(0)
        self.started = False
        self.pos = 0
        self.maxNativeBankBytes = self.top_raw.itemsize * len(self.top_raw)
        self.maxPhysicalBankBytes = 0
        self.physicalBytes = 0

    def _native(self, k):
        self.poll()
        # NativePolicy._chunk authenticates SHA, byte length, value bounds and
        # handle identity before returning bytes. Keep raw E6M9 word bits intact.
        raw = array("f")
        _check(raw.itemsize == 4 and sys.byteorder == "little", "wrong native word ABI")
        for j in range(len(self.db.meta["banks"][k]["chunks"])):
            self.poll()
            raw.frombytes(self.db._chunk(k,j))
        expected = sum(c["bytes"] for c in self.db.meta["banks"][k]["chunks"])
        _check(len(raw)*4 == expected, "incomplete native bank")
        self.db._check_identity()
        self.seen_representatives.add(k)
        return raw

    def seek(self, offset):
        _check(offset == 0 and not self.started, "native physical source is sequential")
        self.started = True

    def read_words(self, count):
        self.poll()
        group = self.pos
        _check(self.started and group < len(self.sizes) and count == self.sizes[group],
               "native physical bank order or extent")
        if group:
            index = group-1
            k = self.decoder.orbit.indices[index] if self.decoder.orbit else index
            if self.cached_key != k:
                self.cached = None
                self.cached = self._native(k+1)
                self.cached_key = k
            raw = self.cached
            self.maxNativeBankBytes = max(self.maxNativeBankBytes, len(raw)*4)
            _check(count == 0 or len(raw) > 0, "missing native source bank")
            # A zero-length physical bank has no policy; do not invoke scatter.
            data, digest = self.decoder.run(raw, count, index, k) if count else (np.empty(0,"<f4"),sha256(b"").hexdigest())
        else:
            data, digest = self.top_raw, sha256(self.top_raw).hexdigest()
        self.audit.validate_bank(self.ranks, data, count, self.db.meta["rounds"])
        result = np.frombuffer(data, "<f4")
        _check(result.size == count, "wrong physical decoded bank")
        self.raw_hash.update(result)
        self.bank_hashes.append(digest)
        self.maxPhysicalBankBytes = max(self.maxPhysicalBankBytes, result.nbytes)
        self.physicalBytes += result.nbytes
        self.pos += 1
        self.db._check_identity()
        return result

    def top(self):
        raw = np.frombuffer(self.top_raw, "<f4")
        top = np.empty_like(raw)
        offset = 0
        for n in self.db.physical.trunk:
            if n.kind == "d":
                count = len(n.edges)*self.db.game.widths[n.seat]
                top[offset:offset+count] = raw[n.offset:n.offset+count]
                offset += count
        _check(offset == len(raw), "incomplete flop policy")
        return top

    def finish(self):
        self.poll()
        self.db._check_identity()
        _check(self.pos == len(self.sizes) and len(self.seen_representatives) == len(self.db.meta["banks"])
               and self.physicalBytes == self.db.meta["physicalAverageBytes"], "incomplete native physical decode")
        self.cached = None
        return dict(physicalPolicySha256=self.raw_hash.hexdigest(),
                    physicalBankSha256=list(self.bank_hashes),
                    physicalBytes=self.physicalBytes,
                    maxNativeBankBytes=self.maxNativeBankBytes,
                    maxPhysicalBankBytes=self.maxPhysicalBankBytes)


def save_native_s3(path, native_manifest_sha, output, *, mode, source_commit, expected,
                   budget=Budget(), cancel=None, poll=lambda:None, progress=None,
                   verify_quality=False, audit=False, host_room=None, source_verified=None):
    """Convert a pinned internal native freeze to the existing valued archive.

    expected is the trusted native producer receipt; source_commit is the
    pinned Core source commit provided by the producer host, not invented from
    a binary digest. Each source chunk is authenticated when consumed. A normal
    save performs no redundant whole-source scan or full numerical audit.
    """
    from .frozen_source import make_frozen_receipt, receipt_sha256, bind_consumed_policy
    from .storage_target import FULL,STANDARD,COMPACT,target_intent,target_expectation,verify_target_facets
    _, _, native = _gpu()
    path, output = Path(path), Path(output)
    _check(mode in MODES and output.suffix == ".rls" and path != output,
           "invalid native study target")
    _check(isinstance(expected, dict) and expected["manifestSha256"] == native_manifest_sha
           and path.stat().st_size == expected["archiveBytes"], "wrong native source receipt")
    begin = perf_counter()
    timings = {}
    def checked():
        poll()
        if cancel is not None and cancel():
            raise InterruptedError("native study cancelled")
    checked()
    with native.NativePolicy(path, native_manifest_sha) as db:
        plan = requirements(db.physical, db.train, mode)
        if host_room is not None:
            check_host(plan, host_room)
        m = db.meta
        for name in ("inputSha256","buildSha256","rounds","sourceQuality","mappingSha256","publicNodes"):
            _check(m[name] == expected[name], "native study source identity mismatch: "+name)
        _check(m["nativeAverageBytes"] == expected["nativeAverageBytes"], "native source byte mismatch")
        source = NativePhysicalSource(db, checked)
        summary = dict(inputSha256=m["inputSha256"],manifestSha256=None,algorithm=m["algorithm"],
                       rounds=m["rounds"],trainingLayout=m["trainingLayout"])
        meta = _meta(db.game, db.physical, summary)
        provenance = meta["provenance"]
        del provenance["manifestSha256"]  # never imply an RLP lock-reference
        source_basis="gpu-checkpoint-not-evaluated" if m["sourceQuality"] is not None else "not-evaluated"
        receipt = make_frozen_receipt(
            backend="gpu", encoding=native.FORMAT, input_sha256=m["inputSha256"],
            topology_sha256=_witness_sha(db.physical),game_id=meta["gameId"],
            source_commit=source_commit,build_sha256=m["buildSha256"],algorithm=m["algorithm"],
            rounds=m["rounds"],public_nodes=m["publicNodes"],scope="complete-tree",
            quality_basis=source_basis,source_quality=m["sourceQuality"] if m["sourceQuality"] is not None else {"basis":"not-evaluated"},
            artifact_sha256=native_manifest_sha,artifact_bytes=expected["archiveBytes"],
            logical_policy_bytes=m["physicalAverageBytes"],mapping_sha256=m["mappingSha256"],
            training_layout=m["trainingLayout"],precision={"flop":"fp32","turnRiver":"e6m9"})
        provenance.update(producer=PRODUCER,buildSha256=m["buildSha256"],
                          encoderSha256=encoder_identity(),nativeSourceManifestSha256=native_manifest_sha,
                          nativeBankDescriptorsSha256=sha256(native._json(m["banks"])).hexdigest(),
                          mappingSha256=m["mappingSha256"],sourceQuality=m["sourceQuality"],
                          frozenSource=receipt,frozenSourceSha256=receipt_sha256(receipt))
        decoded = {}
        target_profile={"full":FULL,"standard":STANDARD,"compact":COMPACT}[mode]
        intent=target_intent(target_profile,byte_audit=audit,quality_audit=verify_quality)
        provenance["targetIntent"]=intent
        witness={}
        def bind_source():
            decoded.update(source.finish())
            provenance.update(bind_consumed_policy(receipt,decoded["physicalPolicySha256"],decoded["physicalBytes"]))
            provenance.update(physicalBankSha256=decoded["physicalBankSha256"])
            if source_verified:
                source_verified()
        def banks():
            yield from evaluate(source,db.game,db.physical,timings=timings,cancel=cancel)
            bind_source()
        def readback(candidate,digest):
            from .physical import Physical
            from .capacity import directory
            checked()
            _check(bool(decoded),"native physical policy not fully decoded")
            with open(candidate,"rb") as fp:
                index,_,_=directory(fp,digest)
            with Physical(candidate,digest) as archive:
                _check(archive.meta["gameId"]==meta["gameId"] and archive.meta["storageMode"]==mode
                       and archive.meta["provenance"]["frozenSourceSha256"]==receipt_sha256(receipt)
                       and archive.meta["provenance"]["physicalPolicySha256"]==decoded["physicalPolicySha256"],
                       "native study readback identity mismatch")
                for key in ((0,0),(1,0),(1,1)):
                    checked()
                    policy,values,actions=archive._blocks._block(*key)
                    equity=values.reshape(-1,2,sum(db.game.widths))[:,1]
                    _check(all(np.isfinite(x).all() for x in (policy,values,actions)) and np.all(policy>=0)
                           and np.min(equity,initial=0)>=0 and np.max(equity,initial=1)<=1,
                           "invalid sampled S3 plane")
                profile=target_expectation(target_profile,"gpu","flop")
                actual=dict(profile=target_profile,mode=index["storageMode"],layout=index["layout"],
                            strategyEncoding=archive.meta["strategyEncoding"],
                            valueCoverage=profile["valueCoverage"],frozenSourceSha256=receipt_sha256(receipt),
                            physicalPolicySha256=decoded["physicalPolicySha256"],
                            verification=dict(byteScope="full-readback" if audit else "writer-index",
                                numericAudit="independent-physical-fp64" if verify_quality else "not-independent",
                                rootReadback=True,indexedOnAccess=True))
                witness.update(verify_target_facets(intent,actual,receipt,start_street="flop",
                    consumed_policy_sha256=decoded["physicalPolicySha256"],consumed_policy_bytes=decoded["physicalBytes"]))
        # Exact existing Standard/Compact encoder, including raw replay,
        # quantized replay, residual correction, root check and byte audit.
        if mode == "full":
            # Reuse the lossless physical encoder rather than running raw AND
            # decoded whole-tree replay. Default invokes the value-only ABI.
            from .parallel_full import write_groups,_quality,_value_root
            from .capacity import FORMAT,publish
            from .replay import Replay
            from .physical import Physical
            top=source.top()
            source.seek(0)
            source.read_words(source.sizes[0])
            ev=Replay(db.game,db.physical,top)
            br=Replay(db.game,db.physical,top) if verify_quality else None
            quality=None
            with publish(output,"full",estimate(db.physical,"full"),budget,cancel) as sink:
                def done(group):
                    checked()
                    if progress:
                        progress(group*49,2402)
                index,workers,_=write_groups(sink,db.physical,ev,br,1,
                    lambda group:source.read_words(source.sizes[group]),done,timings=timings)
                bind_source()
                checked()
                if verify_quality:
                    root,quality=_quality(db.game,top,db.physical,ev,br)
                else:
                    root,values=_value_root(db.game,top,db.physical,ev,cancel=cancel)
                    provenance["physicalRootEvBb"]=values
                sink.write_block(root)
                index.append([0,0,len(root),sha256(root).hexdigest()])
                if progress:
                    progress(2402,2402)
                errors=dict.fromkeys(("strategy","normalization","evBb","eq","actionEvBb"),0.)
                meta.update(storage=FORMAT,storageMode="full")
                _check(len(index)==2402,"incomplete native Full archive")
                manifest=sink.finish(dict(storageMode="full",meta=meta,layout="physical",
                    blocks=index,maximumError=errors),timings=timings)
                size=sink.tell()
                if audit:
                    with Physical(sink.fp.name,manifest) as db_read:
                        db_read.verify(checked)
                readback(sink.fp.name,manifest)
                checked()
            result=dict(manifestSha256=manifest,mode="full",gameId=meta["gameId"],
                        nodes=db.physical.nodes,handCounts=db.game.widths,archiveBytes=size,
                        totalBytes=size+budget.cache_bytes,checkpointBytes=budget.checkpoint_bytes,
                        temporaryPeakBytes=size,maximumError=errors,saveTimings=timings,
                        **({"quality":quality} if quality is not None else {}))
        else:
            result = save_banks(output,db.game,db.physical,meta,source.top(),banks(),
                                mode=mode,budget=budget,progress=progress,cancel=cancel,
                                verify_quality=verify_quality,audit=audit,workers=1,timings=timings,validate=readback)
        result.update(pipeline=PRODUCER,requestedMode=mode,actualMode=result["mode"],
                      frozenSource=receipt,frozenSourceSha256=receipt_sha256(receipt),
                      sourceQuality=m["sourceQuality"],sourceQualityBasis=source_basis,
                      archiveByteVerified=bool(audit),archiveSemanticVerified=False,archiveSampledReadback=True,
                      nativeStageBytes=expected["archiveBytes"],nativeSourceVerified=True,
                      nativeSourceReadBytes=db.bytesRead,
                      physicalPolicySha256=decoded["physicalPolicySha256"],
                      physicalBankSha256=decoded["physicalBankSha256"],
                      physicalDecodeBytes=decoded["physicalBytes"],logicalPolicyBytesConsumed=decoded["physicalBytes"],
                      targetIntent=intent,targetWitness=witness,
                      maxNativeBankBytes=decoded["maxNativeBankBytes"],
                      maxPhysicalBankBytes=decoded["maxPhysicalBankBytes"],
                      plan=plan,temporaryPeakEstimateBytes=plan["estimatedTemporaryPeakBytes"],
                      seconds=perf_counter()-begin)
        if not verify_quality:
            result["quality"]="not-evaluated"
        return result

LEASE_FORMAT = "asksolver-gpu-native-recovery/1"
LEASE_LIMIT = 64*1024  # 64 KiB, included in transient disk admission


def seal_native_lease(path, receipt, *, source_commit, mode, plan, audit=False, verify_quality=False):
    """Durable writer-index receipt after successful GPU/context teardown."""
    import os, re
    import json
    from tempfile import NamedTemporaryFile
    from stat import S_ISREG
    from .storage_target import FULL, STANDARD, COMPACT, target_intent
    path = Path(path)
    st=path.lstat()
    _check(S_ISREG(st.st_mode) and not path.is_symlink() and st.st_size==receipt["archiveBytes"]
           and path.suffix==".native", "wrong frozen lease source")
    _check(isinstance(source_commit,str) and re.fullmatch(r"[0-9a-f]{40}",source_commit),
           "missing Core source pin")
    intent=target_intent({"full":FULL,"standard":STANDARD,"compact":COMPACT}[mode],
                         byte_audit=audit,quality_audit=verify_quality)
    lease=dict(format=LEASE_FORMAT,nativeFile=path.name,nativeReceipt=receipt,
               sourceCommit=source_commit,requestedMode=mode,targetIntent=intent,
               contextVerified=True,writerIndexVerified=True,archiveByteVerified=False,studyPlan=plan)
    raw=json.dumps(lease,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    _check(len(raw)<=LEASE_LIMIT,"native lease exceeds capacity")
    dest=path.with_suffix(".native.receipt.json")
    _check(not os.path.lexists(dest),"native lease already exists")
    tmp=None
    try:
        with NamedTemporaryFile(dir=path.parent,prefix=".native-lease-",suffix=".partial",delete=False) as fp:
            tmp=Path(fp.name)
            _check(fp.write(raw)==len(raw),"short native lease write")
            fp.flush();os.fsync(fp.fileno())
        if os.name=="nt":tmp.rename(dest)
        else:os.link(tmp,dest)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    return dict(leasePath=str(dest),leaseSha256=sha256(raw).hexdigest(),leaseBytes=len(raw))


def resume_native_s3(lease_path, lease_sha, output, *, mode, budget=Budget(),
                     cancel=None, poll=lambda:None, progress=None, host_room=None):
    """Explicit recovery: authenticate the whole retained source, never train.
    Source remains owned by the caller until the new target is registered.
    """
    import json
    from stat import S_ISREG
    from .storage_target import FULL,STANDARD,COMPACT,target_intent
    lease_path,output=Path(lease_path),Path(output)
    st=lease_path.lstat()
    _check(S_ISREG(st.st_mode) and not lease_path.is_symlink() and 0<st.st_size<=LEASE_LIMIT,
           "invalid native recovery lease")
    raw=lease_path.read_bytes()
    _check(len(raw)==st.st_size and sha256(raw).hexdigest()==lease_sha,
           "unexpected native recovery lease")
    lease=json.loads(raw)
    names={"format","nativeFile","nativeReceipt","sourceCommit","requestedMode","targetIntent",
           "contextVerified","writerIndexVerified","archiveByteVerified","studyPlan"}
    _check(type(lease) is dict and set(lease)==names and lease["format"]==LEASE_FORMAT
           and lease["contextVerified"] is True and lease["writerIndexVerified"] is True
           and lease["archiveByteVerified"] is False and lease["requestedMode"]==mode,
           "incompatible native recovery lease")
    intent=lease["targetIntent"]
    _check(intent==target_intent({"full":FULL,"standard":STANDARD,"compact":COMPACT}[mode],
                                  byte_audit=intent["audit"]=="independent-full",quality_audit=intent["qualityAudit"]),
           "native recovery target changed")
    basename=lease["nativeFile"]
    _check(type(basename) is str and Path(basename).name==basename and "/" not in basename and "\\" not in basename
           and basename.endswith(".native"),"unsafe native recovery path")
    source=lease_path.parent/basename
    _check(lease_path==source.with_suffix(".native.receipt.json") and output.parent.resolve()==source.parent.resolve(),
           "native recovery outside its library")
    receipt=lease["nativeReceipt"]
    st=source.lstat()
    _check(S_ISREG(st.st_mode) and not source.is_symlink() and st.st_size==receipt["archiveBytes"],
           "native recovery source extent changed")
    def checked():
        poll()
        if cancel is not None and cancel():raise InterruptedError("native recovery cancelled")
    checked()
    if host_room is not None:check_host(lease["studyPlan"],host_room)
    _,_,native=_gpu()
    with native.NativePolicy(source,receipt["manifestSha256"]) as db:
        _check(requirements(db.physical,db.train,mode)==lease["studyPlan"],"native recovery geometry changed")
        for field in ("inputSha256","buildSha256","rounds","sourceQuality","mappingSha256","publicNodes"):
            _check(db.meta[field]==receipt[field],"native recovery identity mismatch: "+field)
        db.verify_all(checked)  # uncertain recovery, never normal save's duplicate source scan
    checked()
    result=save_native_s3(source,receipt["manifestSha256"],output,mode=mode,
        source_commit=lease["sourceCommit"],expected=receipt,budget=budget,
        cancel=cancel,poll=poll,progress=progress,audit=intent["audit"]=="independent-full",
        verify_quality=intent["qualityAudit"],host_room=host_room)
    result.update(recoveredFrozenSource=True,retainedNativeSourcePath=str(source),retainedLeasePath=str(lease_path))
    return result
