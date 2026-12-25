"""Explicit opt-in host bridge: pinned GPU native freeze -> policy-lossless-1.

No GPU training, RLP intermediate, value replay, or changed wire encoding.
The decoded physical average stream is exactly the legacy worker export.
This adapter is not yet called by Product's GPU save selector.
"""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from . import gpu_frozen, policy_archive
from .capacity import Budget, MIB
from .frozen_source import bind_consumed_policy, make_frozen_receipt, receipt_sha256
from .storage_target import POLICY, target_expectation, target_intent, verify_target_facets
from .store import _check
from .stream import _meta

PRODUCER = "gpu-native-frozen-policy/1"


class LogicalChunks:
    """Bridge native physical banks to the existing bounded 1MiB policy writer."""
    def __init__(self, source):
        self.source, self.bank, self.at, self.group = source, None, 0, 0
        self.source.seek(0)

    def _advance(self):
        self.bank, self.at = None, 0
        while self.group < len(self.source.sizes):
            count = self.source.sizes[self.group]
            self.group += 1
            bank = self.source.read_words(count)
            if count:
                self.bank = memoryview(bank).cast("B").toreadonly()
                return True
        return False

    def read(self, size):
        _check(type(size) is int and 0 <= size <= policy_archive.CHUNK and size%4 == 0,
               "invalid GPU policy chunk read")
        result = bytearray(size)
        at = 0
        while at < size:
            if self.bank is None or self.at == len(self.bank):
                if not self._advance():
                    break
            count = min(size-at, len(self.bank)-self.at)
            result[at:at+count] = self.bank[self.at:self.at+count]
            self.at += count
            at += count
        return memoryview(result)[:at].toreadonly()

    def finish(self):
        _check(self.bank is None or self.at == len(self.bank), "unconsumed GPU policy bytes")
        # Trailing zero-length banks still belong to the authenticated source.
        _check(not self._advance(), "extra GPU policy bytes")
        return self.source.finish()


def requirements(physical, train, *, workers=1, level=1, queue_bytes=policy_archive.DEFAULT_QUEUE_BYTES,
                 verify_chunks=False):
    audit, _, native = gpu_frozen._gpu()
    plan = native.requirements(physical, train)
    expected = plan["physicalAverageBytes"]
    count = (expected+policy_archive.CHUNK-1)//policy_archive.CHUNK
    estimate = expected + count*(policy_archive.CHUNK//255+1024) + MIB
    codec_queue = policy_archive._queue_config(workers,level,verify_chunks,queue_bytes)*workers
    physical_bank = 4*max(audit.bank_sizes(physical))
    # The exact native reopen estimate includes mapping geometry. Allow one
    # representative, current physical bank, flop words and conservative
    # additional scatter/codec scratch; no whole-tree FP32 spool or value planes.
    host = (plan["reopenEstimateBytes"] + plan["largestPullBytes"] +
            3*physical_bank + codec_queue + 64*MIB)
    return dict(profile=POLICY, archiveEstimateBytes=estimate,
                nativeStagingUpperBytes=plan["diskUpperBytes"],
                estimatedTemporaryPeakBytes=plan["diskUpperBytes"]+estimate,
                physicalPolicyBytes=expected, largestPhysicalBankBytes=physical_bank,
                largestNativeBankBytes=plan["largestPullBytes"],
                reopenHostEstimateBytes=host, encoderWorkers=workers,
                codecQueueBytes=codec_queue, valueEvaluationBytes=0)


def encoder_identity():
    """Bind the actual host decoder and unchanged policy encoding implementation."""
    lib = gpu_frozen._library()
    root = Path(__file__).resolve().parent
    _, export, native = gpu_frozen._gpu()
    paths = (Path(__file__),root/"gpu_frozen.py",root/"policy_archive.py",root/"codec.py",
             root/"capacity.py",root/"frozen_source.py",root/"storage_target.py",
             Path(export.__file__),Path(native.__file__),Path(lib._name))
    return sha256(b"".join(sha256(path.read_bytes()).digest() for path in paths)).hexdigest()


def save_native_policy(path, native_manifest_sha, output, *, source_commit, expected,
                       budget=Budget(), cancel=None, poll=lambda:None, progress=None,
                       host_room=None, audit=False, workers=1, level=1,
                       queue_bytes=policy_archive.DEFAULT_QUEUE_BYTES, verify_chunks=False):
    """Authenticate the pinned producer, convert one group, write the existing
    lossless physical policy chunks, verify the root, then publish atomically.
    Source retirement remains with the actual producer/handoff lifecycle.
    """
    start = perf_counter()
    _, _, native = gpu_frozen._gpu()
    path, output = Path(path).resolve(), Path(output).resolve()
    _check(output.suffix == ".rls" and path != output, "invalid native policy target")
    _check(type(expected) is dict and expected["manifestSha256"] == native_manifest_sha
           and path.stat().st_size == expected["archiveBytes"], "wrong native source receipt")

    def checked():
        poll()
        if cancel is not None and cancel():
            raise InterruptedError("native policy cancelled")

    checked()
    with native.NativePolicy(path, native_manifest_sha) as db:
        plan = requirements(db.physical,db.train,workers=workers,level=level,
                            queue_bytes=queue_bytes,verify_chunks=verify_chunks)
        if host_room is not None:
            _check(type(host_room) is int and host_room >= 0 and
                   plan["reopenHostEstimateBytes"] <= host_room - 768*MIB,
                   "insufficient host RAM or commit for native policy encoding")
        m = db.meta
        for key in ("inputSha256","buildSha256","rounds","sourceQuality","mappingSha256",
                    "publicNodes","nativeAverageBytes"):
            _check(m[key] == expected[key], "native policy source identity mismatch: "+key)
        _check(len(db.game.board) == 3, "native policy supports flop-start only")
        source = gpu_frozen.NativePhysicalSource(db,checked)
        chunks = LogicalChunks(source)
        summary = dict(inputSha256=m["inputSha256"],manifestSha256=None,algorithm=m["algorithm"],
                       rounds=m["rounds"],trainingLayout=m["trainingLayout"])
        meta = _meta(db.game,db.physical,summary)
        provenance = meta["provenance"]
        # This is not an RLP, never create the legacy RLP lock-reference property.
        del provenance["manifestSha256"]
        quality = m["sourceQuality"]
        receipt = make_frozen_receipt(
            backend="gpu", encoding=native.FORMAT, input_sha256=m["inputSha256"],
            topology_sha256=policy_archive._witness_sha(db.physical),game_id=meta["gameId"],
            source_commit=source_commit,build_sha256=m["buildSha256"],algorithm=m["algorithm"],
            rounds=m["rounds"],public_nodes=m["publicNodes"],scope="complete-tree",
            quality_basis="gpu-checkpoint-not-evaluated" if quality else "not-evaluated",
            source_quality=quality if quality is not None else {"basis":"not-evaluated"},
            artifact_sha256=native_manifest_sha,artifact_bytes=expected["archiveBytes"],
            logical_policy_bytes=m["physicalAverageBytes"],mapping_sha256=m["mappingSha256"],
            training_layout=m["trainingLayout"],precision={"flop":"fp32","turnRiver":"e6m9"})
        intent = target_intent(POLICY,byte_audit=audit)
        provenance.update(producer=PRODUCER,backend="resident-gpu",buildSha256=m["buildSha256"],
                          encoderSha256=encoder_identity(),topologySha256=receipt["topologySha256"],
                          sourceManifestSha256=native_manifest_sha,nativeSourceManifestSha256=native_manifest_sha,
                          nativeBankDescriptorsSha256=sha256(native._json(m["banks"])).hexdigest(),
                          mappingSha256=m["mappingSha256"],sourceQuality=quality,targetIntent=intent)
        decoded,witness = {},{}

        def finalize(policy_digest):
            decoded.update(chunks.finish())
            _check(policy_digest == decoded["physicalPolicySha256"], "native logical policy hash mismatch")
            provenance.update(bind_consumed_policy(receipt,policy_digest,decoded["physicalBytes"]),
                              policySha256=policy_digest,physicalBankSha256=decoded["physicalBankSha256"])
            # sourceKind names the logical resident physical policy, not the
            # underlying producer format; frozenSource.encoding names the latter.
            source_quality = dict(quality="not-evaluated",rounds=m["rounds"],
                                  stopReason=quality["stopReason"] if quality else None,
                                  checkpointHalfPct=quality["halfPct"] if quality else None)
            return dict(meta,sourceKind="resident-policy/1",qualityBasis="gpu-checkpoint-not-evaluated",
                        sourceQuality=source_quality)

        def validate(candidate,digest):
            checked()
            with policy_archive.open_policy(candidate,digest) as reopened:
                p = reopened.meta["provenance"]
                _check(reopened.meta["gameId"] == meta["gameId"] and
                       p["frozenSourceSha256"] == receipt_sha256(receipt) and
                       p["policySha256"] == decoded["physicalPolicySha256"] and
                       p["nativeSourceManifestSha256"] == native_manifest_sha,
                       "native policy readback identity mismatch")
                root = reopened.policy_summary([])
                _check(root["gameId"] == meta["gameId"] and root["ev"] == [None,None] and
                       root["eq"] == [None,None], "invalid strategy-only root readback")
                if audit:
                    _check(reopened.verify(checked,workers=workers,queue_bytes=queue_bytes),
                           "native policy full byte readback failed")
                actual = dict(profile=POLICY,mode="compact",layout=policy_archive.LAYOUT,
                              strategyEncoding=reopened.meta["strategyEncoding"],
                              valueCoverage=target_expectation(POLICY,"gpu","flop")["valueCoverage"],
                              frozenSourceSha256=p["frozenSourceSha256"],physicalPolicySha256=p["policySha256"],
                              verification=dict(byteScope="full-readback" if audit else "writer-index",
                                                numericAudit="not-independent",rootReadback=True,indexedOnAccess=True))
                witness.update(verify_target_facets(intent,actual,receipt,start_street="flop",
                                                    consumed_policy_sha256=decoded["physicalPolicySha256"],
                                                    consumed_policy_bytes=decoded["physicalBytes"]))
            db._check_identity()
            checked()

        result = policy_archive._write_policy(chunks,m["physicalAverageBytes"],output,finalize,
                   budget=budget,cancel=cancel,progress=progress,level=level,start=start,
                   workers=workers,queue_bytes=queue_bytes,verify_chunks=verify_chunks,validate=validate)
        # Native chunk authentication is performed inside NativePhysicalSource;
        # no dummy callback is supplied to the common chunk writer.
        result["writerVerification"].update(sourceBankShaAuthenticated=True,
                                             frozenRawAndLogicalAuthenticated=True)
        result.update(mode="compact",pipeline=PRODUCER,requestedProfile=POLICY,actualProfile=POLICY,
                      nodes=m["publicNodes"],handCounts=m["handCounts"],frozenSource=receipt,frozenSourceSha256=receipt_sha256(receipt),
                      targetIntent=intent,targetWitness=witness,plan=plan,
                      physicalBankSha256=decoded["physicalBankSha256"],physicalPolicySha256=decoded["physicalPolicySha256"],
                      logicalPolicyBytesConsumed=decoded["physicalBytes"],nativeSourceRetention="retained",
                      nativeSourceVerified=True,archiveSampledReadback=True,
                      archiveByteVerified=bool(audit),archiveSemanticVerified=False,
                      nativeReadBytes=db.bytesRead,maxPhysicalBankBytes=decoded["maxPhysicalBankBytes"],
                      maxNativeBankBytes=decoded["maxNativeBankBytes"])
        return result
