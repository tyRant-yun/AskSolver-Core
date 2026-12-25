"""Durable CPU policy-source handle. Recovery encodes a frozen strategy, never trains."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from stat import S_ISDIR, S_ISREG
from tempfile import TemporaryDirectory

import numpy as np

from . import compact, frozen_policy

NAME = "cpu-frozen-source.json"
MAX_RECEIPT = 256 * 1024
FORMAT = "asksolver-cpu-frozen-recovery/1"
HEX = re.compile(r"[a-f0-9]{64}\Z")


def _plain(path, directory=False):
    st = path.lstat()
    if not (S_ISDIR(st.st_mode) if directory else S_ISREG(st.st_mode)):
        raise ValueError("unexpected frozen source path")
    if getattr(st, "st_file_attributes", 0) & 0x400:
        raise ValueError("redirected frozen source path")
    return st


@contextmanager
def job_folder(args, dest, root):
    """Legacy jobs remain temporary; explicitly requested source is retained."""
    provided = getattr(args, "freeze_dir", None)
    if args.action == "plan" or provided is None:
        if args.action == "resume":
            raise ValueError("missing frozen source directory")
        with TemporaryDirectory(dir=dest.parent) as temp:
            yield Path(temp), False
        return
    folder = Path(provided)
    if (not folder.is_absolute() or folder.parent != root or folder.parent.resolve() != root
            or not re.fullmatch(r"\.cpu-frozen-[A-Za-z0-9_-]{1,80}", folder.name)):
        raise ValueError("frozen source must be an explicit direct child of the library")
    _plain(root, True)
    if args.action != "resume":
        folder.mkdir()  # exclusive, never replace or adopt an existing directory
    _plain(folder, True)
    yield folder, True
    # The caller records source receipt before saving. Product owns deletion
    # after positively verified archive readback or explicit user discard.
    # A failed save/cancel must never silently discard completed training.


def _member_identity(path):
    st=_plain(path)
    return [str(st.st_dev),str(st.st_ino),str(st.st_size),str(st.st_mtime_ns)]


def _members(folder, packed):
    names=["topology.tsv",frozen_policy.DATA if packed else "policy.f32"]
    if packed:
        names.append(frozen_policy.DESCRIPTOR)
    if os.path.lexists(folder/"plan"):
        _plain(folder/"plan", True)
        if set(p.name for p in (folder/"plan").iterdir())!={"topology.tsv"}:
            raise ValueError("unknown frozen plan artifact")
        names.append("plan/topology.tsv")
    top={n.split("/")[0] for n in names}
    if {p.name for p in folder.iterdir()}!=top:
        raise ValueError("unknown frozen source artifact")
    return {name:_member_identity(folder/name) for name in names}


def _validate_members(folder, members, *, partial=False):
    if type(members) is not dict or not members or set(members)-{
            "topology.tsv","policy.f32",frozen_policy.DATA,frozen_policy.DESCRIPTOR,"plan/topology.tsv"}:
        raise ValueError("invalid frozen source member list")
    _plain(folder,True)
    top={n.split("/")[0] for n in members}|{NAME}
    current={p.name for p in folder.iterdir()}
    if current-top or (not partial and current!=top):
        raise ValueError("unknown or incomplete frozen source directory")
    if "plan" in current:
        _plain(folder/"plan",True)
        entries={p.name for p in (folder/"plan").iterdir()}
        if entries-{"topology.tsv"} or (not partial and entries!={"topology.tsv"}):
            raise ValueError("unknown frozen plan artifact")
    for name,identity in members.items():
        path=folder/name
        if not os.path.lexists(path):
            if partial: continue
            raise ValueError("missing frozen source member")
        if _member_identity(path)!=identity:
            raise ValueError("frozen source member changed")


def _canonical(raw):
    return json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _pairs(pairs):
    raw = dict(pairs)
    if len(raw) != len(pairs):
        raise ValueError("duplicate frozen recovery field")
    return raw


def training_request(args):
    # Target archive mode and budgets are separate intentions. Training
    # settings are fixed provenance, not options to reinterpret on resume.
    return {name:getattr(args,name) for name in (
        "bits","threads","rounds","symmetry","time_ms","target","interval",
        "audit","native_export","quality_cadence","quality_max_gap")}


def quality(provenance):
    return {name:provenance[name] for name in (
        "evCbb","brCbb","trainingEvCbb","trainingBrCbb","halfCbb","rounds",
        "stop","targetCbb","targetMet","solverTargetMet","auditRequested","scoreSource")}


def _pins(frame, folder, g, tree, packed, bits, cancel):
    topology = folder/"topology.tsv"
    _plain(topology)
    pins=dict(inputSha256=sha256(frame).hexdigest(), topologySha256=compact.witness(tree,topology))
    slots = tree.turn_cells+tree.river_cells
    path=folder/(frozen_policy.DATA if packed else "policy.f32")
    initial=_plain(path)
    if packed:
        _plain(folder/frozen_policy.DESCRIPTOR)
        with frozen_policy.PackedPhysicalPolicy(folder,slots,bits) as source:
            pins.update(source.capture(cancel))
    else:
        if initial.st_size!=4*slots:
            raise ValueError("invalid frozen policy length")
        h=sha256()
        with path.open("rb") as source:
            for offset in range(0,slots,frozen_policy.SCAN_WORDS):
                if cancel and cancel():
                    raise InterruptedError("frozen policy capture cancelled")
                count=min(frozen_policy.SCAN_WORDS,slots-offset)
                raw=np.fromfile(source,"<f4",count=count)
                if raw.size!=count or not np.isfinite(raw).all() or np.any(raw<0):
                    raise ValueError("invalid frozen policy cells")
                h.update(raw)
            if source.read(1):
                raise ValueError("trailing frozen policy bytes")
            compact._unchanged(path,initial,source)
        pins["policySha256"]=h.hexdigest()
    return pins,initial.st_size,slots


def seal(args, frame, folder, provenance, native, native_timings, cancel):
    from .frozen_source import make_frozen_receipt, receipt_sha256
    g,tree=compact.geometry(frame)
    pins,bytes_,slots=_pins(frame,folder,g,tree,args.native_export,args.bits,cancel)
    pinned=dict(provenance,**pins)
    source_quality=quality(pinned)
    receipt=make_frozen_receipt(
        backend="cpu", encoding=pinned.get("policySourceEncoding","physical-average/2"),
        input_sha256=pins["inputSha256"], topology_sha256=pins["topologySha256"],
        game_id=compact.metadata(g,tree,pinned)["gameId"], source_commit=args.source,
        build_sha256=args.pin, algorithm="compact-dcfr/2", rounds=pinned["rounds"],
        public_nodes=tree.nodes, scope="complete-tree",
        quality_basis="physical-source" if pinned["scoreSource"]=="physical" else "training-source",
        source_quality=source_quality, artifact_sha256=pins.get("nativePolicySha256",pins["policySha256"]),
        artifact_bytes=bytes_, logical_policy_bytes=4*slots,policy_sha256=pins["policySha256"],
        mapping_sha256=pins.get("nativePolicyDescriptorSha256"),
        training_layout={"physicalSlots":slots,"startStreet":pinned["startStreet"],"symmetry":pinned["symmetry"]},
        precision={"bits":args.bits,"experimental":args.bits==8})
    record=dict(format=FORMAT, receipt=receipt, receiptSha256=receipt_sha256(receipt),
                provenance=pinned, trainingRequest=training_request(args), native=native,
                nativeTimings=native_timings, members=_members(folder,args.native_export))
    raw=_canonical(record)
    if len(raw)>MAX_RECEIPT:
        raise ValueError("oversized frozen recovery receipt")
    path=folder/NAME
    with path.open("xb") as fp:
        fp.write(raw);fp.flush();os.fsync(fp.fileno())
    return record,sha256(raw).hexdigest()


def _record(folder, expected, expected_source):
    from .frozen_source import validate_frozen_receipt, receipt_sha256
    if not isinstance(expected,str) or not HEX.fullmatch(expected) or not isinstance(expected_source,str) or not HEX.fullmatch(expected_source):
        raise ValueError("trusted frozen source and recovery digests required")
    path=folder/NAME
    st=_plain(path)
    if st.st_size>MAX_RECEIPT:
        raise ValueError("oversized frozen recovery receipt")
    raw=path.read_bytes()
    if len(raw)!=st.st_size or sha256(raw).hexdigest()!=expected:
        raise ValueError("frozen recovery receipt changed")
    record=json.loads(raw,object_pairs_hook=_pairs)
    if (not isinstance(record,dict) or set(record)!={"format","receipt","receiptSha256","provenance","trainingRequest","native","nativeTimings","members"}
            or record["format"]!=FORMAT or record["receiptSha256"]!=expected_source
            or receipt_sha256(validate_frozen_receipt(record["receipt"]))!=expected_source):
        raise ValueError("frozen source contract mismatch")
    return record


def restore(args, frame, folder):
    from .frozen_source import canonical_sha
    record=_record(folder,getattr(args,"recovery_sha256",None),getattr(args,"frozen_receipt_sha256",None))
    if record["trainingRequest"]!=training_request(args):
        raise ValueError("frozen source contract mismatch")
    _validate_members(folder,record["members"])
    p=record["provenance"]
    g,tree=compact.geometry(frame)
    slots=tree.turn_cells+tree.river_cells
    _plain(folder/"topology.tsv")
    if (canonical_sha(quality(p))!=record["receipt"]["sourceQualitySha256"]
            or p["sourceCommit"]!=args.source or p["candidateSha256"]!=args.pin
            or p["inputSha256"]!=sha256(frame).hexdigest()
            or p["topologySha256"]!=compact.witness(tree,folder/"topology.tsv")
            or p["bits"]!=args.bits or record["receipt"]["gameId"]!=compact.metadata(g,tree,p)["gameId"]):
        raise ValueError("frozen source identity mismatch")
    # Compare length and descriptor before reserving a target writer. Actual
    # bytes are authenticated by the consuming bank reader before publish,
    # never by substituting a new training job or a second whole spool scan.
    policy=folder/(frozen_policy.DATA if args.native_export else "policy.f32")
    if _plain(policy).st_size!=record["receipt"]["artifactBytes"]:
        raise ValueError("frozen source size mismatch")
    if args.native_export:
        _plain(folder/frozen_policy.DESCRIPTOR)
        with frozen_policy.PackedPhysicalPolicy(folder,slots,args.bits) as fp:
            fp.bind_expected(p)
    elif _plain(policy).st_size!=4*slots:
        raise ValueError("frozen source size mismatch")
    return record,g,tree

def release_source(folder, root, recovery_sha256, frozen_receipt_sha256, archive, manifest_sha256):
    """Explicit post-catalog cleanup. Verify actual archive source/root, then
    remove only original owned file identities. A partial unlink can be retried.
    Never scan a library for candidates, follow links, or unlink unknown files.
    """
    from .store import open_study
    from .capacity import directory
    from .policy_archive import open_policy, LAYOUT
    root=Path(root).resolve()
    folder,archive=Path(folder),Path(archive)
    if (folder.parent!=root or archive.parent!=root or folder.parent.resolve()!=root
            or not re.fullmatch(r"\.cpu-frozen-[A-Za-z0-9_-]{1,80}",folder.name)
            or not HEX.fullmatch(manifest_sha256)):
        raise ValueError("invalid frozen source cleanup path")
    _plain(root,True);_plain(archive)
    with archive.open("rb") as fp:
        stored,_,_=directory(fp,manifest_sha256)
    reader=open_policy if stored["layout"]==LAYOUT else open_study
    with reader(archive,manifest_sha256) as db:
        if db.meta["provenance"].get("frozenSourceSha256")!=frozen_receipt_sha256:
            raise ValueError("archive is not this frozen source")
        if stored["layout"]!=LAYOUT:
            if db.summary([])["board"]!=db.meta["game"]["board"]:
                raise ValueError("archive root mismatch")
        else:
            # Strategy-only readback must not materialize any values.
            node=db.policy_summary([])
            if node["board"]!=db.meta["game"]["board"] or node["ev"]!=[None,None] or node["eq"]!=[None,None]:
                raise ValueError("archive root mismatch")
    if not os.path.lexists(folder):
        return dict(released=True,removedBytes=0,alreadyAbsent=True)
    _plain(folder,True)
    record=_record(folder,recovery_sha256,frozen_receipt_sha256)
    _validate_members(folder,record["members"],partial=True)
    removed=0
    for name,identity in record["members"].items():
        path=folder/name
        if os.path.lexists(path):
            if _member_identity(path)!=identity:
                raise ValueError("frozen source changed during cleanup")
            path.unlink()
            removed+=int(identity[2])
    if os.path.lexists(folder/"plan"):
        _plain(folder/"plan",True);(folder/"plan").rmdir()
    # Receipt must remain until all recorded files are absent.
    _record(folder,recovery_sha256,frozen_receipt_sha256)
    receipt=folder/NAME;removed+=receipt.stat().st_size
    receipt.unlink();folder.rmdir()
    return dict(released=True,removedBytes=removed,alreadyAbsent=False)
