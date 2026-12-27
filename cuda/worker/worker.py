"""One process per command. stdout is one JSON result. No CPU solve route."""

import argparse
import ctypes as C
import json
import os
import sys
from math import isfinite
from contextlib import ExitStack, closing
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import perf_counter as now
from time import sleep
from uuid import UUID, uuid4

import audit
import e6m9
import resident_layout
from build import DLL
from game import (
    DCFR,
    FORMAT,
    HERE,
    LIMIT,
    MAX_CHECKPOINTS,
    MAX_TIMEOUT_SECONDS,
    RESERVE,
    RUNTIME,
    Game,
    Tree,
    check,
    integer,
    loads,
    policy_algorithm,
    round_limit,
    valid_delay,
)
from reader import ARCHIVE_SUFFIX, write_manifest

PROTOCOL = "riverline-cuda-worker/1"
DEFAULT_ROUNDS = 256
DEFAULT_TIMEOUT_SECONDS = 600
DEFAULT_SAVE_TIMEOUT_SECONDS = 600
DEFAULT_RECOVERY_TIMEOUT_SECONDS = 600
MAX_INPUT_BYTES = 512 * 1024


class Cancelled(Exception):
    pass


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def build_hash(*, native=False):
    h = sha256()
    runtime = [
        HERE / (name + ".py")
        for name in (
            "worker",
            "driver",
            "game",
            "training",
            "discount",
            "e6m9",
            "resident_layout",
            "river_fast",
            "export_fast",
            "monitor",
            "audit",
            "build",
            "reader",
        )
    ]
    if native:
        runtime.append(HERE / "packed_native.py")
    for f in sorted([*runtime, *(HERE / "kernels").glob("*.ptx"), DLL]):
        h.update(f.name.encode() + b"\0" + sha256(f.read_bytes()).digest())
    return h.hexdigest()


def device(d, monitor):
    from driver import Int, P, call

    name = C.create_string_buffer(128)
    uuid = C.create_string_buffer(16)
    version = Int()
    call("cuDeviceGetName", [P, Int, Int], name, 128, d.device)
    call("cuDeviceGetUuid", [P, Int], uuid, d.device)
    call("cuDriverGetVersion", [C.POINTER(Int)], C.byref(version))
    key = "GPU-" + str(UUID(bytes=uuid.raw))
    nv = C.create_string_buffer(96)
    check(
        monitor.lib.nvmlDeviceGetUUID(monitor.gpu, nv, 96) == 0
        and nv.value.decode() == key,
        "NVML and CUDA devices differ",
    )
    return dict(
        name=name.value.decode(),
        uuid=key,
        driverApi=version.value,
        cudaFreeBytes=d.free_at_start,
        nvmlFreeBytes=monitor.rows[0][0],
    )


def plan(game, t, cap):
    return dict(
        publicNodes=t.nodes,
        handCounts=game.widths,
        fp32TableBytes=t.state,
        scratchBytes=t.workspace,
        staticBytes=t.static,
        mapBytes=t.map_bytes,
        descriptorBytes=t.descriptors,
        estimatedGpuBufferBytes=t.estimate,
        runtimeMarginBytes=RUNTIME,
        reserveBytes=RESERVE,
        limitBytes=cap,
    )


def checkpoint_schedule(args):
    check(not (args.dcfr and args.delay), "cannot delay DCFR")
    integer(args.rounds, round_limit(args.delay, args.dcfr))
    check(valid_delay(args.delay, args.rounds), "bad delay")
    schedule = [int(x) for x in args.checkpoints.split(",")] if args.checkpoints else []
    schedule.append(args.rounds)
    check(
        len(schedule) <= MAX_CHECKPOINTS and min(schedule) > args.delay
        and schedule == sorted(set(schedule)),
        "bad checkpoint schedule",
    )
    if args.target_half_pct is not None:
        check(0 < args.target_half_pct <= 100, "bad stopping target")
    return schedule


def run_checkpoints(solver, schedule, target):
    curve = []
    for until in schedule:
        record = solver.run(until)
        curve.append(record)
        if target is not None and 0 <= record["half_pct"] <= target:
            return curve, "gpu-checkpoint-target"
    return curve, "iteration-limit"


def stage_failure(exc, phase):
    if isinstance(exc, TimeoutError):
        code = "timeout" if phase in ("preflight", "training") else f"{phase}-timeout"
    elif isinstance(exc, OSError):
        code = f"{phase}-io" if phase in ("save", "recovery") else "rejected"
    else:
        code = f"{phase}-rejected" if phase in ("save", "recovery") else "rejected"
    return dict(ok=False, code=code, phase=phase, message=str(exc))


def promote_full(candidate, output):
    """One completed file, same volume, never overwrite a destination."""
    check(not os.path.lexists(output), "Full destination already exists")
    if os.name == "nt":
        candidate.rename(output)
    else:
        os.link(candidate, output)
        candidate.unlink()


def recover_full_candidate(args, state, failure):
    from study.physical import Physical

    candidate = state["candidate"]
    path, study = candidate["path"], candidate["study"]
    if not path.is_file():
        failure["recoveryError"] = dict(ok=False, code="recovery-rejected",
                                        phase="recovery", message="Full candidate missing")
        return failure
    receipt = dict(kind="quarantined-full", archivePath=str(path),
                   manifestSha256=study["manifestSha256"], archiveBytes=path.stat().st_size,
                   contextVerified=state.get("contextVerified", False),
                   archiveByteVerified=False, archiveSemanticVerified=False)
    failure["recovery"] = receipt
    # A failure of the device/context/residency contract cannot be repaired by
    # reading a file hash. Keep the bytes isolated and report that distinction.
    if not receipt["contextVerified"]:
        return failure

    deadline = now() + args.recovery_timeout

    def poll():
        if args.cancel and args.cancel.exists():
            raise Cancelled("cancel requested")
        if now() >= deadline:
            raise TimeoutError("recovery deadline exceeded")

    try:
        poll()
        check(receipt["archiveBytes"] == study["archiveBytes"], "candidate length mismatch")
        with Physical(path, study["manifestSha256"]) as db:
            db.verify(poll)
            provenance = db.meta["provenance"]
            check(provenance["quality"] == study["quality"] and
                  provenance["qualityTargetMet"] == study["qualityTargetMet"],
                  "candidate quality provenance mismatch")
        poll()
        receipt.update(kind="verified-full", archiveByteVerified=True,
                       quality=study["quality"], qualityTargetMet=study["qualityTargetMet"])
    except (Cancelled, KeyboardInterrupt):
        # The user stopped recovery. Do not label a partial verification valid.
        failure["recoveryError"] = dict(ok=False, phase="recovery", code="cancelled")
    except Exception as exc:
        failure["recoveryError"] = stage_failure(exc, "recovery")
    return failure


def promote_native(candidate, output):
    """Commit a fully verified native candidate only after device teardown."""
    check(not os.path.lexists(output), "native destination already exists")
    if os.name == "nt":
        candidate.rename(output)
    else:
        os.link(candidate, output)
        candidate.unlink()


def verify_native_candidate(path, receipt, poll):
    import packed_native
    check(path.is_file() and path.stat().st_size == receipt["archiveBytes"], "native candidate length mismatch")
    with packed_native.NativePolicy(path, receipt["manifestSha256"]) as db:
        check(db.meta["inputSha256"] == receipt["inputSha256"] and
              db.meta["buildSha256"] == receipt["buildSha256"] and db.meta["rounds"] == receipt["rounds"] and
              db.meta["sourceQuality"] == receipt["sourceQuality"] and
              db.meta["mappingSha256"] == receipt["mappingSha256"] and
              db.meta["publicNodes"] == receipt["publicNodes"], "native candidate identity mismatch")
        db.verify_all(poll)
        root = db.query([])
        check(root["kind"] == "decision" and root["path"] == [] and root["actions"],
              "native candidate root strategy unavailable")
        poll()


def recover_native_candidate(args, state, failure):
    candidate = state["nativeCandidate"]
    path, receipt = candidate["path"], candidate["receipt"]
    if not path.is_file():
        failure["nativePolicyRetained"]=False
        failure["recoveryError"] = dict(ok=False, code="recovery-rejected", phase="recovery",
                                       message="native candidate missing")
        return failure
    proof = dict(kind="quarantined-native-policy", archivePath=str(path),
                 manifestSha256=receipt["manifestSha256"], archiveBytes=path.stat().st_size,
                 inputSha256=receipt["inputSha256"], buildSha256=receipt["buildSha256"],
                 rounds=receipt["rounds"], contextVerified=state.get("contextVerified",False),
                 archiveByteVerified=False, archiveSemanticVerified=False, sourceQuality=receipt["sourceQuality"])
    failure["recovery"] = proof
    if not proof["contextVerified"]:
        return failure
    deadline = now()+args.recovery_timeout
    def poll():
        if args.cancel and args.cancel.exists():
            raise Cancelled("cancel requested")
        if now()>=deadline:
            raise TimeoutError("native recovery deadline exceeded")
    try:
        from monitor import memory
        native_budget(state["nativePlan"],memory(),reopen=True)
        verify_native_candidate(path,receipt,poll)
        proof.update(kind="verified-native-policy",archiveByteVerified=True,rootStrategyVerified=True)
    except (Cancelled,KeyboardInterrupt):
        failure["recoveryError"]=dict(ok=False,code="cancelled",phase="recovery")
    except Exception as exc:
        failure["recoveryError"]=stage_failure(exc,"recovery")
    return failure


def recover_study_source(args,state,failure,*,cancelled=False):
    candidate=state.get("candidate")
    output=candidate["path"] if candidate else state.get("studyPath")
    if output is not None:
        try:
            output.unlink(missing_ok=True)
        except OSError as exc:
            failure["quarantinedStudyPath"]=str(output)
            failure["studyCleanupError"]=stage_failure(exc,"recovery")
    frozen=state.get("nativeCandidate")
    failure.update(trainingCompleted=state.get("trainingCompleted",False),nativePolicyRetained=False)
    if not frozen:
        return failure
    path,receipt=frozen["path"],frozen["receipt"]
    if not path.is_file():
        return failure
    lease=state.get("nativeLease")
    if lease and state.get("contextVerified"):
        verified=state.get("nativeSourceVerified",False)
        failure.update(nativePolicyRetained=True,recovery=dict(
            kind="verified-native-frozen-policy" if verified else "native-frozen-writer-index",
            archivePath=str(path),archiveBytes=receipt["archiveBytes"],
            nativeReceipt=receipt,sourceCommit=args.source_commit,
            manifestSha256=receipt["manifestSha256"],contextVerified=True,
            writerIndexVerified=True,archiveByteVerified=verified,archiveSemanticVerified=False,
            requiresFullSourceAuthentication=True,sourceQuality=receipt["sourceQuality"],**lease))
        return failure
    # Incomplete/uncertain freeze must not be advertised as a usable recovery.
    failure.pop("recovery",None)
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        failure["quarantinePath"]=str(path)
        failure["recoveryError"]=stage_failure(exc,"recovery")
    return failure


def native_budget(need, info, *, reopen=False):
    # Native export needs a full representative pull, not a physical bank.
    # Current process geometry is already resident; reserve additional host
    # headroom and reject live pressure before training and before export.
    reserve=768<<20
    required=need["reopenEstimateBytes"] if reopen else need["incrementalHostBytes"]
    check(required<=min(info["commit"],info["available"])-reserve,
          "insufficient host RAM or commit for native policy")
    return reserve


def execute(args, cleanup):
    # The completed S3 candidate is committed while average policy is still
    # resident. Normal publication is a final same-directory atomic rename.
    # This preserves a single complete file if teardown or the rename fails.
    start = now()
    state = {"phase": "preflight"}
    study_mode = getattr(args,"direct_study",None)
    policy_study = bool(getattr(args,"direct_policy_study",False))
    study_target = study_mode or policy_study
    native = bool(getattr(args,"direct_native_policy",False) or study_target)
    try:
        result = _execute(args, cleanup, state)
        if result.get("study"):
            if study_target:
                if policy_study:
                    path=state["nativeCandidate"]["path"]
                    lease=state["nativeLease"]
                    result["study"].update(sourceRetained=True,retainedNativeSourcePath=str(path),
                        retainedLeasePath=lease["leasePath"],leaseSha256=lease["leaseSha256"])
                    result["nativeStagingRetired"]=False
                encode(result)
                if args.cancel and args.cancel.exists():raise Cancelled("cancel requested")
            promote_full(state["candidate"]["path"], args.out)
            if study_mode:
                # Promotion already committed a complete study. No fallible
                # cleanup may turn that success into a failed publication.
                path=state["nativeCandidate"]["path"]
                try:
                    path.unlink(missing_ok=True)
                    Path(state["nativeLease"]["leasePath"]).unlink(missing_ok=True)
                    result["nativeStagingRetired"]=True
                except OSError:
                    result.update(nativeStagingRetired=False,retainedNativeSourcePath=str(path),
                                  retainedLeasePath=state["nativeLease"]["leasePath"])
        if result.get("nativePolicy"):
            # No JSON serialization failure may occur after final publication.
            encode(result)
            if args.cancel and args.cancel.exists():raise Cancelled("cancel requested")
            promote_native(state["nativeCandidate"]["path"],args.out)
    except (Cancelled, KeyboardInterrupt):
        if study_target:
            return recover_study_source(args,state,dict(ok=False,code="cancelled",phase=state["phase"]),cancelled=True)
        candidate = state.get("candidate") or state.get("nativeCandidate")
        if candidate:
            try:
                candidate["path"].unlink(missing_ok=True)
            except OSError:
                # Cancellation does not authorize further verification.
                return dict(ok=False, code="cancelled", phase=state["phase"],
                            quarantinePath=str(candidate["path"]))
        result=dict(ok=False,code="cancelled",phase=state["phase"])
        if native:
            result.update(trainingCompleted=state.get("trainingCompleted",False),nativePolicyRetained=False)
        return result
    except Exception as exc:
        failure = stage_failure(exc, state["phase"])
        if study_target:
            return recover_study_source(args,state,failure)
        if not args.direct_full and not native and failure["phase"] == "save":
            failure["code"] = "timeout" if isinstance(exc, TimeoutError) else "rejected"
        if "saveFailure" in state:
            primary = state["saveFailure"]
            primary.setdefault("recoveryError", failure)
            return primary
        if "candidate" in state:
            return recover_full_candidate(args, state, failure)
        if native and state.get("trainingCompleted"):
            failure.update(trainingCompleted=True,nativePolicyRetained=False,inputSha256=state["inputSha256"],
                           stopReason=state["stopReason"])
            try:
                encode(state["record"])
                failure["gpu"]=state["record"]
            except (TypeError,ValueError):
                failure["gpuQualityUnavailable"]=True
        if "nativeCandidate" in state:
            # Recovery may rebuild geometry. Release dead execution frames before
            # sampling available RAM, rather than holding the old live layout.
            import traceback
            traceback.clear_frames(exc.__traceback__)
            failure["nativePolicyRetained"]=True
            return recover_native_candidate(args,state,failure)
        return failure
    if result.get("study") or result.get("nativePolicy"):
        cleanup.pop_all()
        result["totalSeconds"] = now()-start
    return result


def _execute(args, cleanup, state):
    start = now()
    integer(args.timeout, MAX_TIMEOUT_SECONDS)
    deadline = start + args.timeout
    if args.cmd == "solve":
        integer(args.save_timeout, MAX_TIMEOUT_SECONDS)
        integer(args.recovery_timeout, MAX_TIMEOUT_SECONDS)

    def poll():
        if args.cancel and args.cancel.exists():
            raise Cancelled("cancel requested")
        if deadline is not None and now() >= deadline:
            raise TimeoutError(f"{state['phase']} deadline exceeded")

    def enter(next_phase, seconds):
        nonlocal deadline
        state["phase"] = next_phase
        deadline = now() + seconds

    poll()
    check(args.input.stat().st_size <= MAX_INPUT_BYTES, "oversize request")
    raw = args.input.read_bytes()
    game = Game(loads(raw.decode("utf-8")))
    t = Tree(game)
    cap = integer(args.cap, LIMIT)
    if args.auto_layout_v2:
        check(not args.auto_layout, "choose one automatic layout version")
        args.auto_layout = True
    if args.auto_layout:
        check(args.dcfr and not any((args.g6, args.fused_reach, args.frontier_batches,
                                     args.river_iso, args.hand_iso, args.e6m9, args.fast_export, args.turn_iso)),
              "automatic layout requires DCFR without manual layout flags")
        args.turn_iso = args.e6m9 = args.fast_export = True
    optimized = args.turn_iso or args.e6m9
    check(not optimized or args.dcfr, "turn sharing and E6M9 require --dcfr")
    check(not args.frontier_batches or args.turn_iso, "frontier batches require --turn-iso")
    check(not args.fast_export or args.e6m9, "fast export requires --e6m9")
    check(not args.g6 or args.e6m9, "G6 requires --e6m9")
    check(not args.fused_reach or args.g6, "fused reach requires --g6")
    check(not args.hand_iso or args.river_iso, "hand sharing requires --river-iso")
    check(not args.river_iso or (args.fused_reach and args.turn_iso and args.fast_export),
          "river sharing requires --turn-iso --fused-reach --fast-export")
    train = resident_layout.prepare(game, t, args.turn_iso, args.e6m9, args.frontier_batches,
                                    args.g6, args.fused_reach, args.river_iso, args.hand_iso,
                                    auto_layout=args.auto_layout, auto_compact=args.auto_layout_v2) if optimized else t
    # A direct policy study archives only the native average map. When a
    # single frontier arena would exceed the user's cap, run disjoint flop
    # continuations sequentially in the same temporary storage. Keep the
    # original tree for all mapping, readback and recovery identities.
    execution = train
    if (args.auto_layout_v2 and getattr(args, "direct_policy_study", False)
            and train.estimate + RUNTIME > cap and len(train.frontier) > 1
            and not hasattr(train, "sharing")):
        execution = copy(train)
        resident_layout._batch(execution)
    summary = dict(inputSha256=sha256(raw).hexdigest(), **plan(game, execution, cap))
    if optimized:
        summary["fp32TableBytes"] = t.state
        if args.fast_export:
            summary["policyExport"] = "physical-pipeline/1"
        summary["trainingLayout"] = resident_layout.description(t, train, args.turn_iso, args.e6m9)
    if args.auto_layout_v2:
        summary["layoutSelection"] = train.selection
        if execution is not train:
            reuse = dict(batches=len(execution.batches), bytesSaved=train.workspace-execution.workspace)
            check(reuse["bytesSaved"] == train.estimate-execution.estimate > 0, "invalid frontier workspace")
            summary["layoutSelection"] = dict(train.selection, scratchReuse=reuse)
    direct = args.direct_full
    study_mode = getattr(args,"direct_study",None)
    policy_study = bool(getattr(args,"direct_policy_study",False))
    study_target = study_mode or policy_study
    native = bool(getattr(args,"direct_native_policy",False) or study_target)
    check(sum(bool(x) for x in (direct,getattr(args,"direct_native_policy",False),study_mode,policy_study))<=1,"choose one export target")
    if policy_study:
        import re
        check(isinstance(args.source_commit,str) and re.fullmatch(r"[0-9a-f]{40}",args.source_commit),
              "exact Core source commit required for direct policy study")
        check(not getattr(args,"study_verify_quality",False),"strategy-only save cannot perform a whole-tree value audit")
    if native:
        check(args.dcfr and args.e6m9,"native policy needs DCFR E6M9")
        import packed_native
        native_plan=packed_native.requirements(t,train)
        state["nativePlan"]=native_plan
        mapping_pin=packed_native.mapping_digest(game,t,train)
        summary.update(policyExport=packed_native.PRODUCER,nativePlan=native_plan,
                       mappingSha256=mapping_pin,nativeFormat=packed_native.FORMAT)
        if study_target:
            sys.path.insert(0,str(HERE.parents[1]))
            if policy_study:
                from study import gpu_policy_frozen as study_encoder
                study_plan=study_encoder.requirements(t,train,workers=2)
                summary.update(policyExport=study_encoder.PRODUCER,requestedProfile=study_encoder.POLICY,
                               requestedMode="compact",studyPlan=study_plan)
            else:
                from study import gpu_frozen as study_encoder
                study_plan=study_encoder.requirements(t,train,study_mode)
                summary.update(policyExport=study_encoder.PRODUCER,requestedMode=study_mode,studyPlan=study_plan)
            if args.cmd!="plan":
                from monitor import memory
                host_info=memory()
                study_encoder.check_host(study_plan,min(host_info["commit"],host_info["available"]))
                summary["encoderSha256"]=study_encoder.encoder_identity()
        else:
            summary["nativeCapabilities"]=dict(strategy=True,reach=True,ev=False,eq=False,nodeLock=False,rlp=False)
        if args.cmd!="plan":
            from monitor import memory
            mem=memory();summary["hostAvailable"]=dict(commit=mem["commit"],ram=mem["available"])
            summary["nativePlan"]["hostReserveBytes"]=native_budget(native_plan,mem)
    if direct:
        check(args.fast_export, "direct Full needs fast export")
        sys.path.insert(0, str(HERE.parents[1]))
        from study import direct_full
        summary["policyExport"] = "gpu-direct-full/1"
        summary["fullPlan"] = direct_full.requirements(t, train)
        if args.cmd != "plan":
            from monitor import memory
            info = memory()
            need = summary["fullPlan"]
            check(need["taskBytes"] <= min(5632 << 20, info["commit"] - need["reserveBytes"]),
                  "insufficient host commit for direct Full")
            summary["hostAvailable"] = dict(commit=info["commit"], ram=info["available"])
            if args.cmd == "preflight":
                summary["encoderSha256"] = direct_full.encoder_identity()
    if args.cmd == "plan":
        return dict(**summary, admission="not-evaluated")
    from driver import BudgetedDriver
    from monitor import Watch
    from training import Engine, Solver

    if args.cmd == "solve":
        native_limit=getattr(args,"native_limit_mib",None)
        if native:
            suffix=".rls" if study_target else ".native"
            check(args.out.suffix==suffix and not os.path.lexists(args.out),"new "+suffix+" destination required")
            if study_target:
                import re
                check(isinstance(args.source_commit,str) and re.fullmatch(r"[0-9a-f]{40}",args.source_commit)
                    is not None,"exact Core source commit required for direct study")
                study_budget=workspace_budget(args)
                plan_status=study_budget.plan(args.out,"compact" if policy_study else study_mode,study_plan["archiveEstimateBytes"])
                check(not plan_status["reasons"],", ".join(plan_status["reasons"]))
                check(study_plan["estimatedTemporaryPeakBytes"]<=plan_status["availableBytes"] and
                      study_plan["estimatedTemporaryPeakBytes"]+plan_status["libraryBytes"]<=study_budget.library_bytes,
                      "insufficient disk or library budget for native freeze plus study archive")
            if native_limit is not None:
                integer(native_limit,1_000_000)
                native_limit*=1<<20
                check(native_limit>=native_plan["diskUpperBytes"],"native policy capacity")
            from shutil import disk_usage
            check(disk_usage(args.out.parent).free>=native_plan["diskUpperBytes"],"insufficient disk for native policy")
        else:
            check(native_limit is None,"native limit requires native freeze")
        if not study_target and not direct:
            check(getattr(args,"library_bytes",None) is None, "library quota requires study output")
        if not study_target:
            check(getattr(args,"study_limit_mib",None) is None and not getattr(args,"study_verify_quality",False),
                  "study options require direct study")
        if direct:
            if args.full_workers is None:
                args.full_workers = 10
            check(args.fast_export and 1 <= args.full_workers <= 16, "direct Full needs fast export and 1..16 workers")
            check(args.out.suffix == ".rls" and not args.out.exists(), "new .rls destination required")
            direct_plan = direct_full.plan(args.out, t, args.full_limit_mib, budget=workspace_budget(args,full=True))
            summary["encoderSha256"] = direct_plan[2]
        else:
            check(args.full_limit_mib is None and args.full_workers is None, "Full options require --direct-full")
        schedule = checkpoint_schedule(args)
        check(sys.platform == "win32", "Windows x64 required")
        check(
            direct or native or (args.out.suffix == ARCHIVE_SUFFIX and not args.out.exists()),
            "new .rlp destination required",
        )
        if optimized and not direct and not native:
            from shutil import disk_usage
            check(disk_usage(args.out.parent).free >= t.state // 2 + (4 << 20),
                  "insufficient disk for physical policy")
        stage = args.out.with_name(uuid4().hex + ".partial")
        if args.trace:
            check(args.trace.suffix == ".gz" and not args.trace.exists(), "new trace.gz required")
    poll()
    with closing(Watch(poll)) as m, closing(BudgetedDriver()) as d:
        summary["device"] = device(d, m)
        available = min(cap, m.rows[0][0] - RESERVE, d.free_at_start - RESERVE)
        if execution.estimate + RUNTIME > available:
            return dict(
                **summary, ok=False, code="gpu-out-of-memory", availableBytes=available
            )
        if args.cmd == "preflight":
            return dict(**summary, admission="estimated", availableBytes=available)
        m.cap = cap
        m.limit = available - RUNTIME
        if not optimized:
            t.layouts(game.masks, game.cards)
        ranks = audit.Ranks(game)
        summary.update(
            buildSha256=build_hash(native=True) if native else build_hash(),
            algorithm=e6m9.ALGORITHM if args.e6m9 else policy_algorithm(args.delay, DCFR if args.dcfr else None),
            workerPid=os.getpid()
        )
        if getattr(train, "g6", False):
            from river_fast import RiverEngine
            e = RiverEngine(game, ranks, m, d, fused=train.fused)
        else:
            e = Engine(game, ranks, m, d, dcfr=args.dcfr, compact=args.e6m9)
        sleep(0.25)
        m.check()
        m.baseline = m.stats[-1][1]
        d.check_context()
        state["phase"] = "training"
        with closing(Solver(e, execution, game.weights)) as solver:
            m.arm(d.bytes["owned"])
            try:
                sleep(0.16)
                m.check()
                check(m.stats[-1][2] > 0, "no WDDM samples")
                d.check_context()
                if args.delay:
                    solver.delay_average(args.delay)
                curve, reason = run_checkpoints(solver, schedule, args.target_half_pct)
                record = curve[-1]
                if args.dcfr or args.delay or args.checkpoints or args.target_half_pct is not None:
                    summary["schedule"] = dict(delay=args.delay, limit=args.rounds,
                                               targetHalfPct=args.target_half_pct,
                                               checkpoints=schedule, curve=curve)
                d.check_context()
                poll()
                hashes = []
                failed_save = None
                recovery_path = None
                export_start = now()
                export_sample = len(m.stats)
                if native:
                    state.update(trainingCompleted=True,inputSha256=summary["inputSha256"],record=record,stopReason=reason)
                    enter("save",args.save_timeout)
                    if args.phase_progress:print("rl-progress save",record["rounds"],file=sys.stderr,flush=True)
                    m.await_sample()
                    solver.retain_averages()
                    m.await_sample()
                    export_owned=m.owned
                    native_budget(native_plan,memory())
                    d.check_context()
                    half=record["half_pct"]
                    score=half if isfinite(half) and half>=0 else None
                    checkpoint=dict(basis="gpu-checkpoint",halfPct=score,targetHalfPct=args.target_half_pct,
                        targetMet=None if args.target_half_pct is None else reason=="gpu-checkpoint-target",stopReason=reason)
                    candidate_path=args.out.parent.resolve()/f".{args.out.stem}.{uuid4().hex}.candidate.native"
                    def pull(k,words):
                        m.check();return solver.e.pull(solver.avg[k],words)
                    def export_poll():
                        poll();m.check()
                    def native_progress(done,total):
                        if args.phase_progress:print("rl-native-progress",done,total,file=sys.stderr,flush=True)
                    receipt=packed_native.write(candidate_path,raw,game,t,train,pull,rounds=record["rounds"],
                        build_sha256=summary["buildSha256"],poll=export_poll,max_bytes=native_limit,
                        expected_mapping_sha256=mapping_pin,checkpoint=checkpoint,progress=native_progress)
                    receipt.update(inputSha256=summary["inputSha256"],buildSha256=summary["buildSha256"],
                        rounds=record["rounds"],sourceQuality=checkpoint,publicNodes=t.nodes)
                    if policy_study:
                        receipt["physicalAverageBytes"]=native_plan["physicalAverageBytes"]
                    state["nativeCandidate"]=dict(path=candidate_path,receipt=receipt)
                elif direct:
                    if args.target_half_pct is not None:
                        check(reason == "gpu-checkpoint-target", "GPU quality target missed")
                    enter("save", args.save_timeout)
                    def export_progress(stage):
                        if getattr(args, "phase_progress", False):
                            print("rl-progress", stage, record["rounds"], file=sys.stderr, flush=True)
                    export_owned = m.owned
                    try:
                        m.await_sample()
                        solver.retain_averages()
                        m.await_sample()
                        export_owned = m.owned
                        candidate_args = copy(args)
                        candidate_args.export_progress = export_progress
                        candidate_args.out = args.out.parent.resolve()/(
                            f".{args.out.stem}.{uuid4().hex}.candidate.rls")
                        with ExitStack() as candidate_publication:
                            study = direct_full.write(candidate_publication, candidate_args,
                                direct_plan, game, t, train, ranks, solver, summary, record, poll)
                        state["candidate"] = dict(path=candidate_args.out, study=study)
                    except (Cancelled, KeyboardInterrupt):
                        raise
                    except Exception as exc:
                        # The candidate context has discarded its partial file.
                        # Only then try a
                        # lossless frozen policy; it is NOT a training checkpoint.
                        export_owned = m.owned
                        failed_save = state["saveFailure"] = dict(
                            **stage_failure(exc, "save"), trainingCompleted=True,
                            inputSha256=summary["inputSha256"], gpu=record, stopReason=reason)
                        enter("recovery", args.recovery_timeout)
                        export_progress("recover")
                        try:
                            import export_fast
                            recovery_path = args.out.parent.resolve()/args.out.with_suffix(".recovery.rlp").name
                            check(not os.path.lexists(recovery_path), "recovery destination already exists")
                            size = t.state//2 + (4 << 20)
                            recovery_budget = direct_plan[0]
                            status = recovery_budget.plan(recovery_path, "full", size)
                            check(not status["reasons"], ", ".join(status["reasons"]))
                            d.check_context()
                            with stage.open("xb") as fp:
                                cleanup.callback(stage.unlink, missing_ok=True)
                                hashes = export_fast.write(fp, game, t, train, ranks, solver, m.check,
                                                           record["rounds"])
                                check(fp.tell() == t.state//2, "incomplete recovery policy")
                                fp.flush()
                        except (Cancelled, KeyboardInterrupt):
                            raise
                        except Exception as recovery_exc:
                            failed_save["recoveryError"] = stage_failure(recovery_exc, "recovery")
                            recovery_path = None
                            # Report the original error even if the recovery
                            # budget expired. The external process deadline
                            # still bounds cleanup.
                            deadline = None
                else:
                    state["phase"] = "save"
                    with stage.open("xb") as fp:
                        cleanup.callback(stage.unlink, missing_ok=True)
                        rounds = record["rounds"] - args.delay
                        if args.fast_export:
                            import export_fast
                            hashes = export_fast.write(fp, game, t, train, ranks, solver, m.check, rounds)
                        else:
                            for group, n in enumerate(audit.bank_sizes(t)):
                                m.check()
                                data = resident_layout.bank(game, train, solver, group, n)
                                audit.validate_bank(ranks, data, n, rounds)
                                hashes.append(sha256(data).hexdigest())
                                check(fp.write(data) == 4 * n, "short policy write")
                                del data
                        fp.flush()
                        os.fsync(fp.fileno())
                e.sample()
                d.check_context()
                summary.update(gpu=record, readbackBytes=d.bytes["diagnostic_readback"],
                               exportSeconds=now() - export_start,
                               exportLocalPeak=max((r[0] for r in m.stats[export_sample:]), default=None))
            finally:
                m.owned = 0
    if not native:
        state["contextVerified"] = True
    summary["memory"] = m.result()
    if direct or native:
        summary["residency"] = dict(training=m.phase(record["owned"]), export=m.phase(export_owned))
    summary["contextVerified"] = True
    if native:
        # A candidate written while CUDA was alive is not a published result.
        # Device teardown, phase residency and independent native readback must all pass.
        state["contextVerified"]=True
        candidate=state["nativeCandidate"]
        # Neither the device nor original Python geometry is needed for the
        # independent reader. Release before reconstructing the mapping.
        del solver,e,ranks,train,t,game
        if study_target:
            # Final freeze already has a trusted writer-index manifest. Bind
            # context teardown in a durable lease before possible CPU pressure
            # or cancel; a later resume independently authenticates the source.
            if policy_study:
                state["nativeLease"]=study_encoder.seal_policy_lease(candidate["path"],candidate["receipt"],
                    source_commit=args.source_commit,plan=study_plan,audit=args.audit)
            else:
                state["nativeLease"]=study_encoder.seal_native_lease(candidate["path"],candidate["receipt"],
                    source_commit=args.source_commit,mode=study_mode,plan=study_plan,
                    audit=args.audit,verify_quality=getattr(args,"study_verify_quality",False))
        native_budget(native_plan,memory(),reopen=True)
        if args.trace:
            with args.trace.open("xb") as log:
                cleanup.callback(args.trace.unlink,missing_ok=True)
                m.trace(log)
            summary["traceSha256"]=sha256(args.trace.read_bytes()).hexdigest()
        if study_target:
            host_info=memory()
            host_room=min(host_info["commit"],host_info["available"])
            study_encoder.check_host(study_plan,host_room)
            def cancelled():
                return bool((args.cancel and args.cancel.exists()) or (deadline is not None and now()>=deadline))
            def progress(*_):
                poll()
            def verified_source():
                state["nativeSourceVerified"]=True
            study_path=args.out.parent.resolve()/f".{args.out.stem}.{uuid4().hex}.candidate.rls"
            state["studyPath"]=study_path
            try:
                if args.phase_progress:print("rl-progress encode",record["rounds"],file=sys.stderr,flush=True)
                common=dict(source_commit=args.source_commit,expected=candidate["receipt"],budget=study_budget,
                    cancel=cancelled,poll=poll,progress=progress,audit=args.audit,host_room=host_room,
                    source_verified=verified_source)
                if policy_study:
                    study=study_encoder.save_native_policy(candidate["path"],candidate["receipt"]["manifestSha256"],
                        study_path,workers=study_plan["encoderWorkers"],**common)
                else:
                    study=study_encoder.save_native_s3(candidate["path"],candidate["receipt"]["manifestSha256"],
                        study_path,mode=study_mode,verify_quality=getattr(args,"study_verify_quality",False),**common)
            except InterruptedError:
                poll()
                raise
            state["candidate"]=dict(path=study_path,study=study)
            study.update(policyReadbackBytes=candidate["receipt"]["policyReadbackBytes"],
                         representativePulls=candidate["receipt"]["representativePulls"])
            return dict(**summary,manifestSha256=study["manifestSha256"],study=study,
                        policyValidated=True,archiveVerified=study["archiveByteVerified"],
                        archiveByteVerified=study["archiveByteVerified"],archiveSemanticVerified=False,
                        quality=study["quality"],sourceQuality=study["sourceQuality"],
                        qualityTargetMet=None,stopReason=reason,phase="save")
        if args.phase_progress:print("rl-progress audit",record["rounds"],file=sys.stderr,flush=True)
        verify_native_candidate(candidate["path"],candidate["receipt"],poll)
        poll()
        native_receipt=dict(candidate["receipt"],format=packed_native.FORMAT,policyValidated=True,
            archiveByteVerified=True,archiveSemanticVerified=False,rootStrategyVerified=True,
            quality="not-evaluated",contextVerified=True)
        return dict(**summary,manifestSha256=native_receipt["manifestSha256"],nativePolicy=native_receipt,
                    policyValidated=True,archiveVerified=True,archiveByteVerified=True,
                    archiveSemanticVerified=False,quality="not-evaluated",stopReason=reason,phase="save")
    if failed_save is not None:
        if recovery_path is None:
            return failed_save
        # Write the standard RLP trailer after successful device teardown.
        # The source is validated again from disk before atomic publication.
        try:
            import export_fast
            with stage.open("r+b") as fp:
                export_fast.verify(fp, t, ranks, hashes, record["rounds"], poll)
                check(fp.tell() == t.state//2, "incomplete recovery policy scan")
                summary.update(archiveVerified=True, quality="not-evaluated",
                               policyValidated=True, stopReason=reason,
                               recoveryKind="frozen-policy")
                # RLP readers must not recognize the failed Full as its producer.
                summary["policyExport"] = "physical-pipeline/1"
                manifest_sha = write_manifest(fp, encode(dict(format=FORMAT, outcome="complete",
                    input=raw.decode(), banks=hashes, summary=summary)))
                fp.flush()
                os.fsync(fp.fileno())
            poll()
            size = stage.stat().st_size
            final_capacity = recovery_budget.plan(recovery_path, "full", 0)
            check(not final_capacity["reasons"] and size <= final_capacity["limitBytes"],
                  "recovery capacity changed during save")
            check(not os.path.lexists(recovery_path), "recovery destination already exists")
            stage.rename(recovery_path)
            cleanup.pop_all()
            failed_save["recovery"] = dict(kind="frozen-policy", archivePath=str(recovery_path),
                                           manifestSha256=manifest_sha, archiveBytes=size,
                                           archiveByteVerified=True, archiveSemanticVerified=False, contextVerified=True)
        except (Cancelled, KeyboardInterrupt):
            raise
        except Exception as recovery_exc:
            failed_save["recoveryError"] = stage_failure(recovery_exc, "recovery")
        return failed_save
    if args.trace:
        with args.trace.open("xb") as log:
            cleanup.callback(args.trace.unlink, missing_ok=True)
            m.trace(log)
        summary["traceSha256"] = sha256(args.trace.read_bytes()).hexdigest()
    poll()
    if direct:
        return dict(**summary, manifestSha256=study["manifestSha256"], study=study,
                    policyValidated=True, archiveVerified=study["archiveVerified"],
                    quality=study["quality"], qualityTargetMet=study["qualityTargetMet"],
                    archiveByteVerified=study["archiveVerified"], archiveSemanticVerified=False,
                    stopReason=reason, phase="save")
    audit_start = now()
    with stage.open("r+b") as fp:
        if args.audit:
            if args.fast_export:
                export_fast.verify(fp, t, ranks, hashes, rounds, poll)
            else:
                audit.verify(t, ranks, fp, hashes, rounds, poll)
            check(fp.tell() == t.state // 2, "incomplete policy scan")
        check(fp.seek(0, 2) == t.state // 2, "incomplete policy")
        summary.update(
            archiveVerified=args.audit, validationSeconds=now() - audit_start,
            quality="not-evaluated",
            policyValidated=True,
            stopReason=reason,
            secondsThroughValidation=now() - start,
        )
        manifest = encode(
            dict(
                format=FORMAT,
                outcome="complete",
                input=raw.decode(),
                banks=hashes,
                summary=summary,
            )
        )
        manifest_sha = write_manifest(fp, manifest)
        fp.flush()
        os.fsync(fp.fileno())
    # Windows rename is atomic within the directory and refuses existing files.
    # No fallible validation, device shutdown or archive writes after publication.
    poll()
    stage.rename(args.out)
    cleanup.pop_all()
    return dict(
        **summary,
        manifestSha256=manifest_sha,
        totalSeconds=now() - start,
    )


def workspace_budget(args, *, full=False):
    """One byte-denominated library quota, including files already on disk."""
    from study.capacity import Budget, MIB
    library = getattr(args, "library_bytes", None)
    mib = getattr(args, "full_limit_mib" if full else "study_limit_mib", None)
    if mib is not None:
        integer(mib, 1_000_000)
    return Budget(study_bytes=None if mib is None else mib*MIB,
                  **({} if library is None else {"library_bytes": integer(library, (1 << 53)-1)}))


def storage_capabilities(source_commit):
    """Cold host-only compatibility probe. No device or CUDA context opened."""
    import re
    check(isinstance(source_commit,str) and re.fullmatch(r"[0-9a-f]{40}",source_commit) is not None,
          "exact source commit required")
    sys.path.insert(0,str(HERE.parents[1]))
    from study import gpu_frozen, gpu_policy_frozen, frozen_source, storage_target
    import packed_native
    root=Path(gpu_frozen.__file__).parent
    study_names=("gpu_frozen.py","gpu_policy_frozen.py","frozen_source.py","storage_target.py","archive.py","capacity.py",
                 "parallel_full.py","stream_eval.py","replay.py","codec.py","physical.py",
                 "policy_archive.py","policy_view.py","policy_views.py","policy_equity.py","policy_hybrid.py","stream_reader.py","reports.py","public_tree.py",
                 "stream.py","store.py")
    worker_names=("worker.py","packed_native.py","export_fast.py","game.py","resident_layout.py","e6m9.py","reader.py")
    def pins(base,names):
        return {name:sha256((base/name).read_bytes()).hexdigest() for name in names}
    return dict(storageCapability=gpu_frozen.PRODUCER,sourceCommit=source_commit,libraryBudget="workspace-bytes/1",
                sourceCommitBasis="host-pinned",nativeBuildSha256=build_hash(native=True),
                encoderSha256=gpu_frozen.encoder_identity(),policyProducer=gpu_policy_frozen.PRODUCER,
                policyEncoderSha256=gpu_policy_frozen.encoder_identity(),policyRecovery=gpu_policy_frozen.LEASE_FORMAT,
                nativeFormat=packed_native.FORMAT,
                frozenSourceFormat=frozen_source.FORMAT,mappingImplementationSha256=packed_native.mapping_implementation(),
                workerPins=pins(HERE,worker_names),studyPins=pins(root,study_names),
                profiles={mode:dict(profile=profile,**storage_target.target_expectation(profile,"gpu","flop"))
                          for mode,profile in (("full",storage_target.FULL),("standard",storage_target.STANDARD),("compact",storage_target.COMPACT),("policy",storage_target.POLICY))},
                recovery="native-frozen-writer-index/lease",cudaInitialized=False)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("plan", "preflight", "solve"):
        p = commands.add_parser(cmd)
        p.add_argument("input", type=Path)
        p.add_argument("--cap", type=int, default=LIMIT)
        p.add_argument("--cancel", type=Path)
        p.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
        p.add_argument("--dcfr", action="store_true", help="alternating DCFR(1.5, 0, 2)")
        p.add_argument("--auto-layout", action="store_true",
                       help="DCFR E6M9 and physical export with compatible G6 and suit sharing")
        p.add_argument("--turn-iso", action="store_true", help="exact suit sharing for DCFR")
        p.add_argument("--frontier-batches", action="store_true", help="reuse workspace across independent flop lines")
        p.add_argument("--fast-export", action="store_true", help="bounded native physical export")
        p.add_argument("--hand-iso", action="store_true", help="share suit-equivalent private river hands")
        p.add_argument("--river-iso", action="store_true", help="share symmetric rivers within turns")
        p.add_argument("--g6", action="store_true", help="mixed training scan with FP64 retry")
        p.add_argument("--fused-reach", action="store_true", help="parent reach and fused DCFR update")
        p.add_argument("--e6m9", action="store_true", help="pack DCFR turn and river banks")
        p.add_argument("--auto-layout-v2", action="store_true", help="select packed private hands and compact reach when smaller")
        p.add_argument("--direct-full", action="store_true", help="plan or publish S3 Full without an RLP")
        p.add_argument("--direct-native-policy",action="store_true",help="research only: freeze native E6M9 representative average; no RLP/EV/NodeLock")
        p.add_argument("--direct-policy-study",action="store_true",help="complete lossless GPU policy archive; no RLP or value materialization")
        p.add_argument("--direct-study",choices=("full","standard","compact"),help="valued S3 from exact native frozen source; no physical RLP")
        p.add_argument("--source-commit",help="trusted exact Core source pin for direct Study receipt")
        if cmd == "solve":
            p.add_argument("out", type=Path)
            p.add_argument("--save-timeout", type=int, default=DEFAULT_SAVE_TIMEOUT_SECONDS,
                           help="independent direct export and publication deadline, seconds")
            p.add_argument("--recovery-timeout", type=int, default=DEFAULT_RECOVERY_TIMEOUT_SECONDS,
                           help="independent bounded direct Full failure recovery deadline, seconds")
            p.add_argument("--phase-progress", action="store_true", help="stream optional Full export stages on stderr")
            p.add_argument("--audit", action="store_true", help="reread all policy blocks before publication")
            p.add_argument("--full-workers", type=int)
            p.add_argument("--full-limit-mib", type=int)
            p.add_argument("--native-limit-mib",type=int)
            p.add_argument("--study-limit-mib",type=int)
            p.add_argument("--library-bytes",type=int)
            p.add_argument("--study-verify-quality",action="store_true",help="explicit decoded-policy EV/BR audit")
            p.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
            p.add_argument("--trace", type=Path, help="optional new NVML/PDH CSV gzip file")
            p.add_argument("--delay", type=int, default=0)
            p.add_argument("--checkpoints", default="", help="additional rounds, before --rounds")
            p.add_argument("--target-half-pct", type=float, help="GPU half NashConv target in percent of pot")
    for cmd in ("open", "query", "serve"):
        p = commands.add_parser(cmd)
        p.add_argument("archive", type=Path)
        p.add_argument("--manifest", required=(cmd == "serve"))
        if cmd == "query":
            p.add_argument("path")
            p.add_argument("--start", type=int, default=0)
    for cmd in ("native-open","native-query"):
        p=commands.add_parser(cmd,help="explicit research packed-native reader")
        p.add_argument("archive",type=Path)
        p.add_argument("--manifest",required=True)
        if cmd=="native-query":
            p.add_argument("path")
            p.add_argument("--start",type=int,default=0)
    p=commands.add_parser("storage-capabilities",help="cold host-only valued storage compatibility probe")
    p.add_argument("--source-commit",required=True)
    p=commands.add_parser("resume-study",help="encode an explicit native recovery lease without CUDA training")
    p.add_argument("lease",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--lease-sha256",required=True)
    p.add_argument("--storage",choices=("full","standard","compact"),required=True)
    p.add_argument("--study-limit-mib",type=int)
    p.add_argument("--library-bytes",type=int)
    p.add_argument("--cancel",type=Path)
    p.add_argument("--timeout",type=int,default=DEFAULT_SAVE_TIMEOUT_SECONDS)
    p=commands.add_parser("resume-policy-study",help="encode an explicit native policy lease; never train")
    p.add_argument("lease",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--lease-sha256",required=True)
    p.add_argument("--study-limit-mib",type=int)
    p.add_argument("--library-bytes",type=int)
    p.add_argument("--cancel",type=Path)
    p.add_argument("--timeout",type=int,default=DEFAULT_SAVE_TIMEOUT_SECONDS)
    args = parser.parse_args()
    def emit(result):
        print(encode(dict(protocol=PROTOCOL, **result)).decode(), flush=True)

    try:
        if args.cmd == "serve":
            from reader import serve

            serve(args, sys.stdin.buffer, emit)
            return 0
        if args.cmd=="storage-capabilities":
            result=storage_capabilities(args.source_commit)
        elif args.cmd in ("resume-study","resume-policy-study"):
            sys.path.insert(0,str(HERE.parents[1]))
            from study import gpu_frozen,gpu_policy_frozen
            from monitor import memory
            integer(args.timeout,MAX_TIMEOUT_SECONDS)
            budget=workspace_budget(args)
            deadline=now()+args.timeout
            def poll():
                if args.cancel and args.cancel.exists():raise Cancelled("cancel requested")
                if now()>=deadline:raise TimeoutError("native recovery deadline exceeded")
            def cancelled():
                return bool((args.cancel and args.cancel.exists()) or now()>=deadline)
            room=memory()
            try:
                options=dict(budget=budget,
                    cancel=cancelled,poll=poll,host_room=min(room["commit"],room["available"]))
                if args.cmd=="resume-policy-study":
                    study=gpu_policy_frozen.resume_native_policy(args.lease,args.lease_sha256,args.out,**options)
                else:
                    study=gpu_frozen.resume_native_s3(args.lease,args.lease_sha256,args.out,mode=args.storage,**options)
            except InterruptedError:
                poll()
                raise
            result=dict(study=study,manifestSha256=study["manifestSha256"],contextVerified=True,
                        policyValidated=True,archiveByteVerified=study["archiveByteVerified"],
                        archiveSemanticVerified=False,sourceRetained=True,phase="recovery")
        elif args.cmd in ("native-open","native-query"):
            from packed_native import NativePolicy
            check(args.archive.suffix==".native","expected research .native file")
            with NativePolicy(args.archive,args.manifest) as db:
                if args.cmd=="native-open":
                    db.verify_all()
                    result=dict(manifestSha256=args.manifest,nativeFormat=db.meta["format"],archiveByteVerified=True,
                                archiveSemanticVerified=False,quality="not-evaluated",sourceQuality=db.meta["sourceQuality"],
                                contextVerified=None,contextProof="requires-worker-receipt",
                                inputSha256=db.meta["inputSha256"],buildSha256=db.meta["buildSha256"],rounds=db.meta["rounds"],
                                publicNodes=db.meta["publicNodes"])
                else:
                    result=dict(manifestSha256=args.manifest,page=db.query(loads(args.path),args.start),
                                archiveByteVerified=False,queriedChunksVerified=True,quality="not-evaluated",
                                contextVerified=None,contextProof="requires-worker-receipt")
        elif args.cmd in ("open", "query"):
            from reader import reopen

            result = reopen(args)
        else:
            with ExitStack() as cleanup:
                result = execute(args, cleanup)
        result.setdefault("ok", True)
    except (KeyboardInterrupt, Cancelled):
        result = dict(ok=False, code="cancelled")
    except Exception as exc:
        code = "timeout" if isinstance(exc, TimeoutError) else "rejected"
        result = dict(ok=False, code=code, message=str(exc))
    emit(result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
