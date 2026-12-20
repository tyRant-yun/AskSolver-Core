"""Exclusive wall-clock ledger plus overlapping device and host diagnostics."""

from statistics import median
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sizing"))
from menus import check  # noqa: E402
from verify import close  # noqa: E402

PATHS = {
    "B": "B/solution",
    "G": "G/solution",
    "W": "adaptive/scout",
    "M": "adaptive/solution",
    "L": "strict/oop",
    "R": "strict/ip",
}
OLD_KEYS = dict(
    B="B", G="online/solution", W="online/scout", M="online/solution", L="G0", R="G1"
)
GIB = 1 << 30


def timings(job, timeline):
    status, g, a = job["status"], job["receipt"]["gpu"], job["audit"]
    wall = timeline["seconds"]
    # engine and solver include all HtoD API calls, including argument packing
    # around them. Only the measured calls belong to upload.
    items = dict(
        preflight_s=status["preflight_s"],
        tree_s=wall["input"] + wall["tree"] + wall["layouts"],
        rank_s=wall["ranks"],
        setup_s=wall["engine"] + wall["solver"] - wall["upload"],
        h2d_s=wall["upload"],
        training_s=wall["training"],
        checkpoint_s=wall["evaluation"],
        export_s=wall["export"],
        validate_s=wall["validation"],
        audit_s=a["audit_s"],
    )
    items["other_s"] = status["end_to_end_s"] - sum(items.values())
    check(min(items.values()) >= 0, "negative exclusive phase")
    close(sum(items.values()), status["end_to_end_s"])
    check(
        g["train_s"] <= items["training_s"] and wall["read"] <= items["export_s"],
        "non-nested timing",
    )
    return items


def totals(job, timeline):
    r = job["receipt"]
    g = r["gpu"]
    s = job["status"]
    clocks = timeline["nvml"]
    graph = timeline["graph"]
    wall, calls = timeline["seconds"], timeline["calls"]
    frames = timeline["frames"]
    checks = timeline["evaluation"]
    step = r["schedule"]["curve"]
    check(
        sum(f[1] for f in frames)
        == g["rounds"]
        == calls["submit"]
        == graph["graph_launches"]
        and [f[1] for f in checks] == [k["rounds"] for k in step]
        and calls["wait"] == len(frames)
        and sum(item[4] for item in checks) == calls["eval_launch"]
        and all(f[1] in (1, 2) and min(f[2:]) >= 0 for f in frames),
        "inconsistent event counts",
    )
    close(sum(f[4] for f in frames), wall["submit"], 1e-6)
    close(sum(f[5] for f in frames), wall["wait"], 1e-6)
    check(
        sum(f[2] for f in frames) <= g["train_s"]
        and sum(t["eval_s"] for t in step) <= wall["evaluation"],
        "overlap leakage",
    )
    # Limit sampled clocks to training frames. Do not treat NVML's utilization
    # fields as a rate in bytes per second or add them to the event ledger.
    active = []
    i = 0
    for row in clocks:
        t = row[0]
        while i < len(frames) and t > frames[i][0] + frames[i][2]:
            i += 1
        if i < len(frames) and frames[i][0] <= t:
            active.append(row)

    def sample(k):
        vals = [c[k] for c in active if c[k] is not None]
        return median(vals) if vals else None

    m = r["memory"]
    return dict(
        **timings(job, timeline),
        total_s=s["end_to_end_s"],
        train_event_s=sum(f[3] for f in frames),
        train_api_s=wall["submit"],
        train_sync_s=wall["wait"],
        p50_ms_per_round=median(f[2] * 1000 / f[1] for f in frames),
        eval_event_s=sum(f[3] for f in checks),
        eval_launch_s=wall["eval_launch"],
        eval_read_s=wall["eval_read"],
        export_read_s=wall["read"],
        host_audit_prepare_s=job["audit"]["prepare_s"],
        graph_capture_ms=graph["capture_ms"],
        graph_instantiate_ms=graph["instantiate_ms"],
        train_submits=calls["submit"],
        train_syncs=calls["wait"],
        per_round_kernels=graph["nodes_per_round"],
        train_kernels=graph["nodes_per_round"] * g["rounds"],
        eval_kernels=calls["eval_launch"],
        checkpoints=len(step),
        uploads=calls["upload"],
        uploaded_bytes=g["h2d"],
        archived_table_bytes=g["state_bytes"] // 2,
        active_clock_samples=len(active),
        gpu_busy_pct=sample(1),
        mem_busy_pct=sample(2),
        sm_mhz=sample(3),
        mem_mhz=sample(4),
        power_w=sample(5),
        rounds=g["rounds"],
        nodes=g["nodes"],
        table_bytes=g["state_bytes"],
        owned_bytes=g["owned"],
        local_peak_gib=m["local_peak"] / GIB,
        device_peak_gib=m["peak_used"] / GIB,
        local_floor_bytes=m["local_floor"],
        nonlocal_peak_bytes=m["nonlocal_peak"],
        nonlocal_base_bytes=m["nonlocal_base"],
        free_min_bytes=m["open_free"] - m["peak_increase"],
        temp_c=m["peak_temp"],
        resident_samples=m["resident_samples"],
        max_gap_ms=job["coverage"]["maxIntervalUS"] / 1000,
        target_pct=r["schedule"]["targetHalfPct"],
        limit=r["schedule"]["limit"],
        stop=r["stopReason"],
        half_pct=s["sameTreeHalfPct"],
        oop_ev_bb=job["audit"]["bb_ev"],
        ip_ev_bb=job["audit"]["sb_ev"],
        gpu_fp64_max_bb=job["audit"]["gpu_max_delta"],
        zero_sum=job["audit"]["zero_sum"],
        input_sha256=r["inputSha256"],
        policy_sha256=job["policyDigests"]["strategySha256"],
        manifest_sha256=r["manifestSha256"],
    )


def routes(run, jobs):
    cert, full = run["certificate"], run["full"]
    online = run["adaptive"]
    times = {k: j["total_s"] for k, j in jobs.items()}
    check(cert["ok"] and not cert["reused"] and online["ok"], "missing cold phase")
    close(online["solveSeconds"], times["M"])
    close(full["online_s"], online["endToEndSeconds"])
    close(full["strict_s"], cert["elapsedSeconds"])
    for s, v in zip(("L", "R"), cert["solveSeconds"], strict=True):
        close(times[s], v)
    for k, labels, seconds, overlays in (
        ("fixed_B", "B", run["B"]["endToEndSeconds"], 0),
        ("fixed_G", "G", run["G"]["endToEndSeconds"], 0),
        ("screen", "W", online["recommendSeconds"], 0),
        ("retrain", "M", times["M"], 0),
        ("adaptive", "WM", full["online_s"], 0),
        ("strict_OOP", "L", times["L"], 0),
        ("strict_IP", "R", times["R"], 0),
        ("strict_increment", "LR", full["strict_s"], 3),
        ("checked_adaptive", "WMLR", full["total_s"], 3),
    ):
        residual = seconds - sum(times[key] for key in labels)
        overlay = cert["overlaySeconds"] if overlays else 0
        check(residual >= overlay - 1e-6, "wall attribution")

        def add(field):
            return sum(jobs[j][field] for j in labels)

        yield dict(
            route=k,
            jobs=labels,
            n_solves=len(labels),
            screen_calls=int("W" in labels),
            overlays=overlays,
            rounds=add("rounds"),
            checkpoints=add("checkpoints"),
            train_s=add("training_s"),
            solve_s=add("total_s"),
            overlay_s=overlay,
            control_s=residual - overlay,
            wall_s=seconds,
            process_peak_gib=max(jobs[j]["local_peak_gib"] for j in labels),
            device_peak_gib=max(jobs[j]["device_peak_gib"] for j in labels),
            own_half_pct=jobs[labels[-1]]["half_pct"] if not overlays else None,
            paired_wide_pct=cert["pairedWideHalfPct"] if overlays else None,
        )
