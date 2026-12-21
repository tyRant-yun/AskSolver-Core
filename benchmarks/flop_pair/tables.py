"""Derive decision, cost, rank, and minimax tables from verified receipts."""

import argparse
from itertools import combinations
from math import fsum
from pathlib import Path

from verify_pair import verify
from measure import ARMS, DEV, HOLDOUT, check
from spot import pct, profile
from game import MIB
from menus import table, write

EPS = 1e-7


def prices(pair):
    return "+".join(map(pct, pair))


def comparison(x, y):
    # x relative to y in bb/hand. Both games have the same centering constant.
    same = x["pair"] == y["pair"]
    low = 0.0 if same else x["lower"] - y["upper"]
    high = 0.0 if same else x["upper"] - y["lower"]
    return dict(
        ev_diff=x["ev"]["sb_ev"] - y["ev"]["sb_ev"],
        security_diff=x["lower"] - y["lower"],
        delta_min=low,
        delta_max=high,
        order="identical"
        if same
        else "higher"
        if low > EPS
        else "lower"
        if high < -EPS
        else "overlap",
    )


def diagnostic(items, picked, full):
    contestants = [full[tuple(y["pair"])] for y in items if tuple(y["pair"]) in full]
    anchor = full[picked]
    best = max(contestants, key=lambda y: y["lower"])
    highest = max(contestants, key=lambda y: y["ev"]["sb_ev"])
    others = [y for y in contestants if tuple(y["pair"]) != picked]
    return dict(
        tested=len(items),
        checked=len(contestants),
        selected=prices(picked),
        best_floor=prices(best["pair"]),
        best_ev=prices(highest["pair"]),
        measured_floor_loss=best["lower"] - anchor["lower"],
        measured_ev_loss=highest["ev"]["sb_ev"] - anchor["ev"]["sb_ev"],
        regret_min=max(0.0, best["lower"] - anchor["upper"]),
        regret_max=max([0.0] + [y["upper"] - anchor["lower"] for y in others]),
        proven_better=len([y for y in others if y["lower"] > anchor["upper"] + EPS]),
        proven_worse=len([y for y in others if y["upper"] < anchor["lower"] - EPS]),
        measured_floor_rank=1 + sum(y["lower"] > anchor["lower"] + EPS for y in others),
        measured_ev_rank=1
        + sum(y["ev"]["sb_ev"] > anchor["ev"]["sb_ev"] + EPS for y in others),
    )


def decomposition(board, by_arm, picked, deep):
    """Separate the best strategy actually reached from the short-run ranking."""
    out = []
    for name, trials in by_arm.items():
        ranked = sorted(trials, key=lambda x: -x["score"])
        whole = [deep[tuple(item["pair"])] for item in ranked]
        best = max(whole, key=lambda r: r["lower"])
        current = picked[name]
        check(ranked[0]["pair"] == current["pair"], "retrospective pick changed")
        winner = max(whole[:2], key=lambda r: r["lower"])
        out.append(
            dict(
                board=board,
                arm=name,
                chosen=prices(current["pair"]),
                chosen_L=current["lower"],
                best_in_pool=prices(best["pair"]),
                pool_L=best["lower"],
                pool_U=max(x["upper"] for x in whole),
                first_rank_of_best=next(
                    i + 1
                    for i, x in enumerate(whole)
                    if x["lower"] >= best["lower"] - EPS
                ),
                ranking_cost=best["lower"] - current["lower"],
                second=prices(whole[1]["pair"]),
                second_extra_s=whole[1]["wall_s"],
                best_of_two=prices(winner["pair"]),
                best_of_two_L=winner["lower"],
                remaining_cost_if_two=best["lower"] - winner["lower"],
                signed_bias_min=ranked[0]["score"] - current["upper"],
                signed_bias_max=ranked[0]["score"] - current["lower"],
                count_above_U=sum(
                    p["score"] > q["upper"] + EPS
                    for p, q in zip(ranked, whole, strict=True)
                ),
                count_below_L=sum(
                    p["score"] < q["lower"] - EPS
                    for p, q in zip(ranked, whole, strict=True)
                ),
            )
        )
    return out


def shorter(c, jobs, full, arm, trials):
    """Only replay decisions for which the actual past is observed."""
    board = c["board"]
    final = jobs[arm + "/final"]["result"]
    actual = c["completed"]["charges_s"][arm]
    # For either search, a shorter list uses its exact measured prefix. Only
    # locked has a fixed proposal path under changed per-probe stopping times.
    variants = [(n, 128) for n in range(5, 9)]
    if arm == "locked":
        variants = [(8, 64), (8, 96), *variants]
    for n, tick in variants:
        active = trials[:n]
        removed = trials[n:]
        saved_jobs = fsum(x["wall_s"] for x in removed)
        saved_training = fsum(x["train_s"] for x in removed)
        saved_steps = 0.0
        ranks = []
        for i, x in enumerate(active, 1):
            if tick == 128:
                ranks.append(x["score"])
                continue
            curve = jobs[f"{arm}/probe-{i:02}"]["receipt"]["schedule"]["curve"]
            point = next(item for item in curve if item["rounds"] == tick)
            delta = x["train_s"] - point["train_s"]
            saved_training += delta
            saved_steps += delta + fsum(
                item["eval_s"] for item in curve if item["rounds"] > tick
            )
            ranks.append(point["sb_ev"])
        j = max(range(n), key=ranks.__getitem__)
        selected = (
            final
            if active[j]["pair"] == final["pair"]
            else full[tuple(active[j]["pair"])]
        )
        delta = selected["wall_s"] - final["wall_s"]
        projected = actual - saved_jobs - saved_steps + delta
        unchanged = n == 8 and tick == 128
        check(
            not unchanged
            or (abs(projected - actual) < 1e-7 and selected["pair"] == final["pair"]),
            "uncut cost",
        )
        yield dict(
            board=board,
            arm=arm,
            trials=n,
            screen_rounds=tick,
            final_rounds=640,
            score_rule="avg96_128" if tick == 128 else f"EV{tick}",
            step=j + 1,
            picked=prices(selected["pair"]),
            measured_uncut_s=actual,
            omitted_jobs_s=saved_jobs,
            omitted_late_steps_s=saved_steps,
            train_saved_in_screen_s=saved_training,
            new_validation_delta_s=delta,
            estimated_total_s=projected,
            estimated_saved_s=actual - projected,
            saved_pct=100 * (1 - projected / actual),
            process_peak_MiB=max(q["local_peak"] for q in [*active, selected]) / MIB,
            L=selected["lower"],
            U=selected["upper"],
            ev=selected["ev"]["sb_ev"],
            **comparison(selected, final),
        )


def scores(probe, deep):
    curves = {r["rounds"]: r for r in deep["receipt"]["schedule"]["curve"]}
    return {
        **{f"EV{t}": curves[t]["sb_ev"] for t in (64, 96, 128, 192, 256, 384, 512)},
        "avg96_128": probe["score"],
        **{f"floor{t}": -curves[t]["bb_br"] for t in (96, 128, 256, 384, 512)},
    }


def horizons(rows, board, jobs, armset):
    """Diagnostic only. All policy files from the deep jobs are still required."""
    probes = {}
    for label, j in jobs.items():
        r = j["result"]
        if r["phase"] == "screen":
            probes.setdefault(tuple(r["pair"]), []).append((label.split("/")[0], j))

    for label, j in jobs.items():
        r = j["result"]
        if r["phase"] == "screen":
            continue
        pair = tuple(r["pair"])
        curve = j["receipt"]["schedule"]["curve"]
        trials = probes[pair]
        check(
            all(q["result"]["input"] == r["input"] for _, q in trials), "deal changed"
        )
        mismatch = max(
            abs(x[key] - y[key])
            for _, q in trials
            for x, y in zip(curve, q["receipt"]["schedule"]["curve"])
            for key in ("sb_ev", "bb_ev", "sb_br", "bb_br")
        )
        key = dict(board=board, job=label, small=pair[0], large=pair[1])
        passed = False
        for i, pt in enumerate(curve):
            ok = pt["half_pct"] <= 0.5
            tail = (
                r["train_s"] - pt["train_s"] + fsum(x["eval_s"] for x in curve[i + 1 :])
            )
            rows["horizons"].append(
                dict(
                    **key,
                    rounds=pt["rounds"],
                    inside=ok,
                    first_inside=ok and not passed,
                    half_pct=pt["half_pct"],
                    gpu_L=-pt["bb_br"],
                    gpu_U=pt["sb_br"],
                    L640=r["lower"],
                    U640=r["upper"],
                    loss_vs_640=r["lower"] + pt["bb_br"],
                    tail_train_eval_s=tail,
                    estimated_job_s=r["wall_s"] - tail,
                    matched_probes=len(trials),
                    max_prefix_delta=mismatch,
                )
            )
            passed |= ok
        if not label.startswith("audit/"):
            continue
        # The chosen L of *every* arm that tried this pair must exceed U.
        limit = min(armset[k]["lower"] for k, _ in trials)
        # 128 uses the already-paid FP64 response. Later U estimates are FP32.
        start = max(q["result"]["upper"] for _, q in trials)
        guard = 1e-5
        hits = [(128, start, j["done"]["seconds"])]
        for i, pt in enumerate(curve):
            if 128 < pt["rounds"] < curve[-1]["rounds"]:
                tail = (
                    r["train_s"]
                    - pt["train_s"]
                    + fsum(x["eval_s"] for x in curve[i + 1 :])
                )
                hits.append((pt["rounds"], pt["sb_br"], tail))
        stop, upper, saved = next(
            (p for p in hits if p[1] + guard < limit),
            (640, r["upper"], 0.0),
        )
        rows["audit_cutoffs"].append(
            dict(
                **key,
                arms=",".join(k for k, _ in trials),
                min_selected_L=limit,
                upper128=start,
                guard_bb=guard,
                stop=stop,
                upper_at_stop=upper,
                L640=r["lower"],
                U640=r["upper"],
                measured_s=j["done"]["seconds"],
                estimated_saved_s=saved,
                would_hide_better_L=stop < 640 and r["lower"] > limit + EPS,
            )
        )


def proposals(board, by_arm, fixed, deep):
    """Retrospective: how good were the probes AFTER the shared design?
    Bound the value of a uniform, publicly revealed choice. This is distinct
    from choosing the best, concealing the menu, or pooling the actions.
    """
    from search import PREFIX, TRIALS

    stats = {}
    for name, trials in by_arm.items():
        xs = trials[PREFIX:]
        n = len(xs)
        check(n == TRIALS - PREFIX > 0, "unmatched proposal count")
        ys = [deep[tuple(x["pair"])] for x in xs]
        inferior = [y["upper"] < fixed["lower"] - EPS for y in ys]
        stats[name] = dict(
            board=board,
            arm=name,
            proposals=n,
            above_fixed_L=sum(y["lower"] > fixed["lower"] + EPS for y in ys),
            above_fixed_v=sum(y["lower"] > fixed["upper"] + EPS for y in ys),
            below_fixed_v=sum(inferior),
            screen_jobs_s=fsum(x["wall_s"] for x in xs),
            screen_below_fixed_v_s=fsum(
                x["wall_s"] for x, bad in zip(xs, inferior, strict=True) if bad
            ),
            mean_nodes=fsum(x["shape"]["nodes"] for x in xs) / n,
            mean_L=fsum(y["lower"] for y in ys) / n,
            mean_U=fsum(y["upper"] for y in ys) / n,
            best_L=max(y["lower"] for y in ys),
        )
    base = stats["locked"]
    for name, row in stats.items():
        yield dict(
            **row,
            vs_locked_mean_L=row["mean_L"] - base["mean_L"],
            vs_locked_mean_v_min=row["mean_L"] - base["mean_U"]
            if name != "locked"
            else 0,
            vs_locked_mean_v_max=row["mean_U"] - base["mean_L"]
            if name != "locked"
            else 0,
        )


def derive(data, out):
    rows = {
        k: []
        for k in (
            "jobs",
            "curves",
            "routes",
            "steps",
            "audit",
            "misses",
            "comparisons",
            "partners",
            "common",
            "openings",
            "posthoc",
            "decomposition",
            "proposals",
            "shorter",
            "horizons",
            "audit_cutoffs",
            "cost",
        )
    }
    out.mkdir(exist_ok=False, parents=True)
    examples = out / "examples"
    examples.mkdir()
    for board, (c, jobs) in data.items():
        done = c["completed"]
        common = c["common"]
        armset = {k: jobs[k + "/final"]["result"] for k in ARMS}
        full = {
            tuple(v["result"]["pair"]): v
            for v in jobs.values()
            if v["result"]["phase"] != "screen"
        }
        audited = {k: v["result"] for k, v in full.items()}
        for label, q in jobs.items():
            r = q["receipt"]
            v = q["result"]
            shape = v["shape"]
            key = dict(
                board=board,
                label=label,
                menu=prices(v["pair"]),
                small=v["pair"][0],
                large=v["pair"][1],
            )
            rows["jobs"].append(
                dict(
                    **key,
                    nodes=shape["nodes"],
                    cells=shape["cells"],
                    plan_MiB=shape["admissionBytes"] / MIB,
                    local_MiB=v["local_peak"] / MIB,
                    device_MiB=v["device_peak"] / MIB,
                    reserve_min_MiB=(
                        r["memory"]["open_free"] - r["memory"]["peak_increase"]
                    )
                    / MIB,
                    resident_samples=v["coverage"]["active"],
                    max_sample_gap_ms=v["coverage"]["maxIntervalUS"] / 1000,
                    nonlocal_growth_MiB=(
                        r["memory"]["nonlocal_peak"] - r["memory"]["nonlocal_base"]
                    )
                    / MIB,
                    solver_init_s=r["gpu"]["init_s"],
                    upload_bytes=r["gpu"]["h2d"],
                    readback_bytes=r["readbackBytes"],
                    archive_bytes=q["status"]["archiveBytes"],
                    peak_C=r["memory"]["peak_temp"],
                    rounds=v["ticks"][-1],
                    stop=v["stop"],
                    **v["ev"],
                    floor=v["lower"],
                    **{
                        k: v[k]
                        for k in (
                            "score",
                            "flow_error",
                            "pre_s",
                            "subprocess_s",
                            "train_s",
                            "checkpoint_s",
                            "validation_s",
                            "fp64_s",
                            "seal_flow_s",
                            "wall_s",
                            "strategy",
                            "input",
                            "build",
                        )
                    },
                )
            )
            for p in r["schedule"]["curve"]:
                rows["curves"].append(dict(**key, **p))
        per_arm = {}
        for i, k in enumerate(ARMS):
            v = armset[k]
            pair = tuple(v["pair"])
            write(examples / f"{board}-{k}.profile.json", profile(pair))
            arm = c["control"][k]["arm"]
            union = common["results"][i]
            shots = [q["result"] for a, q in jobs.items() if a.startswith(k + "/")]
            cond = jobs[k + "/final"]["flow"]["flop"]
            ip = next(n for n in cond if n["node"] == 1)
            rows["routes"].append(
                dict(
                    board=board,
                    arm=k,
                    menu=prices(pair),
                    small=pair[0],
                    large=pair[1],
                    nodes=v["shape"]["nodes"],
                    cells=v["shape"]["cells"],
                    trials=len(shots) - 1,
                    screen_s=arm["screen_s"],
                    validation_s=arm["validation_s"],
                    launch_exit_s=done["arms_s"][k]
                    - arm["screen_s"]
                    - arm["validation_s"],
                    common_s=done["common_s"],
                    charged_s=done["charges_s"][k],
                    own_ev=v["ev"]["sb_ev"],
                    bb_br=v["ev"]["bb_br"],
                    sb_br=v["upper"],
                    L=v["lower"],
                    U=v["upper"],
                    half_pct=v["ev"]["half_pct"],
                    ip_check_pct=100 * ip["children"][0] / ip["probability"],
                    bb_check_pct=100 * ip["probability"],
                    common_ev=union["sb_ev"],
                    common_ip_br=union["upper"],
                    common_half_pct=union["half_pct"],
                    common_status=common["admission"],
                    common_nodes=common["shape"]["nodes"],
                    common_plan_MiB=common["shape"]["admissionBytes"] / MIB,
                    last_local_MiB=v["local_peak"] / MIB,
                    local_MiB=max(x["local_peak"] for x in shots) / MIB,
                    device_MiB=max(x["device_peak"] for x in shots) / MIB,
                )
            )
            for field in ("screen", "validation"):
                items = [q for q in shots if q["phase"] == field]
                if not items:
                    continue
                parts = (
                    "pre_s",
                    "train_s",
                    "checkpoint_s",
                    "validation_s",
                    "fp64_s",
                    "seal_flow_s",
                )
                totals = {a: fsum(x[a] for x in items) for a in parts}
                totals["solver_init_s"] = fsum(
                    x["receipt"]["gpu"]["init_s"]
                    for label, x in jobs.items()
                    if label.startswith(k + "/") and x["result"]["phase"] == field
                )
                elapsed = arm[field + "_s"]
                residual = elapsed - sum(totals.values())
                check(residual > -0.001, "wall ledger")
                rows["cost"].append(
                    dict(
                        board=board,
                        arm=k,
                        stage=field,
                        jobs=len(items),
                        rounds=sum(x["ticks"][-1] for x in items),
                        **totals,
                        other_setup_export_s=residual,
                        elapsed_s=elapsed,
                    )
                )
            options = union["options"]
            for slot in options["actions"]:
                rows["openings"].append(
                    dict(
                        board=board,
                        arm=k,
                        menu=prices(pair),
                        **slot,
                        mix_tv=options["mix_tv"],
                        joint_missing_bb=options["missing_bb"],
                    )
                )
            for candidate in options["extra"] or [dict(cbb=None, gain_bb=0.0)]:
                rows["common"].append(
                    dict(
                        board=board,
                        arm=k,
                        pair=prices(pair),
                        completed_bb_ip_ev=union["sb_ev"],
                        security=union["lower"],
                        restricted_br_fixed_bb=options["pair_br"],
                        wide_br=options["all_br"],
                        all_missing_bb=options["missing_bb"],
                        one_extra_cbb=candidate["cbb"],
                        one_extra_bb=candidate["gain_bb"],
                    )
                )
            if k == "fixed":
                continue
            trials = shots[:-1]
            per_arm[k] = trials
            rank = sorted(range(len(trials)), key=lambda j: -trials[j]["score"])
            for j, x in enumerate(trials):
                m = tuple(x["pair"])
                deep = audited.get(m)
                how = c["control"][k]["proposals"][j]["how"]
                rows["steps"].append(
                    dict(
                        board=board,
                        arm=k,
                        step=j + 1,
                        rule=how["rule"],
                        menu=prices(m),
                        small=m[0],
                        large=m[1],
                        score=x["score"],
                        rank=rank.index(j) + 1,
                        selected=m == pair,
                        predict=how.get("raw_prediction_bb"),
                        novelty=how.get("novelty"),
                        trial_s=x["wall_s"],
                        nodes=x["shape"]["nodes"],
                        local_MiB=x["local_peak"] / MIB,
                        pressure=x["ev"]["half_pct"],
                        ev640=deep["ev"]["sb_ev"] if deep else None,
                        L=deep["lower"] if deep else None,
                        U=deep["upper"] if deep else None,
                    )
                )
            rows["misses"].append(
                dict(board=board, arm=k, **diagnostic(trials, pair, audited))
            )
            if all(tuple(x["pair"]) in full for x in trials):
                tests = [scores(x, full[tuple(x["pair"])]) for x in trials]
                for key in tests[0]:
                    sorted_ids = sorted(
                        range(len(trials)), key=lambda j: -tests[j][key]
                    )
                    alt = tuple(trials[sorted_ids[0]]["pair"])
                    quality = [audited[tuple(x["pair"])]["lower"] for x in trials]
                    pairs = list(combinations(sorted_ids, 2))
                    rows["posthoc"].append(
                        dict(
                            board=board,
                            arm=k,
                            prefix=key,
                            chosen=prices(alt),
                            loss_floor=max(quality) - audited[alt]["lower"],
                            rank_reversals=sum(
                                quality[a] < quality[b] for a, b in pairs
                            ),
                            pair_count=len(pairs),
                        )
                    )
        horizons(rows, board, jobs, armset)
        if not c["missing"]:
            rows["decomposition"].extend(decomposition(board, per_arm, armset, audited))
            rows["proposals"].extend(
                proposals(board, per_arm, armset["fixed"], audited)
            )
            for arm, trials in per_arm.items():
                rows["shorter"].extend(shorter(c, jobs, audited, arm, trials))
        for k, other in [
            ("adaptive", "locked"),
            ("adaptive", "fixed"),
            ("locked", "fixed"),
        ]:
            rows["comparisons"].append(
                dict(
                    board=board,
                    a=k,
                    b=other,
                    **comparison(armset[k], armset[other]),
                    seconds_diff=done["charges_s"][k] - done["charges_s"][other],
                )
            )
        for left, right in combinations(sorted(audited), 2):
            shared = set(left).intersection(right)
            if not shared:
                continue
            base, alt = audited[left], audited[right]
            rows["partners"].append(
                dict(
                    board=board,
                    held_cbb=next(iter(shared)),
                    before_cbb=next(iter(set(left) - shared)),
                    after_cbb=next(iter(set(right) - shared)),
                    before_L=base["lower"],
                    before_U=base["upper"],
                    after_L=alt["lower"],
                    after_U=alt["upper"],
                    before_nodes=base["shape"]["nodes"],
                    after_nodes=alt["shape"]["nodes"],
                    **comparison(alt, base),
                )
            )
        for m, v in sorted(audited.items()):
            q = full[m]
            rows["audit"].append(
                dict(
                    board=board,
                    menu=prices(m),
                    small=m[0],
                    large=m[1],
                    available_in=",".join(
                        k
                        for k in ARMS[1:]
                        if any(
                            s["pair"] == list(m) for s in c["control"][k]["proposals"]
                        )
                    ),
                    selected_by=",".join(
                        k for k, x in armset.items() if x["pair"] == list(m)
                    ),
                    score=v["score"],
                    score_minus_U=v["score"] - v["upper"],
                    score_minus_L=v["score"] - v["lower"],
                    ev=v["ev"]["sb_ev"],
                    L=v["lower"],
                    U=v["upper"],
                    half_pct=v["ev"]["half_pct"],
                    job=q["label"],
                    wall_s=v["wall_s"],
                    audit_including_archive_s=q.get("done", {}).get("seconds", 0),
                    **comparison(v, armset["fixed"]),
                )
            )
    for k, values in rows.items():
        if values:
            table(out / (k + ".csv"), values)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--board", choices=[DEV, HOLDOUT])
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    derive(
        verify(a.evidence, [a.board] if a.board else (DEV, HOLDOUT), a.partial), a.out
    )
