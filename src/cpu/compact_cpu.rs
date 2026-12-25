//! Separate bounded research executable. Never selected by independent_cli.
#[allow(dead_code)]
mod flop_capacity_stdin;
mod native_memory;
mod quality_cadence;
use quality_cadence::{Cadence, Observation};
use riverline_river_cpu::{
    cards::card,
    compact::{Layout, Precision, Start, MAX_PUBLIC_NODES, V1_PUBLIC_NODES},
    flop_factored_train::diagnose_compact_capacity,
    ir::{two_street::TurnTree, Tree},
};
use std::time::Instant;
const MIB: usize = 1 << 20;
fn headroom(free: usize, commit: usize, requested: usize) -> (usize, &'static str) {
    // Keep physical pages for the interactive desktop and separate commit slack.
    let ram = free.saturating_sub((free / 8).max(768 * MIB));
    let virtual_limit = commit.saturating_sub((commit / 8).max(1024 * MIB));
    let (limit, reason) = if requested <= ram.min(virtual_limit) {
        (requested, "requested")
    } else if ram <= virtual_limit {
        (ram, "ram")
    } else {
        (virtual_limit, "commit")
    };
    (limit & !65535, reason)
}
fn main() -> Result<(), String> {
    let start = Instant::now();
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args == ["--describe-cadence"] {
        println!("compact-quality-cadence/1 profiles=no-target,fixed-target,adaptive-v1 adaptive-max-gap=1000");
        return Ok(());
    }
    if args == ["--describe-packed-v1"] {
        println!("compact-study-packed/1 source={} average=physical-average-native/1 rounds=1000 bits=8,16,32 streets=3,4,5",option_env!("RIVERLINE_INDEPENDENT_SOURCE_COMMIT").unwrap_or("unbound"));
        return Ok(());
    }
    if args == ["--describe-v2"] {
        println!("compact-study/2 source={} average=physical-average/2 rounds=1000 bits=8,16,32 streets=3,4,5",option_env!("RIVERLINE_INDEPENDENT_SOURCE_COMMIT").unwrap_or("unbound"));
        return Ok(());
    }
    if args == ["--describe"] {
        println!(
            "compact-study/1 source={} average=physical-average/1 rounds=1000 bits=8,16,32",
            option_env!("RIVERLINE_INDEPENDENT_SOURCE_COMMIT").unwrap_or("unbound")
        );
        return Ok(());
    }
    let thread_limit = || {
        std::thread::available_parallelism()
            .map(|n| n.get().min(64))
            .map_err(|e| e.to_string())
    };
    if args == ["--max-threads"] {
        println!("{}", thread_limit()?);
        return Ok(());
    }
    let [version, store, threads, rounds, budget, symmetry, rest @ ..] = args.as_slice() else {
        return Err(
            "expected (v1|verify-v1|v2|verify-v2) (8|16|32) threads rounds (MiB|auto) (iso|full)"
                .into(),
        );
    };
    let parse = |s: &str, lo, hi| {
        s.parse::<usize>()
            .ok()
            .filter(|v| *v >= lo && *v <= hi)
            .ok_or("argument outside bounds")
    };
    let threads = parse(threads, 1, thread_limit()?).map_err(|_| "thread-limit")?;
    let rounds = parse(rounds, 0, 1000)?;
    let native_export = version == "study-packed-v1";
    let unified = version == "study-v2" || native_export;
    let study = unified || version == "study-v1";
    let parse_study = |ms: &str, cbb: &str, interval: &str, check: &str| {
        Ok::<_, String>((
            parse(ms, 0, 86400000)?,
            cbb.parse::<f64>()
                .ok()
                .filter(|x| (0.0..=1000000.).contains(x))
                .ok_or("invalid target")?,
            parse(interval, 1, 1000)?,
            parse(check, 0, 1)? == 1,
        ))
    };
    let ((time_ms, target, every, physical), adaptive_max) = match rest {
        [ms, cbb, interval, check] if study => (parse_study(ms, cbb, interval, check)?, None),
        [ms, cbb, interval, check, profile, max_gap] if unified && profile == "adaptive-v1" => {
            let settings = parse_study(ms, cbb, interval, check)?;
            if settings.1 == 0. {
                return Err("adaptive-v1 requires a positive target".into());
            }
            let max_gap = parse(max_gap, settings.2, 1000)?;
            (settings, Some(max_gap))
        }
        [] if !study => ((0, 0., 1, false), None),
        _ => return Err("invalid study arguments".into()),
    };
    let mut cadence = Cadence::new(target, every, adaptive_max);
    let dynamic = study || matches!(version.as_str(), "v2" | "verify-v2");
    let requested = match budget.as_str() {
        "auto" if dynamic => usize::MAX,
        _ => parse(budget, 256, if dynamic { usize::MAX >> 20 } else { 4096 })? << 20,
    };
    let kind = match store.as_str() {
        "8" if dynamic => Precision::Packed8,
        "16" => Precision::Packed16,
        "32" => Precision::Float32,
        _ => return Err("invalid storage for protocol".into()),
    };
    let iso = match symmetry.as_str() {
        "iso" => true,
        "full" => false,
        _ => return Err("invalid symmetry mode".into()),
    };
    let review = physical || matches!(version.as_str(), "verify-v1" | "verify-v2");
    if !dynamic && !review && version != "v1" {
        return Err("invalid version".into());
    }
    let (free, commit) = native_memory::Limit::available()?;
    let available = free.min(commit);
    let (initial, reason) = if dynamic {
        headroom(free, commit, requested)
    } else {
        (
            requested.min(available.saturating_sub((available / 4).max(512 * MIB))) & !65535,
            "v1",
        )
    };
    if initial < 256 * MIB {
        return Err(format!(
            "memory-limit: {reason} free={free} commit={commit} budget={initial}"
        ));
    }
    let _guard = native_memory::Limit::install(initial)?;
    let node_limit = if dynamic {
        MAX_PUBLIC_NODES
    } else {
        V1_PUBLIC_NODES
    };
    let fields = flop_capacity_stdin::fields(std::io::stdin().lock())?;
    let n = fields[0].split(',').count();
    let (flop, turn, river);
    let (model, h, total) = if n == 3 {
        let (m, h) = flop_capacity_stdin::build_input(
            &fields,
            node_limit,
            "invalid amount",
            "invalid range",
        )?;
        flop = m;
        let total = diagnose_compact_capacity(&flop, [&h[0], &h[1]])?
            .totals
            .live_action_slots;
        (Start::Flop(&flop), h, total)
    } else {
        if !unified || !(4..=5).contains(&n) || fields[6..6 + n - 3].iter().any(|s| s != "-") {
            return Err("invalid start street".into());
        }
        use flop_capacity_stdin::postflop_args::{range, street};
        let board = fields[0]
            .split(',')
            .map(card)
            .collect::<Result<Vec<_>, _>>()?;
        let amount = |i: usize| {
            fields[i]
                .parse::<u32>()
                .ok()
                .filter(|v| (1..=1000000).contains(v))
                .ok_or("invalid amount")
        };
        let rules = |i: usize| street(&fields[i], amount(1)?, amount(2)?, amount(3)?);
        let h = [range(&fields[4])?, range(&fields[5])?];
        if h.iter().any(|side| side.len() > 1326) {
            return Err("invalid range".into());
        }
        let slots = |tree: &Tree| {
            tree.nodes()
                .iter()
                .map(|node| match node.kind {
                    riverline_river_cpu::ir::Kind::Decision(p) => node.edges.len() * h[p].len(),
                    _ => 0,
                })
                .sum::<usize>()
        };
        if n == 4 {
            let r = (0..52).find(|c| !board.contains(c)).unwrap();
            turn = TurnTree::build(
                board.try_into().unwrap(),
                &rules(7)?,
                &rules(8)?,
                node_limit,
            )?;
            let total = slots(&turn.turn)
                + 46 * (0..turn.turn.nodes().len())
                    .filter_map(|i| turn.river_edge(i, r)?.betting)
                    .map(slots)
                    .sum::<usize>();
            (Start::Turn(&turn), h, total)
        } else {
            river = Tree::build(&rules(8)?)?;
            let total = slots(&river);
            (Start::River(&river, board.try_into().unwrap()), h, total)
        }
    };
    let layout = Layout::from_start(model, [&h[0], &h[1]], threads, iso)?;
    let (turns, rivers) = layout.deals();
    let extra = if review { layout.replay_bytes() } else { 0 };
    let resident = layout.resident_bytes(kind);
    let required = resident + extra;
    let (recheck_free, recheck_commit) = native_memory::Limit::available()?;
    let (budget, bound) = if dynamic {
        let (now, cause) = headroom(recheck_free, recheck_commit, requested);
        if now < initial {
            (now, cause)
        } else {
            (initial, reason)
        }
    } else {
        (initial, reason)
    };
    let elapsed = start.elapsed().as_secs_f64();
    if dynamic {
        println!("compact/2 bits={store} threads={threads} nodes={} oop={} ip={} full_cells={total} cells={} decisions={} turns={turns} rivers={rivers} banks={} workspace={} replay={extra} required={required} budget={budget} free={free} commit={commit} recheck_free={recheck_free} recheck_commit={recheck_commit} bound={bound} admitted={} plan_s={elapsed:.6}",model.nodes(),h[0].len(),h[1].len(),layout.cells,layout.scale_rows,resident-layout.plan_bytes,layout.plan_bytes,required<=budget);
    } else {
        println!("compact/1 bits={store} threads={threads} nodes={} full_cells={total} cells={} turns={turns} rivers={rivers} required={required} budget={budget} plan_s={elapsed:.6}",model.nodes(),layout.cells);
    }
    if required > budget {
        return Err(format!(
            "memory-limit: {bound} resident banks and workspace"
        ));
    }
    let output = |path: &str| {
        std::fs::File::create_new(path)
            .map(|f| std::io::BufWriter::with_capacity(1 << 20, f))
            .map_err(|e| format!("output: {e}"))
    };
    if study {
        model
            .witness(output("topology.tsv")?)
            .map_err(|e| format!("output: {e}"))?;
    }
    if rounds == 0 {
        return Ok(());
    }
    let mut solver = layout.allocate_precision(kind, budget)?;
    println!("prepare_s={:.6}", start.elapsed().as_secs_f64());
    let train = Instant::now();
    let mut done = 0;
    let mut reason = "rounds";
    let mut last = None;
    let mut quality_s = 0.;
    let mut quality_checks = 0;
    let mut step_s = 0.;
    for i in 1..=rounds {
        let step = study.then(Instant::now);
        solver.step();
        if let Some(step) = step {
            step_s += step.elapsed().as_secs_f64();
        }
        done = i;
        last = None;
        if study {
            let elapsed_s = train.elapsed().as_secs_f64();
            let step_avg = step_s / i as f64;
            if let Some(trigger) = cadence.due(i, rounds, elapsed_s, step_avg, time_ms) {
                let check = Instant::now();
                let (ev, br) = solver.evaluate();
                let check_s = check.elapsed().as_secs_f64();
                quality_checks += 1;
                quality_s += check_s;
                let half = (br[0] + br[1]) / 2.;
                if !consistent(ev, br) {
                    return Err("numerical consistency failure".into());
                }
                let next = cadence.observed(
                    Observation {
                        round: i,
                        half,
                        check_s,
                        step_s: step_avg,
                    },
                    rounds,
                );
                println!("checked={i} half_cbb={half:.9} check_s={check_s:.6} check_trigger={trigger} next_check={next}");
                last = Some((ev, br));
                if half <= target {
                    reason = "target";
                }
            }
            println!(
                "iteration={i} elapsed_s={:.6}",
                train.elapsed().as_secs_f64()
            );
            if reason == "target" {
                break;
            }
            if time_ms > 0 && train.elapsed().as_millis() >= time_ms as u128 {
                reason = "time";
                break;
            }
        }
    }
    let rounds = done;
    let seconds = train.elapsed().as_secs_f64();
    println!(
        "rounds={rounds} train_s={seconds:.6} ms_round={:.4}",
        seconds * 1000. / rounds as f64
    );
    let audit = Instant::now();
    let reused = last.is_some();
    let (ev, br) = last.unwrap_or_else(|| solver.evaluate());
    if !consistent(ev, br) {
        return Err("numerical consistency failure".into());
    }
    let final_quality_s = if reused {
        0.
    } else {
        quality_checks += 1;
        audit.elapsed().as_secs_f64()
    };
    if study {
        println!("quality_profile={} quality_interval={every} quality_max_gap={} quality_target_cbb={target} quality_time_ms={time_ms} quality_checks={quality_checks} final_checked_round={rounds} final_quality_reused={reused} final_quality_s={final_quality_s:.6} step_s={step_s:.6}", cadence.profile(), if target == 0. { 0 } else { adaptive_max.unwrap_or(every) });
    }
    if study {
        let met = target > 0. && (br[0] + br[1]) / 2. <= target;
        println!("stop={reason} target_met={met} checks_s={quality_s:.6}");
    }
    println!(
        "ev={ev:?} br={br:?} half_cbb={:.9} audit_s={:.6}",
        (br[0] + br[1]) / 2.,
        audit.elapsed().as_secs_f64()
    );
    if review && n == 3 {
        let (other, responses) = solver.audit_physical()?;
        println!(
            "physical_ev={other:?} physical_br={responses:?} half_cbb={:.9}",
            (responses[0] + responses[1]) / 2.
        );
        for (l, r) in ev
            .into_iter()
            .chain(br)
            .zip(other.into_iter().chain(responses))
        {
            if !r.is_finite() || (l - r).abs() > 0.005 {
                return Err("independent replay mismatch".into());
            }
        }
    }
    if study {
        let freeze = Instant::now();
        println!("replay_and_final_s={:.6}", audit.elapsed().as_secs_f64());
        if native_export {
            let width = match kind {
                Precision::Packed8 => 1,
                Precision::Packed16 => 2,
                Precision::Float32 => 4,
            };
            let dtype = match kind {
                Precision::Packed8 => "u8",
                Precision::Packed16 => "u16le",
                Precision::Float32 => "f32le",
            };
            solver
                .write_average_native_v1(output("policy.packed")?)
                .map_err(|e| format!("output: {e}"))?;
            let bytes = std::fs::metadata("policy.packed")
                .map_err(|e| format!("output: {e}"))?
                .len();
            if bytes % width != 0 {
                return Err("output: invalid native average length".into());
            }
            use std::io::Write;
            let mut descriptor = output("policy.packed.json")?;
            writeln!(descriptor, "{{\"format\":\"physical-average-native/1\",\"dtype\":\"{dtype}\",\"bits\":{store},\"slots\":{},\"bytes\":{bytes},\"order\":\"physical-average/2\",\"forcedCode\":1,\"normalization\":\"positive-sum-uniform-zero/1\"}}",bytes/width)
                .and_then(|_| descriptor.flush()).map_err(|e| format!("output: {e}"))?;
            println!("freeze_bytes={bytes} freeze_bits={store}");
        } else {
            solver
                .write_average_v1(output("policy.f32")?)
                .map_err(|e| format!("output: {e}"))?;
        }
        println!("freeze_s={:.6}", freeze.elapsed().as_secs_f64());
    }
    Ok(())
}
fn consistent(ev: [f64; 2], br: [f64; 2]) -> bool {
    ev.iter().chain(&br).all(|x| x.is_finite())
        && (ev[0] + ev[1]).abs() <= 0.01
        && (0..2).all(|p| br[p] + 0.01 >= ev[p])
}

#[cfg(test)]
mod admission {
    use super::*;
    #[test]
    fn ceilings_keep_independent_reserves_and_round_down() {
        let gib = 1024 * MIB;
        assert_eq!(headroom(8 * gib, 16 * gib, usize::MAX), (7 * gib, "ram"));
        assert_eq!(headroom(10 * gib, 4 * gib, usize::MAX), (3 * gib, "commit"));
        assert_eq!(
            headroom(12 * gib, 8 * gib, 5 * gib + 123),
            (5 * gib, "requested")
        );
        assert_eq!(headroom(512 * MIB, 12 * gib, usize::MAX), (0, "ram"));
        assert_eq!(headroom(4 * gib, 768 * MIB, usize::MAX), (0, "commit"));
    }
}
