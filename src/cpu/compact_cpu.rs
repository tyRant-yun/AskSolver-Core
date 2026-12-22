//! Separate bounded research executable. Never selected by independent_cli.
#[allow(dead_code)]
mod flop_capacity_stdin;
mod native_memory;
use riverline_river_cpu::{
    compact::{Layout, Precision, MAX_PUBLIC_NODES, V1_PUBLIC_NODES},
    flop_factored_train::diagnose_compact_capacity,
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
    let [version, store, threads, rounds, budget, symmetry] = args.as_slice() else {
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
    let threads = parse(
        threads,
        1,
        std::thread::available_parallelism()
            .map_err(|e| e.to_string())?
            .get()
            .min(64),
    )?;
    let rounds = parse(rounds, 0, 1000)?;
    let dynamic = matches!(version.as_str(), "v2" | "verify-v2");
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
    let review = matches!(version.as_str(), "verify-v1" | "verify-v2");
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
    let (model, h) =
        flop_capacity_stdin::build_input(&fields, node_limit, "invalid amount", "invalid range")?;
    let ranges = [h[0].as_slice(), h[1].as_slice()];
    let total = diagnose_compact_capacity(&model, ranges)?
        .totals
        .live_action_slots;
    let layout = Layout::build(&model, ranges, threads, iso)?;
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
        println!("compact/2 bits={store} threads={threads} nodes={} oop={} ip={} full_cells={total} cells={} decisions={} turns={turns} rivers={rivers} banks={} workspace={} replay={extra} required={required} budget={budget} free={free} commit={commit} recheck_free={recheck_free} recheck_commit={recheck_commit} bound={bound} admitted={} plan_s={elapsed:.6}",model.expanded_nodes,h[0].len(),h[1].len(),layout.cells,layout.scale_rows,resident-layout.plan_bytes,layout.plan_bytes,required<=budget);
    } else {
        println!("compact/1 bits={store} threads={threads} nodes={} full_cells={total} cells={} turns={turns} rivers={rivers} required={required} budget={budget} plan_s={elapsed:.6}",model.expanded_nodes,layout.cells);
    }
    if required > budget {
        return Err(format!(
            "memory-limit: {bound} resident banks and workspace"
        ));
    }
    if rounds == 0 {
        return Ok(());
    }
    let mut solver = layout.allocate_precision(kind, budget)?;
    println!("prepare_s={:.6}", start.elapsed().as_secs_f64());
    let train = Instant::now();
    for _ in 0..rounds {
        solver.step();
    }
    let seconds = train.elapsed().as_secs_f64();
    println!(
        "rounds={rounds} train_s={seconds:.6} ms_round={:.4}",
        seconds * 1000. / rounds as f64
    );
    let audit = Instant::now();
    let (ev, br) = solver.evaluate();
    println!(
        "ev={ev:?} br={br:?} half_cbb={:.9} audit_s={:.6}",
        (br[0] + br[1]) / 2.,
        audit.elapsed().as_secs_f64()
    );
    if ev.iter().chain(&br).any(|x| !x.is_finite())
        || (ev[0] + ev[1]).abs() > 0.01
        || (0..2).any(|p| br[p] + 0.01 < ev[p])
    {
        return Err("numerical consistency failure".into());
    }
    if review {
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
    Ok(())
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
