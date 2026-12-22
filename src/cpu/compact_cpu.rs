//! Separate bounded research executable. Never selected by independent_cli.
#[allow(dead_code)]
mod flop_capacity_stdin;
mod native_memory;
use riverline_river_cpu::{compact::Layout, flop_factored_train::diagnose_compact_capacity};
use std::time::Instant;
fn main() -> Result<(), String> {
    let start = Instant::now();
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [version, store, threads, rounds, budget, symmetry] = args.as_slice() else {
        return Err("expected (v1|verify-v1) (16|32) threads rounds MiB (iso|full)".into());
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
    let budget = parse(budget, 256, 4096)? << 20;
    let packed = match store.as_str() {
        "16" => true,
        "32" => false,
        _ => return Err("invalid storage".into()),
    };
    let iso = match symmetry.as_str() {
        "iso" => true,
        "full" => false,
        _ => return Err("invalid symmetry mode".into()),
    };
    let review = version == "verify-v1";
    if version != "v1" && !review {
        return Err("invalid version".into());
    }
    let available = native_memory::Limit::available()?;
    // Windows rounds job commit limits to pages. Always round down first.
    let budget = budget.min(available.saturating_sub((available / 4).max(512 << 20))) & !65535;
    if budget < 256 << 20 {
        return Err("insufficient free RAM or commit headroom".into());
    }
    let _guard = native_memory::Limit::install(budget)?;
    let fields = flop_capacity_stdin::fields(std::io::stdin().lock())?;
    let (model, h) =
        flop_capacity_stdin::build_input(&fields, 8_000_000, "invalid amount", "invalid range")?;
    let ranges = [h[0].as_slice(), h[1].as_slice()];
    let total = diagnose_compact_capacity(&model, ranges)?
        .totals
        .live_action_slots;
    let layout = Layout::build(&model, ranges, threads, iso)?;
    let (turns, rivers) = layout.deals();
    let extra = if review {
        model.expanded_nodes * 256 + (192 << 20)
    } else {
        0
    };
    let required = layout.bytes(packed) + extra;
    println!("compact/1 bits={store} threads={threads} nodes={} full_cells={total} cells={} turns={turns} rivers={rivers} required={required} budget={budget} plan_s={:.6}",model.expanded_nodes,layout.cells,start.elapsed().as_secs_f64());
    if required > budget {
        return Err("memory-limit: resident banks and workspace".into());
    }
    if rounds == 0 {
        return Ok(());
    }
    let mut solver = layout.allocate(packed, budget)?;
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
