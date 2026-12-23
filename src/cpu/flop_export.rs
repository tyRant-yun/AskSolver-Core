//! Bounded independent flop solving; emits a validated average, not a partial result.
#[path = "postflop_args.rs"]
mod postflop_args;
use postflop_args::{range, street};
use riverline_river_cpu::{
    cards::card,
    flop_factored_train::{FactoredFlopTrainer, FactoredTrainingProfile},
    flop_train::{diagnose_flop_shape, FlopTrainer},
    ir::three_street::FlopTree,
};
use std::io::{self, BufWriter, Write};

pub(crate) fn run(
    args: &[String],
    out: &mut impl Write,
    log: &mut impl Write,
) -> Result<(), String> {
    let (factored, args) = match args {
        [mode, tail @ ..] if mode == "--factored-review" && tail.len() == 11 => (Some(false), tail),
        _ => (None, args),
    };
    run_with_admission(args, out, log, factored)
}

pub(crate) fn run_with_admission(
    args: &[String],
    out: &mut impl Write,
    log: &mut impl Write,
    factored: Option<bool>,
) -> Result<(), String> {
    run_profile(args, out, log, factored, None)
}

pub(crate) fn run_adaptive_args(
    args: &[String],
    out: &mut impl Write,
    log: &mut impl Write,
    memory_cap: usize,
) -> Result<(), String> {
    if args.len() != 11 || args.iter().any(|value| value.len() > 4096) {
        return Err("adaptive flop argv field exceeds bounded reference limit".into());
    }
    run_profile(args, out, log, Some(false), Some(memory_cap))
}

pub(crate) fn run_adaptive_frame(
    mut input: impl std::io::BufRead,
    out: &mut impl Write,
    log: &mut impl Write,
    memory_cap: usize,
) -> Result<(), String> {
    use std::io::Read;
    let mut bytes = Vec::new();
    input
        .by_ref()
        .take(65_537)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 65_536
        || !bytes.ends_with(b"\n")
        || bytes
            .iter()
            .any(|&b| b != b'\n' && !(b'!'..=b'~').contains(&b))
    {
        return Err("invalid adaptive flop frame encoding".into());
    }
    let text = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
    let mut lines = text.strip_suffix('\n').unwrap().split('\n');
    if lines.next() != Some("riverline-flop-adaptive-review/1") {
        return Err("invalid adaptive flop frame identity".into());
    }
    let args = lines.map(str::to_owned).collect::<Vec<_>>();
    if args.len() != 11 {
        return Err("invalid adaptive flop frame field count".into());
    }
    run_profile(&args, out, log, Some(false), Some(memory_cap))
}

fn run_profile(
    args: &[String],
    out: &mut impl Write,
    log: &mut impl Write,
    factored: Option<bool>,
    adaptive: Option<usize>,
) -> Result<(), String> {
    let (diagnostic, args) = match args {
        [mode, rest @ ..] if mode == "--diagnose-shape" => (true, rest),
        _ => (false, args),
    };
    let (alternating, args) = match args {
        [mode, rest @ ..] if mode == "--alternating-reference" => (true, rest),
        _ => (false, args),
    };
    let [board, pot, stack, minimum, oop, ip, f, t, r, max, goal] = args else {
        return Err(
            "usage: flop-export [--diagnose-shape] [--alternating-reference] BOARD POT STACK MIN OOP IP FLOP TURN RIVER ROUNDS TARGET_CBB"
                .into(),
        );
    };
    if args.iter().enumerate().any(|(i, s)| {
        s.len()
            > if adaptive.is_some() && [4, 5].contains(&i) {
                16_384
            } else {
                4096
            }
    }) {
        return Err("argument exceeds bounded reference limit".into());
    }
    let board: [u8; 3] = board
        .split(',')
        .map(card)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "expected three board cards")?;
    let pot: u32 = pot.parse().map_err(|_| "invalid pot")?;
    let stack: u32 = stack.parse().map_err(|_| "invalid stack")?;
    let minimum: u32 = minimum.parse().map_err(|_| "invalid minimum")?;
    if [pot, stack, minimum].iter().any(|x| *x > 1_000_000) {
        return Err("amount exceeds bounded reference limit".into());
    }
    let max: usize = max.parse().map_err(|_| "invalid rounds")?;
    let goal: f64 = goal.parse().map_err(|_| "invalid accuracy target")?;
    if !(1..=4000).contains(&max) || !goal.is_finite() || goal < 0. {
        return Err("rounds or accuracy target outside bounded reference limit".into());
    }
    let a = range(oop)?;
    let b = range(ip)?;
    let tree = FlopTree::build(
        board,
        &street(f, pot, stack, minimum)?,
        &street(t, pot, stack, minimum)?,
        &street(r, pot, stack, minimum)?,
        250_000,
    )?;
    if let Some(medium) = factored {
        if max > 400 {
            return Err("factored review round limit exceeded".into());
        }
        let start_profile = std::time::Instant::now();
        let mut train_total = std::time::Duration::ZERO;
        let mut train_profile = FactoredTrainingProfile::default();
        let mut audit_total = std::time::Duration::ZERO;
        let mut trainer = if let Some(cap) = adaptive {
            // Conservative preflight for this research mode; the external
            // Job Object remains the actual enforced committed-memory limit.
            let per_node =
                1024usize.saturating_add(a.len().saturating_add(b.len()).saturating_mul(64));
            let reserved = 8 * 1024 * 1024usize + tree.expanded_nodes.saturating_mul(per_node);
            if cap < reserved {
                return Err("memory-limit: adaptive flop preflight exceeds requested cap".into());
            }
            FactoredFlopTrainer::new_adaptive_review(&tree, [&a, &b])?
        } else if medium {
            FactoredFlopTrainer::new_medium_review(&tree, [&a, &b])?
        } else {
            FactoredFlopTrainer::new(&tree, [&a, &b])?
        };
        let preparation = start_profile.elapsed();
        loop {
            let audit_start = std::time::Instant::now();
            let quality = trainer.audit()?.half_nashconv;
            audit_total += audit_start.elapsed();
            if !quality.is_finite() || quality < 0. {
                return Err("invalid factored accuracy audit".into());
            }
            writeln!(log, "progress	{}	{quality}", trainer.rounds()).map_err(|e| e.to_string())?;
            log.flush().map_err(|e| e.to_string())?;
            if trainer.rounds() > 0 && quality <= goal {
                let finish = std::time::Instant::now();
                trainer.write_attained(goal, out)?;
                if medium {
                    writeln!(log,"phase-profile/1\tprepare_us={}\ttrain_us={}\taudit_us={}\tverify_export_us={}",
                        preparation.as_micros(),train_total.as_micros(),audit_total.as_micros(),
                        finish.elapsed().as_micros()).map_err(|e|e.to_string())?;
                    writeln!(
                        log,
                        "training-profile/1\tmix_us={}\tcfv_regret_us={}\taverage_us={}",
                        train_profile.mix.as_micros(),
                        train_profile.cfv_and_regret.as_micros(),
                        train_profile.average.as_micros()
                    )
                    .map_err(|e| e.to_string())?;
                    let t = &train_profile.terminal;
                    writeln!(log, "sampled-terminal/1\trate=64\tfold_samples={}\tfold_ns={}\tshow_samples={}\tshow_ns={}",
                        t.fold_count, t.fold_ns, t.show_count, t.show_ns).map_err(|e|e.to_string())?;
                }
                return Ok(());
            }
            if trainer.rounds() == max {
                return Err("accuracy target not reached".into());
            }
            let train_start = std::time::Instant::now();
            let batch = (max - trainer.rounds()).min(20);
            if medium {
                let p = trainer.advance_profiled(batch, true)?;
                train_profile.mix += p.mix;
                train_profile.cfv_and_regret += p.cfv_and_regret;
                train_profile.average += p.average;
                train_profile.terminal.merge(p.terminal);
            } else {
                trainer.advance(batch, true)?;
            }
            train_total += train_start.elapsed();
        }
    }
    if diagnostic {
        let s = diagnose_flop_shape(&tree, [&a, &b])?;
        writeln!(out, "flop-shape/1	nodes={}	pairs={}	pair_node_upper_bound={}	exact_pair_node_visits={}	showdown_bytes={}	arena_payload_bytes={}	policy_banks_bytes={}\tforced_decisions={}",
            s.nodes, s.pairs, s.pair_node_upper_bound, s.exact_pair_node_visits, s.showdown_bytes, s.arena_payload_bytes, s.policy_banks_bytes, s.forced_decisions).map_err(|e| e.to_string())?;
        return out.flush().map_err(|e| e.to_string());
    }
    let upper = tree
        .expanded_nodes
        .saturating_mul(a.len())
        .saturating_mul(b.len());
    // A round of alternating CFR+ scans the full tree twice. Charge
    // both passes to exactly the same work bound as the default.
    let charged_max = max.saturating_mul(if alternating { 2 } else { 1 });
    if upper.saturating_mul(charged_max) > 400_000_000 {
        return Err("bounded flop process work budget exceeded".into());
    }
    let mut s = FlopTrainer::new(&tree, [&a, &b], 1_000_000)?;
    loop {
        let v = s.audit()?;
        let quality = v.half_nashconv;
        if !quality.is_finite()
            || quality < -1e-9
            || !v
                .ev
                .iter()
                .chain(v.best_response.iter())
                .all(|x| x.is_finite())
        {
            return Err("invalid independent audit result".into());
        }
        writeln!(log, "progress\t{}\t{quality}", s.rounds()).map_err(|e| e.to_string())?;
        log.flush().map_err(|e| e.to_string())?;
        if s.rounds() > 0 && quality <= goal {
            return s.write_reference(&mut *out);
        }
        if s.rounds() == max {
            return Err("accuracy target not reached".into());
        }
        let batch = (max - s.rounds()).min(100);
        if alternating {
            s.train_alternating_reference(batch)?;
        } else {
            s.train(batch)?;
        }
    }
}
#[allow(dead_code)]
fn main() {
    let mut log = io::stderr().lock();
    if let Err(e) = run(
        &std::env::args().skip(1).collect::<Vec<_>>(),
        &mut BufWriter::new(io::stdout().lock()),
        &mut log,
    ) {
        let _ = writeln!(log, "error\t{e}");
        std::process::exit(2);
    }
}
