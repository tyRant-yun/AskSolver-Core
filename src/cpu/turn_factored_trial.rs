#[path = "postflop_args.rs"]
mod postflop_args;
use postflop_args::{range, street};
use riverline_river_cpu::{
    cards::card, flop_factored_train::FactoredFlopTrainer, ir::two_street::TurnTree,
};
use std::io::{Read, Write};

pub(crate) fn run(
    mut input: impl std::io::BufRead,
    out: &mut impl Write,
    log: &mut impl Write,
    cap: usize,
) -> Result<(), String> {
    let mut frame = Vec::new();
    input
        .by_ref()
        .take(65_537)
        .read_to_end(&mut frame)
        .map_err(|e| e.to_string())?;
    if frame.len() > 65_536
        || !frame.ends_with(b"\n")
        || frame
            .iter()
            .any(|&b| b != b'\n' && !(b'!'..=b'~').contains(&b))
    {
        return Err("invalid turn trial input frame".into());
    }
    let text = std::str::from_utf8(&frame).map_err(|e| e.to_string())?;
    let fields = text
        .strip_suffix('\n')
        .unwrap()
        .split('\n')
        .collect::<Vec<_>>();
    let [schema, board, pot, stack, minimum, oop, ip, t, r, rounds, goal] = fields.as_slice()
    else {
        return Err("invalid turn trial field count".into());
    };
    let focused = *schema == "riverline-turn-trial-dcfr-focus/1";
    let discounted = focused || *schema == "riverline-turn-trial-dcfr/1";
    if (!discounted && *schema != "riverline-turn-trial/1")
        || oop.len() > 16_384
        || ip.len() > 16_384
    {
        return Err("invalid turn trial frame identity or range length".into());
    }
    let chip = |s: &str| {
        s.parse::<u32>()
            .ok()
            .filter(|x| (1..=1_000_000).contains(x))
            .ok_or("invalid chips")
    };
    let [pot, stack, minimum] = [chip(pot)?, chip(stack)?, chip(minimum)?];
    let model = TurnTree::build(
        board
            .split(',')
            .map(card)
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| "expected four public cards")?,
        &street(t, pot, stack, minimum)?,
        &street(r, pot, stack, minimum)?,
        40_000,
    )?;
    let a = range(oop)?;
    let b = range(ip)?;
    let count = rounds.parse::<usize>().map_err(|_| "invalid rounds")?;
    let goal = goal.parse::<f64>().map_err(|_| "invalid target")?;
    if !(1..=400).contains(&count) || !goal.is_finite() || goal < 0. {
        return Err("invalid turn trial stopping limits".into());
    }
    let mut solver = FactoredFlopTrainer::new_turn_trial(&model, [&a, &b], cap)?;
    writeln!(
        log,
        "turn-trial/1\tnodes={}\toop={}\tip={}",
        model.expanded_nodes,
        a.len(),
        b.len()
    )
    .map_err(|e| e.to_string())?;
    let mut total = std::time::Duration::ZERO;
    let mut ver = std::time::Duration::ZERO;
    while solver.rounds() < count {
        let start = std::time::Instant::now();
        let step = (count - solver.rounds()).min(20);
        let p = if focused {
            solver.advance_turn_dcfr_focus_trial(step)?
        } else if discounted {
            solver.advance_turn_dcfr_trial(step)?
        } else {
            solver.advance_turn_trial(step)?
        };
        total += start.elapsed();
        let start = std::time::Instant::now();
        let q = solver.audit_wide_progress()?.half_nashconv;
        ver += start.elapsed();
        writeln!(
            log,
            "progress\t{}\t{q}\ttrain_ms={}\taudit_ms={}\tcfv_regret_us={}",
            solver.rounds(),
            total.as_millis(),
            ver.as_millis(),
            p.cfv_and_regret.as_micros()
        )
        .and_then(|_| log.flush())
        .map_err(|e| e.to_string())?;
        if q <= goal && solver.write_turn_trial(&model, goal, out)? {
            return Ok(());
        }
    }
    Err("turn trial accuracy target not reached".into())
}
