//! Standalone, memory-guarded CPU river. No private cards are simulated beyond the fixed board.
#[path = "postflop_args.rs"]
mod postflop_args;
use postflop_args::{range, street};
use riverline_river_cpu::{cards::card, ir::Tree, Solver};
use std::io::Write;

pub(crate) fn run(
    args: &[String],
    out: &mut impl Write,
    log: &mut impl Write,
) -> Result<(), String> {
    run_with_mode(args, out, log, false)
}
pub(crate) fn run_framed(
    mut input: impl std::io::BufRead,
    out: &mut impl Write,
    log: &mut impl Write,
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
        return Err("invalid bounded river frame encoding".into());
    }
    let wire = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
    let mut lines = wire.strip_suffix('\n').unwrap().split('\n');
    if lines.next() != Some("riverline-river-review/1") {
        return Err("invalid river frame identity".into());
    }
    run_with_mode(
        &lines.map(str::to_owned).collect::<Vec<_>>(),
        out,
        log,
        true,
    )
}

fn run_with_mode(
    args: &[String],
    out: &mut impl Write,
    log: &mut impl Write,
    framed: bool,
) -> Result<(), String> {
    let [board, pot, stack, minimum, oop, ip, menu, rounds, goal] = args else {
        return Err(
            "usage: river-cpu-review BOARD POT STACK MIN OOP IP RIVER ROUNDS TARGET_CBB".into(),
        );
    };
    if args.iter().enumerate().any(|(i, a)| {
        a.len()
            > if framed && (i == 4 || i == 5) {
                16_384
            } else {
                4096
            }
    }) {
        return Err("argument exceeds bounded reference limit".into());
    }
    fn amount(s: &str) -> Result<u32, String> {
        s.parse::<u32>()
            .ok()
            .filter(|v| (1..=1_000_000).contains(v))
            .ok_or_else(|| "amount outside bounded reference limit".into())
    }
    let board: [u8; 5] = board
        .split(',')
        .map(|c| card(c).map_err(|_| "invalid card"))
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "expected five board cards")?;
    if board
        .iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        != 5
    {
        return Err("duplicate board cards".into());
    }
    let rounds: usize = rounds.parse().map_err(|_| "invalid rounds")?;
    let goal: f64 = goal.parse().map_err(|_| "invalid accuracy target")?;
    if !(1..=20_000).contains(&rounds) || !goal.is_finite() || goal < 0. {
        return Err("rounds or accuracy target outside bounded reference limit".into());
    }
    let ranges = [range(oop)?, range(ip)?];
    let rule = street(menu, amount(pot)?, amount(stack)?, amount(minimum)?)?;
    let tree = Tree::build(&rule)?;
    let visits = tree
        .nodes()
        .len()
        .saturating_mul(ranges[0].len())
        .saturating_mul(ranges[1].len());
    let shape = if framed {
        tree.nodes().len() <= 8_192
            && ranges.iter().all(|r| r.len() <= 1_176)
            && visits <= 12_000_000
            && tree
                .nodes()
                .len()
                .saturating_mul(ranges[0].len() + ranges[1].len())
                .saturating_mul(rounds)
                <= 35_000_000
    } else {
        tree.nodes().len() <= 20_000
            && visits.saturating_mul(rounds).saturating_mul(2) <= 50_000_000
    };
    if !shape {
        return Err("bounded river process work budget exceeded".into());
    }
    let mut solver = Solver::new(tree, board, ranges)?;
    let mut n = 0;
    while n < rounds {
        let chunk = (rounds - n).min(20);
        if framed {
            solver.train_plus_factored(chunk)?;
        } else {
            solver.train_plus(chunk);
        }
        n += chunk;
        let ev = solver.values(false);
        let br = solver.values(true);
        let score = (br[0] + br[1]) / 2.;
        if !ev.iter().chain(&br).all(|value| value.is_finite()) || score < -1e-9 {
            return Err("invalid independent audit result".into());
        }
        let score = score.max(0.);
        writeln!(log, "progress\t{n}\t{score}")
            .and_then(|_| log.flush())
            .map_err(|e| e.to_string())?;
        if score <= goal {
            return solver.write_river_reference(out, n, ev, br, score);
        }
    }
    Err("accuracy target not reached".into())
}
