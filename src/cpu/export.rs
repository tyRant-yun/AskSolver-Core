use riverline_river_cpu::{
    cards::{card, combo, label, Combo},
    ir::{Action, Kind, Rules, Tree},
    Solver,
};
use std::io::{self, Write};
type Ranges = [Vec<(Combo, f64)>; 2];

fn action(a: Action) -> String {
    match a {
        Action::Check => "check".into(),
        Action::Fold => "fold".into(),
        Action::Call => "call".into(),
        Action::Bet(n) => format!("bet-{n}"),
        Action::Raise(n) => format!("raise-{n}"),
    }
}
fn emit_node(
    w: &mut impl Write,
    solver: &Solver,
    ranges: &Ranges,
    id: usize,
    path: &mut Vec<Action>,
) -> Result<(), Box<dyn std::error::Error>> {
    let n = &solver.tree().nodes()[id];
    let (kind, seat) = match n.kind {
        Kind::Decision(p) => ("decision", p.to_string()),
        Kind::Folded(p) => ("fold", p.to_string()),
        Kind::Showdown => ("showdown", "-".into()),
    };
    writeln!(
        w,
        "node\t{id}\t{kind}\t{seat}\t{}\t{}",
        n.paid[0], n.paid[1]
    )?;
    if let Kind::Decision(p) = n.kind {
        for &(hand, _) in &ranges[p] {
            let q = solver.query(path, hand)?;
            for (a, (act, _)) in n.edges.iter().enumerate() {
                let ev = q
                    .action_ev
                    .as_ref()
                    .map_or_else(|| "NA".into(), |v| v[a].to_string());
                writeln!(
                    w,
                    "policy\t{id}\t{}\t{}\t{}\t{ev}\t{}\t{}",
                    label(hand),
                    action(*act),
                    q.strategy[a],
                    q.combo_path_mass,
                    q.node_path_mass
                )?;
            }
        }
    }
    for &(act, child) in &n.edges {
        writeln!(w, "edge\t{id}\t{}\t{child}", action(act))?;
        path.push(act);
        emit_node(w, solver, ranges, child, path)?;
        path.pop();
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (train, args) = match args.as_slice() {
        [flag, rest @ ..] if flag == "--cfr-plus" => {
            (Solver::train_plus as fn(&mut Solver, usize), rest)
        }
        [flag, rest @ ..] if flag == "--alternating-vanilla" => (
            Solver::train_alternating_vanilla as fn(&mut Solver, usize),
            rest,
        ),
        rest => (Solver::train as fn(&mut Solver, usize), rest),
    };
    let (case, max_iters, target) =
        match args {
            [case] => (case, 20_000, None),
            [case, iterations] => (case, iterations.parse::<usize>()?, None),
            [case, iterations, target] => (
                case,
                iterations.parse::<usize>()?,
                Some(target.parse::<f64>()?),
            ),
            _ => return Err(
                "usage: river-export [--cfr-plus|--alternating-vanilla] half-pot|asymmetric [max_iters [target_centibb]]"
                    .into(),
            ),
        };
    if !(1..=1_000_000).contains(&max_iters) {
        return Err("iterations must be in 1..=1000000".into());
    }
    if target.is_some_and(|x| !x.is_finite() || x < 0.) {
        return Err("target must be finite and nonnegative".into());
    }
    let board = ["2c", "7d", "Jh", "9s", "4c"];
    let mut rules = Rules {
        pot: 200,
        stacks: [100, 100],
        minimum: 10,
        raise_cap: 0,
        bets: [vec![5000], vec![]],
        raises: [vec![], vec![]],
    };
    let mut ranges = [
        vec![
            (combo("AcAd")?, 1.),
            (combo("QcQd")?, 1.),
            (combo("3s3h")?, 0.),
        ],
        vec![(combo("KcKd")?, 1.)],
    ];
    match case.as_str() {
        "half-pot" => {}
        "asymmetric" => {
            rules.stacks = [360, 500];
            rules.raise_cap = 2;
            rules.bets = [vec![2500, 7500], vec![5000, 10000]];
            rules.raises = [vec![5000, 10000], vec![2500, 7500]];
            ranges[0][1].1 = 2.;
            ranges[1].push((combo("AcKs")?, 0.5));
        }
        _ => return Err("unknown river fixture".into()),
    }
    let mut board_ids = [0; 5];
    for (i, s) in board.iter().enumerate() {
        board_ids[i] = card(s)?
    }
    let mut solver = Solver::new(Tree::build(&rules)?, board_ids, ranges.clone())?;

    let iterations = if let Some(target) = target {
        let mut n = 0;
        while n < max_iters {
            let chunk = (max_iters - n).min(10);
            train(&mut solver, chunk);
            n += chunk;
            if solver.exploitability() <= target {
                break;
            }
        }
        if solver.exploitability() > target {
            return Err(format!("quality target not met after {n} iterations").into());
        }
        n
    } else {
        train(&mut solver, max_iters);
        max_iters
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "river-policy\t1\t{case}\t{iterations}")?;
    writeln!(out, "board\t{}", board.join("\t"))?;
    writeln!(
        out,
        "game\t{}\t{}\t{}\t{}\t{}",
        rules.pot, rules.stacks[0], rules.stacks[1], rules.minimum, rules.raise_cap
    )?;
    for (p, hands) in ranges.iter().enumerate() {
        for &(hand, weight) in hands {
            writeln!(out, "hand\t{p}\t{}\t{weight}", label(hand))?;
        }
    }
    emit_node(&mut out, &solver, &ranges, 0, &mut vec![])?;
    let ev = solver.values(false);
    let br = solver.values(true);
    writeln!(
        out,
        "observed\t{}\t{}\t{}\t{}\t{}",
        ev[0],
        ev[1],
        br[0],
        br[1],
        (br[0] + br[1]) / 2.
    )?;
    out.flush()?;
    Ok(())
}
