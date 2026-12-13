//! Product planning boundary. This mode never starts a solver, loads a CUDA
//! driver or implies that the measured state fits on the current device.
use riverline_river_cpu::{
    cards::card,
    ir::{three_street::FlopTree, ResidentRaisePolicy, Rules},
};
use std::io::Write;

pub fn run(args: &[String], commit: &str, out: &mut impl Write) -> Result<(), String> {
    let [a, b, c, pot, stack, min, raise, oop, ip, flop_o, flop_i, turn_o, turn_i, river_o, river_i] =
        args
    else {
        return Err("resident plan requires 3 cards, pot/stack/minimum cbb, raise bps, OOP/IP widths and six street/seat menus in bps".into());
    };
    let parse = |x: &str| {
        x.parse::<u32>()
            .map_err(|_| "invalid unsigned integer".to_owned())
    };
    let (pot, stack, min) = (parse(pot)?, parse(stack)?, parse(min)?);
    let menus = |s: &str| -> Result<Vec<u32>, String> {
        if s.len() > 40 {
            return Err("menu too long".into());
        }
        if s == "-" {
            return Ok(vec![]);
        }
        let values = s.split(',').map(parse).collect::<Result<Vec<_>, _>>()?;
        if values.len() > 6
            || values.iter().any(|v| !(1..=100_000).contains(v))
            || !values.windows(2).all(|x| x[0] < x[1])
        {
            return Err(
                "menu must have up to six strictly increasing, positive basis-point sizes".into(),
            );
        }
        Ok(values)
    };
    let rules = |a: &str, b: &str| -> Result<Rules, String> {
        Ok(Rules {
            pot,
            stacks: [stack; 2],
            minimum: min,
            raise_cap: 0,
            bets: [menus(a)?, menus(b)?],
            raises: [vec![], vec![]],
        })
    };
    let widths = [parse(oop)?, parse(ip)?];
    if widths.iter().any(|w| !(1..=1176).contains(w)) {
        return Err(
            "range width must be 1–1176 flop-compatible positive combinations per seat".into(),
        );
    }
    let tree = FlopTree::build_resident(
        [card(a)?, card(b)?, card(c)?],
        &rules(flop_o, flop_i)?,
        &rules(turn_o, turn_i)?,
        &rules(river_o, river_i)?,
        100_000_000,
        ResidentRaisePolicy::new(parse(raise)?)?,
    )?;
    let plan = tree.resident_state_plan(widths)?;
    writeln!(
        out,
        r#"{{"protocol":"riverline-resident-state-plan/1","sourceCommit":"{}","publicNodes":{},"cellsByStreetAndSeat":[[{},{}],[{},{}],[{},{}]],"fp32TableBytes":{},"gpuAdmission":"not-evaluated"}}"#,
        commit, plan.public_nodes,
        plan.cells[0][0], plan.cells[0][1], plan.cells[1][0], plan.cells[1][1],
        plan.cells[2][0], plan.cells[2][1], plan.fp32_table_bytes,
    ).map_err(|e| e.to_string())
}
