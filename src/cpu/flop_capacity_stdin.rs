//! Guarded, read-only capacity census from an exact bounded stdin frame.
#[path = "postflop_args.rs"]
pub(crate) mod postflop_args;
use riverline_river_cpu::{
    cards::card,
    flop_factored_train::{diagnose_compact_capacity, diagnose_factored_capacity},
    ir::three_street::FlopTree,
};
use std::io::{Read, Write};

const MAX_FRAME: usize = 256 * 1024;
type Ranges = [Vec<([u8; 2], f64)>; 2];

pub(crate) fn fields(input: impl Read) -> Result<[String; 9], String> {
    let mut bytes = Vec::new();
    input
        .take((MAX_FRAME + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| "capacity stdin read failed")?;
    if bytes.len() > MAX_FRAME
        || !bytes.ends_with(b"\n")
        || !bytes
            .iter()
            .all(|c| *c == b'\n' || (b'!'..=b'~').contains(c))
    {
        return Err("invalid capacity frame size or encoding".into());
    }
    let frame = std::str::from_utf8(&bytes).map_err(|_| "invalid capacity frame")?;
    let mut lines = frame.lines();
    if lines.next() != Some("riverline-flop-capacity/1") {
        return Err("invalid capacity frame header".into());
    }
    let fields: Vec<_> = lines.map(str::to_owned).collect();
    if fields
        .iter()
        .enumerate()
        .any(|(i, s)| s.is_empty() || s.len() > if [4, 5].contains(&i) { 96 * 1024 } else { 4096 })
    {
        return Err("invalid capacity field count or length".into());
    }
    fields
        .try_into()
        .map_err(|_| "invalid capacity field count or length".into())
}

pub(crate) fn run(input: impl Read, out: &mut impl Write) -> Result<(), String> {
    census(input, out, false)
}

pub(crate) fn wide_progress(
    input: impl Read,
    out: &mut impl Write,
    log: &mut impl Write,
    cap: usize,
    rounds: usize,
) -> Result<(), String> {
    if !(2..=12).contains(&rounds) {
        return Err("wide progress round ceiling exceeded".into());
    }
    let fields = fields(input)?;
    let (model, ranges) = review_input(&fields)?;
    let census = diagnose_compact_capacity(&model, [&ranges[0], &ranges[1]])?.totals;
    let banks = census
        .live_action_slots
        .checked_mul(24)
        .ok_or("wide bank sizing overflow")?;
    if census.live_action_slots > 55_000_000 || banks.saturating_add(256 * 1024 * 1024) > cap {
        return Err("wide progress memory admission exceeded".into());
    }
    let start = std::time::Instant::now();
    let mut s = riverline_river_cpu::flop_factored_train::FactoredFlopTrainer::new_wide_progress(
        &model,
        [&ranges[0], &ranges[1]],
    )?;
    let prepare = start.elapsed();
    writeln!(
        log,
        "wide-progress-prepare/1\tnodes={}\tpacked_bytes={}\tprepare_ms={}",
        census.public_nodes,
        banks,
        prepare.as_millis()
    )
    .map_err(|e| e.to_string())?;
    log.flush().map_err(|e| e.to_string())?;
    let start = std::time::Instant::now();
    let p = s.advance_wide_progress(rounds)?;
    let elapsed = start.elapsed();
    writeln!(
        log,
        "wide-progress-rounds/1\trounds={}\ttrain_ms={}",
        s.rounds(),
        elapsed.as_millis()
    )
    .map_err(|e| e.to_string())?;
    log.flush().map_err(|e| e.to_string())?;
    let start = std::time::Instant::now();
    let audit = s.audit_wide_progress()?;
    writeln!(out,"flop-wide-progress/1\tnodes={}\toop={}\tip={}\trounds={}\ttrain_ms={}\tmix_ms={}\tcfv_ms={}\taverage_ms={}\taudit_ms={}\tev_oop_cbb={}\tev_ip_cbb={}\tbr_oop_cbb={}\tbr_ip_cbb={}\thalf_nashconv_cbb={}",
       census.public_nodes,ranges[0].len(),ranges[1].len(),s.rounds(),elapsed.as_millis(),p.mix.as_millis(),p.cfv_and_regret.as_millis(),
       p.average.as_millis(),start.elapsed().as_millis(),audit.ev[0],audit.ev[1],audit.best_response[0],audit.best_response[1],
       audit.half_nashconv).map_err(|e|e.to_string())
}

pub(crate) fn uniform(input: impl Read, out: &mut impl Write) -> Result<(), String> {
    let fields = fields(input)?;
    let (model, ranges) = review_input(&fields)?;
    let v = riverline_river_cpu::frozen_flop::audit_uniform_flop_review(
        &model,
        [&ranges[0], &ranges[1]],
    )?;
    writeln!(out,"flop-uniform-review/1\tnodes={}\toop={}\tip={}\tev_oop_cbb={}\tev_ip_cbb={}\tbr_oop_cbb={}\tbr_ip_cbb={}\thalf_nashconv_cbb={}",
        model.expanded_nodes,ranges[0].len(),ranges[1].len(),v.ev[0],v.ev[1],v.best_response[0],
        v.best_response[1],v.half_nashconv).map_err(|e|e.to_string())
}

fn review_input(fields: &[String; 9]) -> Result<(FlopTree, Ranges), String> {
    build_input(
        fields,
        200_000,
        "invalid uniform review amount",
        "invalid uniform review range width",
    )
}

pub(crate) fn build_input(
    [board, pot, stack, minimum, oop, ip, flop, turn, river]: &[String; 9],
    node_limit: usize,
    amount_error: &str,
    range_error: &str,
) -> Result<(FlopTree, Ranges), String> {
    let ids: [u8; 3] = board
        .split(',')
        .map(card)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "expected three board cards")?;
    let parse = |s: &str| {
        s.parse::<u32>()
            .ok()
            .filter(|n| *n <= 1_000_000)
            .ok_or(amount_error)
    };
    let (pot, stack, minimum) = (parse(pot)?, parse(stack)?, parse(minimum)?);
    let ranges = [postflop_args::range(oop)?, postflop_args::range(ip)?];
    if ranges.iter().any(|r| r.len() > 1326) {
        return Err(range_error.into());
    }
    let rules = |s| postflop_args::street(s, pot, stack, minimum);
    let model = FlopTree::build(
        ids,
        &rules(flop)?,
        &rules(turn)?,
        &rules(river)?,
        node_limit,
    )?;
    Ok((model, ranges))
}

pub(crate) fn compact(input: impl Read, out: &mut impl Write) -> Result<(), String> {
    census(input, out, true)
}

fn census(input: impl Read, out: &mut impl Write, compact: bool) -> Result<(), String> {
    let fields = fields(input)?;
    let (tree, ranges) = build_input(
        &fields,
        if compact { 100_000_000 } else { 250_000 },
        "invalid capacity amount",
        "capacity range exceeds physical combo count",
    )?;
    let tiles = compact
        .then(|| diagnose_compact_capacity(&tree, [&ranges[0], &ranges[1]]))
        .transpose()?;
    let materialized;
    let d = if let Some(c) = &tiles {
        &c.totals
    } else {
        materialized = diagnose_factored_capacity(&tree, [&ranges[0], &ranges[1]])?;
        &materialized
    };
    write!(out, "flop-capacity/1\toop={}\tip={}\tnodes={}\tforced={}\thand_slots={}\tdense_actions={}\tlive_actions={}",
        ranges[0].len(),ranges[1].len(),d.public_nodes,d.forced_decisions,d.all_node_hand_slots,
        d.dense_action_slots,d.live_action_slots).map_err(|e|e.to_string())?;
    if let Some(t) = tiles {
        write!(out, "\tflop_live_actions={}\tpeak_turn_local_live_actions={}\tpeak_turn_subtree_live_actions={}\tpeak_river_tile_live_actions={}",
            t.flop_live_actions, t.peak_turn_local_live_actions, t.peak_turn_subtree_live_actions,
            t.peak_river_tile_live_actions).map_err(|e|e.to_string())?;
    }
    writeln!(out).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uniform_review_matches_small_independent_deal_audit_and_emits_no_policy() {
        use riverline_river_cpu::flop_policy::evaluate_flop;
        let board = ["2c", "3d", "7h"].map(|s| card(s).unwrap());
        let r = postflop_args::street("0/10000/-/-/-", 200, 70, 10).unwrap();
        let model = FlopTree::build(board, &r, &r, &r, 250_000).unwrap();
        let ranges = [
            postflop_args::range("AcAd:1").unwrap(),
            postflop_args::range("KcKd:1").unwrap(),
        ];
        let want = evaluate_flop(
            &model,
            [&ranges[0], &ranges[1]],
            &|_, _, _, a| vec![1. / a.len() as f64; a.len()],
            1_000_000,
        )
        .unwrap();
        let mut out = Vec::new();
        uniform(VALID.as_bytes(), &mut out).unwrap();
        let uses = std::str::from_utf8(&out).unwrap().trim();
        assert!(uses.starts_with("flop-uniform-review/1\tnodes=19165\t"));
        let quality = uses.rsplit('=').next().unwrap().parse::<f64>().unwrap();
        assert!((quality - want.half_nashconv).abs() < 1e-9);
    }
    #[test]
    fn wide_progress_rejects_memory_before_training_and_reports_no_solution() {
        let mut out = Vec::new();
        let mut log = Vec::new();
        let bad = wide_progress(VALID.as_bytes(), &mut out, &mut log, 64 * 1024 * 1024, 2);
        assert!(bad.unwrap_err().contains("memory admission"));
        assert!(out.is_empty() && log.is_empty());
        assert!(
            wide_progress(VALID.as_bytes(), &mut out, &mut log, 512 * 1024 * 1024, 13)
                .unwrap_err()
                .contains("round ceiling")
        );
        wide_progress(VALID.as_bytes(), &mut out, &mut log, 512 * 1024 * 1024, 2).unwrap();
        let line = std::str::from_utf8(&out).unwrap().trim();
        assert!(line.starts_with("flop-wide-progress/1\tnodes=19165\toop=1\tip=1\trounds=2\t"));
        assert_eq!(line.lines().count(), 1);
        assert!(std::str::from_utf8(&log)
            .unwrap()
            .contains("wide-progress-rounds/1"));
    }
    const VALID: &str = "riverline-flop-capacity/1\n2c,3d,7h\n200\n70\n10\nAcAd:1\nKcKd:1\n0/10000/-/-/-\n0/10000/-/-/-\n0/10000/-/-/-\n";
    #[test]
    fn validates_framing_and_rejects_duplicate_hands_without_output() {
        let mut out = Vec::new();
        run(VALID.as_bytes(), &mut out).unwrap();
        assert!(std::str::from_utf8(&out)
            .unwrap()
            .starts_with("flop-capacity/1\toop=1\tip=1\tnodes=19165\t"));
        for bad in [
            VALID.to_owned() + "\n",
            VALID.trim_end().to_owned(),
            VALID.replace("AcAd:1", "AcAd:1,AdAc:1"),
            VALID.replace("KcKd:1", "2cKd:1"),
            "x".repeat(MAX_FRAME + 1),
        ] {
            out.clear();
            assert!(run(bad.as_bytes(), &mut out).is_err());
            assert!(out.is_empty());
        }
    }
}
