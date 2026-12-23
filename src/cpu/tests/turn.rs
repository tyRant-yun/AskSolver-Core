use riverline_river_cpu::{
    cards::{card, combo},
    turn::checkdown,
};

fn eq(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-13, "{a} != {b}");
}
fn board() -> [u8; 4] {
    ["2c", "3d", "7h", "9s"].map(|c| card(c).unwrap())
}

#[test]
fn two_outs_and_all_candidate_cards() {
    let a = [(combo("AcAd").unwrap(), 1.)];
    let k = [(combo("KcKd").unwrap(), 1.)];
    let got = checkdown(board(), [&a, &k]).unwrap();
    assert_eq!(got.rivers.len(), 48);
    assert_eq!(got.rivers.iter().filter(|r| r.probability > 0.).count(), 44);
    for r in got.rivers {
        let blocked = a[0].0.contains(&r.card) || k[0].0.contains(&r.card);
        eq(r.probability, if blocked { 0. } else { 1. / 44. });
        if blocked {
            assert_eq!(r.oop_equity, None);
        }
    }
    eq(got.oop_equity, 42. / 44.);
    eq(100. * (2. * got.oop_equity - 1.), 100. * (42. - 2.) / 44.);
}

#[test]
fn action_reach_is_weighted_after_removing_private_collisions() {
    let a = [(combo("AcAd").unwrap(), 1.), (combo("QcQd").unwrap(), 2.)];
    let k = [(combo("KcKd").unwrap(), 1.), (combo("AcKs").unwrap(), 0.5)];
    let got = checkdown(board(), [&a, &k]).unwrap();
    let prob = |name| {
        got.rivers
            .iter()
            .find(|r| r.card == card(name).unwrap())
            .unwrap()
            .probability
    };
    // Legal deal weights: AA/KK=1, QQ/KK=2, QQ/AK=1; AA/AK=0.
    // River Ac leaves only QQ/KK; Kc leaves only QQ/AK.
    eq(prob("Ac"), 2. / 176.);
    eq(prob("Kc"), 1. / 176.);
    eq(prob("5s"), 4. / 176.);
    // The independent five-card exhaustive oracle gives -50/11 centibb.
    eq(100. * (2. * got.oop_equity - 1.), -50. / 11.);
    eq(got.rivers.iter().map(|r| r.probability).sum(), 1.);
    eq(
        got.rivers
            .iter()
            .filter_map(|r| r.oop_equity.map(|e| e * r.probability))
            .sum(),
        got.oop_equity,
    );
    let scaled = a.map(|(h, w)| (h, 7. * w));
    let again = checkdown(board(), [&scaled, &k]).unwrap();
    eq(again.oop_equity, got.oop_equity);
    for (x, y) in again.rivers.iter().zip(&got.rivers) {
        eq(x.probability, y.probability);
    }
}

#[test]
fn rejects_invalid_or_empty_joint_ranges() {
    let a = [(combo("AcAd").unwrap(), 1.)];
    let b = [(combo("AcKs").unwrap(), 1.)];
    assert!(checkdown(board(), [&a, &b]).is_err());
    assert!(checkdown([0, 0, 1, 2], [&a, &b]).is_err());
    assert!(checkdown(board(), [&a, &[([53, 54], 1.)]]).is_err());
    assert!(checkdown(board(), [&a, &[(combo("KcKd").unwrap(), f64::NAN)]]).is_err());
}

#[test]
fn focused_discounted_turn_trial_preserves_policy_value_and_best_responses() {
    use riverline_river_cpu::{
        cards::{card, combo},
        flop_factored_train::FactoredFlopTrainer,
        ir::{two_street::TurnTree, Rules},
    };
    let r = Rules {
        pot: 400,
        stacks: [600, 600],
        minimum: 1,
        raise_cap: 1,
        bets: [vec![3300, 7500], vec![5000]],
        raises: [vec![5000], vec![5000]],
    };
    let model = TurnTree::build(
        ["2c", "3d", "7h", "9s"].map(|c| card(c).unwrap()),
        &r,
        &r,
        20000,
    )
    .unwrap();
    let hands = [
        [(combo("AcAd").unwrap(), 1.), (combo("QdTs").unwrap(), 0.5)],
        [(combo("KcKd").unwrap(), 1.), (combo("AcKs").unwrap(), 0.6)],
    ];
    let mut both =
        FactoredFlopTrainer::new_turn_trial(&model, [&hands[0], &hands[1]], 256 * 1024 * 1024)
            .unwrap();
    let mut active =
        FactoredFlopTrainer::new_turn_trial(&model, [&hands[0], &hands[1]], 256 * 1024 * 1024)
            .unwrap();
    for k in [1, 1, 18, 20] {
        both.advance_turn_dcfr_trial(k).unwrap();
        active.advance_turn_dcfr_focus_trial(k).unwrap();
        let a = both.audit_wide_progress().unwrap();
        let b = active.audit_wide_progress().unwrap();
        for (x, y) in
            a.ev.iter()
                .chain(&a.best_response)
                .zip(b.ev.iter().chain(&b.best_response))
        {
            assert!((x - y).abs() < 1e-9, "{x} vs {y}");
        }
        let mut row_a = vec![];
        let mut row_b = vec![];
        assert!(both.write_turn_trial(&model, 100000., &mut row_a).unwrap());
        assert!(active
            .write_turn_trial(&model, 100000., &mut row_b)
            .unwrap());
        assert_eq!(row_a, row_b);
    }
}
