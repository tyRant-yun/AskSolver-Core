use riverline_river_cpu::{
    cards::{card, combo},
    ir::{three_street::FlopTree, Action, Rules},
};
fn c(s: &str) -> u8 {
    card(s).unwrap()
}
fn base(bet: u32) -> Rules {
    Rules {
        pot: 200,
        stacks: [300; 2],
        minimum: 10,
        raise_cap: 0,
        bets: [if bet > 0 { vec![bet] } else { vec![] }, vec![]],
        raises: [vec![], vec![]],
    }
}
#[test]
fn exact_flop_chance_and_continuations() {
    let x = FlopTree::build(
        [c("2c"), c("3d"), c("7h")],
        &base(5000),
        &base(3300),
        &base(0),
        100_000,
    )
    .unwrap();
    let bet = x.flop.nodes()[0]
        .edges
        .iter()
        .find(|e| e.0 == Action::Bet(100))
        .unwrap()
        .1;
    let fold = x.flop.nodes()[bet]
        .edges
        .iter()
        .find(|e| e.0 == Action::Fold)
        .unwrap()
        .1;
    let call = x.flop.nodes()[bet]
        .edges
        .iter()
        .find(|e| e.0 == Action::Call)
        .unwrap()
        .1;
    assert!(x.turn_edge(fold, c("9s")).is_none());
    assert!(x.turn_edge(call, c("2c")).is_none());
    assert_eq!(x.turn_edge(call, c("9s")).unwrap().matched_flop, 100);
    assert!(x.turn_tree(call, c("9s")).unwrap().unwrap().turn.nodes()[0]
        .edges
        .iter()
        .any(|e| e.0 == Action::Bet(132)));
    let a = combo("AcAd").unwrap();
    let b = combo("KcKd").unwrap();
    let public: Vec<_> = (0..52)
        .filter(|&i| x.turn_edge(call, i).is_some())
        .collect();
    assert_eq!(public.len(), 49);
    let total: f64 = public
        .iter()
        .map(|&turn| x.turn_probability(turn, a, b).unwrap())
        .sum();
    assert!((1. - total).abs() < 1e-14);
    assert_eq!(
        public
            .iter()
            .filter(|&&turn| x.turn_probability(turn, a, b).unwrap() > 0.)
            .count(),
        45
    );
    assert!(x.turn_probability(c("9s"), a, a).is_err());
    assert!(FlopTree::build(
        [c("2c"), c("3d"), c("7h")],
        &base(5000),
        &base(3300),
        &base(0),
        x.expanded_nodes - 1
    )
    .is_err());
}
#[test]
fn flop_all_in_counts_public_runouts_without_betting() {
    let x = FlopTree::build(
        [c("2c"), c("3d"), c("7h")],
        &base(15000),
        &base(0),
        &base(0),
        20_000,
    )
    .unwrap();
    let bet = x.flop.nodes()[0]
        .edges
        .iter()
        .find(|e| e.0 == Action::Bet(300))
        .unwrap()
        .1;
    let call = x.flop.nodes()[bet]
        .edges
        .iter()
        .find(|e| e.0 == Action::Call)
        .unwrap()
        .1;
    assert!(x.turn_edge(call, c("9s")).unwrap().all_in);
    assert!(x.turn_tree(call, c("9s")).unwrap().is_none());
    assert!(x.expanded_nodes >= 49 * 49);
}

#[test]
fn weighted_flop_checkdown_matches_independent_fraction_oracle() {
    use riverline_river_cpu::flop::checkdown;
    let board = [c("2c"), c("3d"), c("7h")];
    let a = [(combo("AcAd").unwrap(), 1.), (combo("QcQd").unwrap(), 0.5)];
    let b = [(combo("KcKd").unwrap(), 1.), (combo("AcKs").unwrap(), 0.25)];
    assert!(checkdown(board, [&a, &b], 200, 7919).is_err());
    let got = checkdown(board, [&a, &b], 200, 7920).unwrap();
    assert_eq!(got.ordered_runouts, 3 * 45 * 44);
    assert!((got.ev_oop_cbb - 4200. / 143.).abs() < 1e-10);
    let swapped = checkdown(board, [&b, &a], 200, 7920).unwrap();
    assert!((got.equity_oop + swapped.equity_oop - 1.).abs() < 1e-12);
    assert!(checkdown(board, [&a[0..1], &a[0..1]], 200, 1980).is_err());
}
