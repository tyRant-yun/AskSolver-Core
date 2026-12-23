//! Preregistered synthetic HU workloads for resource validation, not strategic range advice.
use riverline_river_cpu::{
    cards::card,
    ir::{three_street::FlopTree, Rules},
};

use riverline_river_cpu::cards;

#[path = "fixtures/hu_capacity.rs"]
mod wide_fixture;
use wide_fixture::synthetic_ranges;

#[test]
fn frozen_hu_capacity_fixtures_record_positive_support_without_pruning() {
    let board = ["8h", "7d", "2c"].map(|s| card(s).unwrap());
    let ranges = synthetic_ranges(board);
    let width = ranges.each_ref().map(Vec::len);
    assert!(width[0] > 300 && width[1] > 500);
    let deals = ranges[0]
        .iter()
        .flat_map(|(h, _)| {
            ranges[1]
                .iter()
                .filter(move |(v, _)| !v.iter().any(|c| h.contains(c)))
        })
        .count();
    let one = |size| Rules {
        pot: 500,
        stacks: [9750; 2],
        minimum: 100,
        raise_cap: 0,
        bets: [vec![size], vec![]],
        raises: [vec![], vec![]],
    };
    let basic = FlopTree::build(board, &one(3300), &one(7500), &one(7500), 250_000).unwrap();
    // Preserve all menus on both seats. If the bounded preflight refuses the task,
    // its outcome must not be re-described as a match on a reduced tree.
    let multi = Rules {
        pot: 500,
        stacks: [9750; 2],
        minimum: 100,
        raise_cap: 1,
        bets: [vec![3300, 5000, 7500, 10000], vec![3300, 5000, 7500, 10000]],
        raises: [vec![5000, 10000], vec![5000, 10000]],
    };
    let ceiling = FlopTree::build(board, &multi, &multi, &multi, 250_000);
    let bound = ceiling
        .err()
        .expect("rich topology should hit bounded preflight");
    assert!(bound.contains("budget"), "{bound}");
    println!("support {width:?}; compatible pairs {deals}; one-sided menu public nodes {}; rich menu: {bound}",basic.expanded_nodes);
    assert!(width.iter().sum::<usize>() * basic.expanded_nodes > 1_000_000);
    let diag = riverline_river_cpu::flop_factored_train::diagnose_factored_capacity(
        &basic,
        [&ranges[0], &ranges[1]],
    )
    .unwrap();
    assert_eq!(diag.public_nodes, 57_042);
    assert_eq!(diag.all_node_hand_slots, 69_020_820);
    assert_eq!(diag.forced_decisions, 9_507);
    assert!(
        diag.live_action_slots < diag.dense_action_slots && diag.live_action_slots > 10_000_000
    );
    println!("{diag:?}");
}
