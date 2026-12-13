use riverline_river_cpu::{
    cards::card,
    ir::{three_street::FlopTree, Action, Kind, ResidentRaisePolicy, Rules, Tree},
};

fn rules(pot: u32, stack: u32, oop: &[u32], ip: &[u32]) -> Rules {
    Rules {
        pot,
        stacks: [stack; 2],
        minimum: 100,
        raise_cap: 0,
        bets: [oop.to_vec(), ip.to_vec()],
        raises: [vec![], vec![]],
    }
}

fn edges(tree: &Tree, node: usize) -> Vec<Action> {
    tree.nodes()[node].edges.iter().map(|(a, _)| *a).collect()
}

fn step(tree: &Tree, node: usize, action: Action) -> usize {
    tree.nodes()[node]
        .edges
        .iter()
        .find(|(a, _)| *a == action)
        .unwrap()
        .1
}

const F: &[u32] = &[3_300, 7_500];
const T: &[u32] = &[5_000, 7_500];
const A: &[u32] = &[3_300, 10_000];
const B: &[u32] = &[3_300, 12_000];
const S: &[u32] = &[7_500, 10_000];
const U: &[u32] = &[3_300, 7_500, 10_000, 12_000];

#[test]
fn exact_raise_to_matched_spr_and_no_ordinary_reraise() {
    let r = rules(2_000, 9_000, F, F);
    let tree = Tree::build_resident(&r, ResidentRaisePolicy::SIXTY).unwrap();
    assert_eq!(
        edges(&tree, 0),
        vec![Action::Check, Action::Bet(660), Action::Bet(1500)]
    );
    let bet = step(&tree, 0, Action::Bet(660));
    assert_eq!(
        edges(&tree, bet),
        vec![Action::Fold, Action::Call, Action::Raise(2652)]
    );
    let raise = step(&tree, bet, Action::Raise(2652));
    assert_eq!(
        edges(&tree, raise),
        vec![Action::Fold, Action::Call, Action::Raise(9000)]
    );
    assert_eq!(
        edges(&tree, step(&tree, raise, Action::Raise(9000))),
        vec![Action::Fold, Action::Call]
    );
    let large = step(&tree, 0, Action::Bet(1500));
    assert_eq!(
        edges(&tree, large),
        vec![
            Action::Fold,
            Action::Call,
            Action::Raise(4500),
            Action::Raise(9000)
        ]
    );

    let legacy = Tree::build(&r).unwrap();
    assert_eq!(
        edges(&legacy, step(&legacy, 0, Action::Bet(660))),
        vec![Action::Fold, Action::Call]
    );

    let deeper =
        Tree::build_resident(&rules(1_000, 9_500, F, F), ResidentRaisePolicy::SIXTY).unwrap();
    let small = step(&deeper, 0, Action::Bet(330));
    let raised = step(&deeper, small, Action::Raise(1326));
    assert_eq!(edges(&deeper, raised), vec![Action::Fold, Action::Call]);
}

#[test]
fn inclusive_spr_cutoff_caps_dedupe_and_configurable_raise() {
    let at = Tree::build_resident(&rules(5000, 7500, F, F), ResidentRaisePolicy::SIXTY).unwrap();
    assert_eq!(
        edges(&at, 0),
        vec![
            Action::Check,
            Action::Bet(1650),
            Action::Bet(3750),
            Action::Bet(7500)
        ]
    );
    let over = Tree::build_resident(&rules(4998, 7501, F, F), ResidentRaisePolicy::SIXTY).unwrap();
    assert_eq!(
        edges(&over, 0),
        vec![Action::Check, Action::Bet(1649), Action::Bet(3749)]
    );
    let short =
        Tree::build_resident(&rules(15000, 2500, F, F), ResidentRaisePolicy::SIXTY).unwrap();
    assert_eq!(edges(&short, 0), vec![Action::Check, Action::Bet(2500)]);
    let custom = Tree::build_resident(
        &rules(2000, 9000, F, F),
        ResidentRaisePolicy::new(5_000).unwrap(),
    )
    .unwrap();
    assert_eq!(
        edges(&custom, step(&custom, 0, Action::Bet(660))),
        vec![Action::Fold, Action::Call, Action::Raise(2320)]
    );
    assert!(ResidentRaisePolicy::new(0).is_err());
}

#[test]
fn all_resident_research_topologies_match_and_keep_seat_menus() {
    let board = ["8h", "7d", "2c"].map(|s| card(s).unwrap());
    let flop = rules(2000, 9000, F, F);
    let turn = rules(2000, 9000, T, T);
    for (bb, sb, expected) in [
        (F, F, 2_679_708),
        (A, A, 2_566_812),
        (B, B, 2_453_916),
        (U, U, 3_357_084),
        (F, U, 3_018_396),
        (U, F, 3_018_396),
        (A, U, 2_961_948),
        (U, A, 2_961_948),
        (B, U, 2_905_500),
        (U, B, 2_905_500),
        (U, S, 2_686_764),
        (F, S, 2_348_076),
    ] {
        let river = rules(2000, 9000, bb, sb);
        let tree = FlopTree::build_resident(
            board,
            &flop,
            &turn,
            &river,
            expected + 49,
            ResidentRaisePolicy::SIXTY,
        )
        .unwrap();
        assert_eq!(tree.expanded_nodes, expected, "BB={bb:?}, SB={sb:?}");

        if bb == F && sb == S {
            let flop_ip = step(&tree.flop, 0, Action::Check);
            let flop_xx = step(&tree.flop, flop_ip, Action::Check);
            let qh = card("Qh").unwrap();
            let t = tree.turn_tree(flop_xx, qh).unwrap().unwrap();
            assert!(matches!(t.turn.nodes()[0].kind, Kind::Decision(0)));
            assert_eq!(
                edges(&t.turn, 0),
                vec![Action::Check, Action::Bet(1000), Action::Bet(1500)]
            );
            let turn_ip = step(&t.turn, 0, Action::Check);
            let turn_xx = step(&t.turn, turn_ip, Action::Check);
            assert!(t.river_edge(turn_xx, qh).is_none());
            let rv = t
                .river_edge(turn_xx, card("Jc").unwrap())
                .unwrap()
                .betting
                .unwrap();
            assert!(matches!(rv.nodes()[0].kind, Kind::Decision(0)));
            assert_eq!(
                edges(rv, 0),
                vec![Action::Check, Action::Bet(660), Action::Bet(1500)]
            );
            let river_ip = step(rv, 0, Action::Check);
            assert!(matches!(rv.nodes()[river_ip].kind, Kind::Decision(1)));
            assert_eq!(
                edges(rv, river_ip),
                vec![Action::Check, Action::Bet(1500), Action::Bet(2000)]
            );
        }
    }
}

#[test]
fn resident_state_plan_matches_measured_compact_layout() {
    let board = ["8h", "7d", "2c"].map(|s| card(s).unwrap());
    let tree = FlopTree::build_resident(
        board,
        &rules(2000, 9000, F, F),
        &rules(2000, 9000, T, T),
        &rules(2000, 9000, F, S),
        2_348_100,
        ResidentRaisePolicy::SIXTY,
    )
    .unwrap();
    let p = tree.resident_state_plan([671, 451]).unwrap();
    assert_eq!(p.public_nodes, 2_348_076);
    assert_eq!(p.cells[0].iter().chain(&p.cells[1]).sum::<u64>(), 7_618_380);
    assert_eq!(p.cells[2].iter().sum::<u64>(), 1_075_588_514);
    assert_eq!(p.fp32_table_bytes, 8_665_655_152);
    assert!(tree.resident_state_plan([0, 451]).is_err());
    assert!(tree.resident_state_plan([671, 1_177]).is_err());
}
