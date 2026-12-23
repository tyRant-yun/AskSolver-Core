use riverline_river_cpu::cards::{card, combo};
use riverline_river_cpu::ir::two_street::TurnTree;
use riverline_river_cpu::ir::{Action, Kind, Rules, Tree};

fn board() -> [u8; 4] {
    ["2c", "3d", "7h", "9s"].map(|c| card(c).unwrap())
}
fn rules() -> Rules {
    Rules {
        pot: 100,
        stacks: [200, 300],
        minimum: 10,
        raise_cap: 1,
        bets: [vec![5000, 10000], vec![10000]],
        raises: [vec![10000], vec![10000]],
    }
}
fn child(tree: &Tree, n: usize, a: Action) -> usize {
    tree.nodes()[n]
        .edges
        .iter()
        .find(|(x, _)| *x == a)
        .unwrap()
        .1
}

#[test]
fn separate_street_menus_and_all_in_continuations() {
    let mut river_menu = rules();
    river_menu.bets[0] = vec![5000];
    let model = TurnTree::build(board(), &rules(), &river_menu, 20_000).unwrap();
    let river = card("5c").unwrap();
    let checkdown = child(
        &model.turn,
        child(&model.turn, 0, Action::Check),
        Action::Check,
    );
    let resume = model.river_edge(checkdown, river).unwrap().betting.unwrap();
    assert!(matches!(resume.nodes()[0].kind, Kind::Decision(0)));
    child(resume, 0, Action::Bet(50));
    assert_eq!(resume.nodes()[0].edges.len(), 2);
    let bet = child(&model.turn, 0, Action::Bet(50));
    assert!(model
        .river_edge(child(&model.turn, bet, Action::Fold), river)
        .is_none());
    let called = child(&model.turn, bet, Action::Call);
    let edge = model.river_edge(called, river).unwrap();
    assert_eq!(edge.matched_turn, 50);
    let resume = edge.betting.unwrap();
    child(resume, 0, Action::Bet(100));
    assert!(resume.nodes()[0]
        .edges
        .iter()
        .all(|(a, _)| *a != Action::Bet(200)));
    let raise = child(&model.turn, bet, Action::Raise(200));
    let allin = child(&model.turn, raise, Action::Call);
    assert_eq!(model.river_edge(allin, river).unwrap().matched_turn, 200);
    assert!(model.river_edge(allin, river).unwrap().betting.is_none());
}
#[test]
fn public_cards_are_separate_from_private_deal_chance() {
    let model = TurnTree::build(board(), &rules(), &rules(), 20_000).unwrap();
    let n = child(
        &model.turn,
        child(&model.turn, 0, Action::Check),
        Action::Check,
    );
    let a = combo("AcAd").unwrap();
    let b = combo("KcKd").unwrap();
    let outcomes: Vec<_> = (0..52)
        .filter_map(|i| model.river_edge(n, i))
        .map(|edge| model.probability(edge.card, a, b).unwrap())
        .collect();
    assert_eq!(outcomes.len(), 48);
    assert_eq!(outcomes.iter().filter(|p| **p > 0.).count(), 44);
    assert!((outcomes.iter().sum::<f64>() - 1.).abs() < 1e-14);
    assert!(model.probability(card("5c").unwrap(), a, a).is_err());
}
#[test]
fn expanded_budget_rejects_instead_of_changing_the_tree() {
    let baseline = TurnTree::build(board(), &rules(), &rules(), 20_000).unwrap();
    assert!(TurnTree::build(board(), &rules(), &rules(), baseline.expanded_nodes - 1).is_err());
    assert!(TurnTree::build(board(), &rules(), &rules(), baseline.expanded_nodes).is_ok());
    assert!(TurnTree::build([0; 4], &rules(), &rules(), 20_000).is_err());
}
