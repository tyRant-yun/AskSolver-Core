use riverline_river_cpu::{
    cards::combo,
    ir::{Action::*, Rules, Tree},
    Solver,
};
fn rules() -> Rules {
    Rules {
        pot: 100,
        stacks: [180, 250],
        minimum: 10,
        raise_cap: 1,
        bets: [vec![5000, 10000], vec![5000, 10000]],
        raises: [vec![2500, 10000], vec![2500, 10000]],
    }
}
fn game(r: Rules) -> Solver {
    Solver::new(
        Tree::build(&r).unwrap(),
        [0, 5, 10, 19, 28],
        [
            vec![(combo("AcAd").unwrap(), 1.), (combo("7c8c").unwrap(), 1.)],
            vec![(combo("KcKd").unwrap(), 1.)],
        ],
    )
    .unwrap()
}
#[test]
fn public_actions() {
    let tree = Tree::build(&rules()).unwrap();
    let nodes = tree.nodes();
    let acts = |i: usize| nodes[i].edges.iter().map(|x| x.0).collect::<Vec<_>>();
    for id in [0, nodes[0].edges[0].1] {
        assert_eq!(acts(id), [Check, Bet(50), Bet(100)]);
        let b = nodes[id].edges[1].1;
        assert_eq!(acts(b), [Fold, Call, Raise(100), Raise(180)]);
        assert_eq!(acts(nodes[b].edges[2].1), [Fold, Call]);
    }
}
#[test]
fn closed_form_half_street() {
    let mut r = rules();
    r.bets = [vec![10000], vec![]];
    r.raise_cap = 0;
    let mut s = game(r);
    s.train(12000);
    let v = s.values(false);
    assert!((v[0] - 25.).abs() < 0.25);
    assert!((v[0] + v[1]).abs() < 1e-10);
    assert!(s.exploitability() < 0.50);
    let q = s.query(&[Bet(100)], combo("KcKd").unwrap()).unwrap();
    assert!((q.strategy[1] - 0.5).abs() < 0.025);
    assert!((q.action_ev.unwrap()[0] + 50.).abs() < 1e-10);
}
#[test]
fn blockers_and_ties() {
    let r = rules();
    let board = [32, 36, 40, 44, 48];
    let a = combo("2d3d").unwrap();
    let b = combo("2d4d").unwrap();
    let c = combo("5d6d").unwrap();
    let s = Solver::new(
        Tree::build(&r).unwrap(),
        board,
        [vec![(a, 2.), (c, 1.)], vec![(b, 1.), (c, 2.)]],
    )
    .unwrap();
    let q = s.query(&[], a).unwrap();
    assert!((q.combo_path_mass - 0.8).abs() < 1e-12);
    assert!(Solver::new(
        Tree::build(&r).unwrap(),
        board,
        [vec![(a, 1.)], vec![(b, 1.)]]
    )
    .is_err());
    let mut r = rules();
    r.bets = [vec![], vec![]];
    let s = Solver::new(
        Tree::build(&r).unwrap(),
        board,
        [vec![(a, 1.)], vec![(c, 1.)]],
    )
    .unwrap();
    assert_eq!(s.values(false), [0., 0.]);
}

#[test]
fn uniform_profile_short_stack_and_uncalled_return() {
    let mut r = rules();
    r.stacks = [250, 70];
    r.bets = [vec![5000], vec![]];
    let s = game(r);
    // OOP's strong hand always wins. IP folds, calls 50, or shoves to 70 equally.
    // Against the shove OOP folds (-100) or calls (+120) equally.
    let q = s.query(&[], combo("AcAd").unwrap()).unwrap();
    assert_eq!(q.actions, [Check, Bet(50)]);
    let ev = q.action_ev.unwrap();
    assert!((ev[0] - 50.).abs() < 1e-10);
    assert!((ev[1] - (50. + 100. + 10.) / 3.).abs() < 1e-10);
    let facing = s
        .query(&[Bet(50), Raise(70)], combo("AcAd").unwrap())
        .unwrap();
    assert_eq!(facing.actions, [Fold, Call]);
    let ev = facing.action_ev.unwrap();
    assert!((ev[0] + 100.).abs() < 1e-10 && (ev[1] - 120.).abs() < 1e-10);
    assert!((facing.node_path_mass - 1. / 6.).abs() < 1e-12);
    assert!(s.query(&[Bet(51)], combo("KcKd").unwrap()).is_err());
}

#[test]
fn raise_to_multiples_and_depth_scoped_jam_are_exact() {
    use riverline_river_cpu::ir::{encode_raise_size, RaiseSize::*};
    let mut rules = rules();
    rules.stacks = [1000, 1000];
    rules.pot = 200;
    rules.raise_cap = 3;
    rules.bets = [vec![5000], vec![]];
    rules.raises = [
        vec![encode_raise_size(Multiple(22_000), 2).unwrap()],
        vec![
            encode_raise_size(Multiple(25_000), 1).unwrap(),
            encode_raise_size(AllIn, 3).unwrap(),
        ],
    ];
    let tree = Tree::build(&rules).unwrap();
    let node = tree.nodes();
    let child = |i: usize, a| node[i].edges.iter().find(|(act, _)| *act == a).unwrap().1;
    let actions = |i: usize| node[i].edges.iter().map(|(a, _)| *a).collect::<Vec<_>>();
    let open = child(0, Bet(100));
    assert_eq!(actions(open), [Fold, Call, Raise(250)]);
    let first = child(open, Raise(250));
    assert_eq!(actions(first), [Fold, Call, Raise(550)]);
    let next = child(first, Raise(550));
    assert_eq!(actions(next), [Fold, Call, Raise(1000)]);
    let jam = child(next, Raise(1000));
    assert_eq!(actions(jam), [Fold, Call]);
}

#[test]
fn factored_alternating_train_matches_pair_reference_with_weighted_blockers() {
    let mut scalar = game(rules());
    let mut factored = game(rules());
    for batch in [1, 1, 18, 20] {
        scalar.train_plus(batch);
        factored.train_plus_factored(batch).unwrap();
        for is_br in [false, true] {
            let x = scalar.values(is_br);
            let y = factored.values(is_br);
            for p in 0..2 {
                assert!((x[p] - y[p]).abs() < 1e-9, "{x:?} vs {y:?}");
            }
        }
        let scalar = scalar.query(&[], combo("AcAd").unwrap()).unwrap();
        let factored = factored.query(&[], combo("AcAd").unwrap()).unwrap();
        for (a, b) in scalar.strategy.iter().zip(factored.strategy) {
            assert!((a - b).abs() < 1e-10);
        }
    }
}
