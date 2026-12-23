use riverline_river_cpu::{
    cards::{card, combo, Combo},
    flop_factored_train::FactoredFlopTrainer,
    flop_train::FlopTrainer,
    ir::{three_street::FlopTree, Rules},
};

fn inputs(width: usize) -> (FlopTree, [Vec<(Combo, f64)>; 2]) {
    let board = ["2c", "3d", "7h"].map(|c| card(c).unwrap());
    let cfg = |size| Rules {
        pot: 200,
        stacks: [300; 2],
        minimum: 10,
        raise_cap: 0,
        bets: [vec![size], vec![]],
        raises: [vec![], vec![]],
    };
    let model = FlopTree::build(board, &cfg(5000), &cfg(2500), &cfg(2500), 100_000).unwrap();
    let r = [
        [
            ("AcAd", 1.),
            ("QcQd", 0.5),
            ("9c9d", 0.4),
            ("8h8s", 0.9),
            ("AhKh", 0.6),
            ("ThJh", 0.4),
            ("5c5d", 0.8),
            ("4h4s", 0.8),
        ],
        [
            ("KcKd", 1.),
            ("AcKs", 0.25),
            ("JcJd", 0.5),
            ("6h6s", 0.6),
            ("AsQs", 0.7),
            ("TcTd", 0.2),
            ("8c8d", 0.4),
            ("5h5s", 0.3),
        ],
    ]
    .map(|r| {
        r.into_iter()
            .take(width)
            .map(|(h, w)| (combo(h).unwrap(), w))
            .collect()
    });
    (model, r)
}

#[test]
fn independently_advance_scalar_and_factored_four_by_four() {
    let (model, r) = inputs(4);
    let mut fact = FactoredFlopTrainer::new(&model, [&r[0], &r[1]]).unwrap();
    let mut scalar = FlopTrainer::new(&model, [&r[0], &r[1]], 1_000_000).unwrap();
    for alternating in [false, true, false, true] {
        fact.advance(1, alternating).unwrap();
        if alternating {
            scalar.train_alternating_reference(1).unwrap();
        } else {
            scalar.train(1).unwrap();
        }
        let a = fact.audit().unwrap();
        let b = scalar.audit().unwrap();
        assert_eq!(fact.rounds(), scalar.rounds());
        for p in 0..2 {
            assert!(
                (a.ev[p] - b.ev[p]).abs() < 1e-8,
                "round {} EV",
                fact.rounds()
            );
            assert!(
                (a.best_response[p] - b.best_response[p]).abs() < 1e-8,
                "round {} BR",
                fact.rounds()
            );
        }
        assert!(
            (a.half_nashconv - b.half_nashconv).abs() < 1e-8,
            "round {} quality",
            fact.rounds()
        );
    }
}

#[test]
#[ignore = "bounded engineering run, exactly matched 8x8 fixture; not production admission"]
fn eight_by_eight_real_training_and_two_audits() {
    let (model, r) = inputs(8);
    assert_eq!(model.expanded_nodes, 57042);
    assert!(FlopTrainer::new(&model, [&r[0], &r[1]], 1_000_000).is_err());
    let mut t = FactoredFlopTrainer::new(&model, [&r[0], &r[1]]).unwrap();
    let mut hit = false;
    let wall = std::time::Instant::now();
    for _ in 0..20 {
        t.advance(20, true).unwrap();
        let a = t.audit().unwrap();
        println!(
            "round {} factored half NashConv {:.12} cbb; {:.2}s elapsed",
            t.rounds(),
            a.half_nashconv,
            wall.elapsed().as_secs_f64()
        );
        if a.half_nashconv <= 0.2 || t.rounds() == 400 {
            let b = t.pair_audit(4_000_000).unwrap();
            for p in 0..2 {
                assert!((a.ev[p] - b.ev[p]).abs() < 1e-8);
                assert!((a.best_response[p] - b.best_response[p]).abs() < 1e-8);
            }
            assert!((a.half_nashconv - b.half_nashconv).abs() < 1e-8);
            println!(
                "separate exact pair audit: {:.12} cbb, EV {:?}, BR {:?}",
                b.half_nashconv, b.ev, b.best_response
            );
            hit = b.half_nashconv <= 0.2;
            break;
        }
    }
    assert!(hit, "unmet 0.20 cbb quality cap");
}
