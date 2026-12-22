use super::*;
use crate::cards::{card, combo};
use crate::ir::Rules;
fn game(stack: u32) -> FlopTree {
    let menu = |bets| Rules {
        pot: 200,
        stacks: [stack; 2],
        minimum: 1,
        raise_cap: 1,
        bets,
        raises: [vec![5000], vec![5000]],
    };
    let flop = menu([vec![], vec![5000]]);
    let turn = menu([vec![3300], vec![]]);
    let river = menu([vec![5000], vec![7500]]);
    FlopTree::build(
        ["Jh", "9d", "2d"].map(|c| card(c).unwrap()),
        &flop,
        &turn,
        &river,
        8000000,
    )
    .unwrap()
}
fn hand(s: &str, w: f64) -> Hand {
    (combo(s).unwrap(), w)
}
fn fixture() -> [Vec<Hand>; 2] {
    [
        vec![hand("AdKc", 0.5), hand("AdKs", 0.5), hand("7h7d", 0.7)],
        vec![
            hand("AdKc", 0.3),
            hand("AdKs", 0.3),
            hand("AcQc", 0.9),
            hand("AsQs", 0.9),
            hand("9hTd", 1.),
        ],
    ]
}
fn run(model: &FlopTree, threads: usize, iso: bool, packed: bool) -> ([f64; 2], [f64; 2]) {
    let h = fixture();
    let l = Layout::build(model, h.each_ref().map(Vec::as_slice), threads, iso).unwrap();
    assert_eq!(l.deals(), if iso { (36, 1429) } else { (49, 2352) });
    let mut s = l.allocate(packed, 512 << 20).unwrap();
    for _ in 0..4 {
        s.step();
    }
    let (e, b) = s.evaluate();
    let (e64, b64) = s.audit_physical().unwrap();
    for p in 0..2 {
        assert!((e[p] - e64[p]).abs() < 0.002);
        assert!((b[p] - b64[p]).abs() < 0.002);
        assert!(b64[p] + 1e-8 >= e64[p]);
    }
    assert!((e64[0] + e64[1]).abs() < 1e-7);
    (e, b)
}
#[test]
fn full_chance_replay_and_parallel_reduction() {
    let m = game(380);
    let one = run(&m, 1, true, true);
    assert_eq!(one, run(&m, 4, true, true));
    let (a, b) = run(&m, 1, false, false);
    let (c, d) = run(&m, 3, true, false);
    for p in 0..2 {
        assert!((a[p] - c[p]).abs() < 0.01 && (b[p] - d[p]).abs() < 0.01);
    }
}
#[test]
fn asymmetric_weights_disable_swaps_and_admission_is_strict() {
    let m = game(100);
    let mut h = fixture();
    h[0][0].1 = 0.09;
    h[0][1].1 = 0.09000000000000001;
    assert_ne!(h[0][0].1, h[0][1].1);
    assert_eq!(h[0][0].1 / 0.7, h[0][1].1 / 0.7);
    let l = Layout::build(&m, h.each_ref().map(Vec::as_slice), 1, true).unwrap();
    assert_eq!(l.deals(), (49, 2352));
    let bytes = l.bytes(true);
    assert!(l.bytes(false) > bytes);
    assert!(l.allocate(true, bytes - 1).is_err());
    assert!(Layout::build(&m, [&h[0], &h[1]], 0, true).is_err());
    h[1].push(hand("JhTs", 0.7));
    assert!(Layout::build(&m, [&h[0], &h[1]], 1, true).is_err());
}
#[test]
fn all_in_chance_and_empty_board_local_ranges() {
    let m = game(30);
    let a = [hand("AsAd", 0.2)];
    let b = [hand("AcQh", 0.3)];
    let mut s = Layout::build(&m, [&a, &b], 2, true)
        .unwrap()
        .allocate(true, 512 << 20)
        .unwrap();
    s.step();
    let (eval, best) = s.evaluate();
    let (ref_eval, ref_best) = s.audit_physical().unwrap();
    for i in 0..2 {
        assert!((eval[i] - ref_eval[i]).abs() < 0.001 && (best[i] - ref_best[i]).abs() < 0.001);
    }
}
#[test]
fn compressed_extrema_zero_and_signs() {
    let mut buffer = [0u16; 5];
    let r = [-100., -0.25, 0., 0.75, 100.];
    let scale = u16::store::<true>(&mut buffer, &r);
    for (x, y) in r.into_iter().zip(buffer) {
        assert!((y.read::<true>() * scale - x).abs() <= scale * 0.501);
    }
    let a = [0., 0.125, 0.5, 0.75, 1.];
    let scale = u16::store::<false>(&mut buffer, &a);
    for (x, y) in a.into_iter().zip(buffer) {
        assert!((y.read::<false>() * scale - x).abs() <= scale * 0.501);
    }
    assert_eq!(u16::store::<true>(&mut buffer, &[0.; 5]), 0.);
    assert_eq!(buffer, [0; 5]);
}

#[test]
fn four_actions_preserve_reach_and_discount_history() {
    // One positive-regret distribution and one all-negative hand.
    let mut r = [1., -2., 2., -3., -4., -2., 1., -4.];
    let mut average = [0.25f32; 8];
    let mut probs = [0.; 8];
    bank::policy::<f32, true>(&r, 4, &mut probs, &mut [0.; 2], Some(&[0.5, 0.25]));
    assert_eq!(
        probs,
        [0.125, 0.0625, 0.25, 0.0625, 0., 0.0625, 0.125, 0.0625]
    );
    let mut action_values = [1., 2., 2., 1., 4., 3., 3., 2.];
    bank::update(
        &mut r,
        &mut average,
        &mut [1., 1.],
        &mut action_values,
        &mut probs,
        &[2., 2.],
        Discount::at(1),
    );
    assert_eq!(r, [-0.5, -1., 1., -2.5, 0., 0., 1.5, -2.]);
    for (a, p) in average.into_iter().zip(probs) {
        assert_eq!(a, p);
    }
    assert_eq!(
        average,
        [0.15625, 0.09375, 0.28125, 0.09375, 0.03125, 0.09375, 0.15625, 0.09375]
    );
}
#[test]
fn showdown_sweep_matches_physical_pairs() {
    let h = fixture();
    let m = game(30);
    let b = Board::root(m.board(), &h, false);
    for t in &b.deals {
        for r in &t.deals {
            let [a, b, c] = m.board();
            let board = [a, b, c, t.card, r.card];
            for seat in 0..2 {
                let hero = &r.hands[seat];
                let opp = &r.hands[1 - seat];
                let weights: Vec<_> = (0..opp.len())
                    .map(|j| ((j * 3 + 1) % 7) as f32 / 8.)
                    .collect();
                let mut fold = vec![0.; hero.len()];
                let mut show = fold.clone();
                terminal::response(hero, opp, &weights, -1., 1., &mut fold, &mut show);
                for (i, h) in hero.iter().enumerate() {
                    let mut want = 0.;
                    let mut live = 0.;
                    for (v, &w) in opp.iter().zip(&weights) {
                        if mask(h.cards) & mask(v.cards) == 0 {
                            live += w;
                            want += w
                                * (crate::cards::rank(board, h.cards)
                                    .cmp(&crate::cards::rank(board, v.cards))
                                    as i8 as f32);
                        }
                    }
                    assert_eq!((fold[i], show[i]), (-live, want));
                }
            }
        }
    }
}
