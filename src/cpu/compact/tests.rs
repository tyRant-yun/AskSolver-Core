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
fn reversed_deals_share_ranks_but_project_from_their_own_turn() {
    let h = fixture();
    let m = game(30);
    for iso in [false, true] {
        let b = Board::root(&m.board(), &h, iso);
        let mut shared = 0;
        for t in &b.deals {
            for r in &t.deals {
                if let Some(reverse) = b
                    .deals
                    .iter()
                    .find(|u| u.card == r.card)
                    .and_then(|u| u.deals.iter().find(|v| v.card == t.card))
                {
                    assert!(Arc::ptr_eq(&r.hands, &reverse.hands));
                    shared += 1;
                }
                for p in 0..2 {
                    let expected = t.hands[p]
                        .iter()
                        .filter(|v| !v.cards.contains(&r.card))
                        .count();
                    assert_eq!(r.hands[p].len(), expected);
                    assert_eq!(r.parent[p].len(), expected);
                    for (entry, &j) in r.hands[p].iter().zip(&r.parent[p]) {
                        assert_eq!(entry.cards, t.hands[p][j as usize].cards);
                    }
                }
            }
        }
        assert!(shared > 0);
        if !iso {
            assert_eq!(shared, 49 * 48);
        }
    }
}

#[test]
fn showdown_sweep_matches_physical_pairs() {
    let h = fixture();
    let m = game(30);
    let b = Board::root(&m.board(), &h, false);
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

#[test]
fn aggregate_counts_match_physical_census_past_v1() {
    use crate::flop_factored_train::diagnose_compact_capacity;
    let sizes = vec![2000, 3300, 5000, 6600, 7500, 10000];
    let r = Rules {
        pot: 2000,
        stacks: [9000; 2],
        minimum: 1,
        raise_cap: 0,
        bets: [sizes.clone(), sizes],
        raises: [vec![], vec![]],
    };
    let b = ["Jh", "9d", "2d"].map(|v| card(v).unwrap());
    assert!(FlopTree::build(b, &r, &r, &r, V1_PUBLIC_NODES).is_err());
    let m = FlopTree::build(b, &r, &r, &r, MAX_PUBLIC_NODES).unwrap();
    assert_eq!(m.expanded_nodes, 12_083_586);
    let h = fixture();
    let ranges = h.each_ref().map(Vec::as_slice);
    let census = diagnose_compact_capacity(&m, ranges).unwrap().totals;
    let full = Layout::build(&m, ranges, 1, false).unwrap();
    assert_eq!(full.cells, census.live_action_slots);
    let iso = Layout::build(&m, ranges, 1, true).unwrap();
    assert!(iso.cells < full.cells);
    let byte = iso.resident_bytes(Precision::Packed8);
    assert_eq!(iso.bytes(true) - byte, 2 * iso.cells);
    assert!(iso.replay_bytes() > 2usize << 30);
    assert!(iso
        .allocate_precision(Precision::Packed8, byte - 1)
        .is_err());
}

#[test]
fn byte_banks_replay_and_preserve_signed_endpoints() {
    let mut coded = [0_u8; 5];
    let values = [-127., -1., 0., 1., 127.];
    let scale = u8::store::<true>(&mut coded, &values);
    assert_eq!(coded.map(|v| v.read::<true>() * scale), values);
    let values = [0., 1., 127., 128., 255.];
    let scale = u8::store::<false>(&mut coded, &values);
    assert_eq!(coded.map(|v| v.read::<false>() * scale), values);
    let m = game(380);
    let h = fixture();
    let mut previous = None;
    for threads in [1, 3] {
        let l = Layout::build(&m, h.each_ref().map(Vec::as_slice), threads, true).unwrap();
        let mut solver = l.allocate_precision(Precision::Packed8, 512 << 20).unwrap();
        for _ in 0..7 {
            solver.step();
        }
        let (e, b) = solver.evaluate();
        let (e64, b64) = solver.audit_physical().unwrap();
        for i in 0..2 {
            assert!((e[i] - e64[i]).abs() < 0.002);
            assert!((b[i] - b64[i]).abs() < 0.002);
        }
        if let Some(pair) = previous {
            assert_eq!(pair, (e, b));
        }
        previous = Some((e, b));
    }
}

#[test]
fn evaluation_keeps_the_frozen_state_and_the_next_update() {
    // Asymmetric widths. Dealing either ace empties the first seat. The
    // second range includes an identical hand and a low-mass opponent.
    let m = game(180);
    let a = [hand("AsAd", 0.3)];
    let b = [
        hand("AsAd", 0.5),
        hand("AcQh", 0.00001),
        hand("7c7d", 1.),
        hand("7c7s", 0.125),
    ];
    for kind in [Precision::Packed8, Precision::Packed16, Precision::Float32] {
        let build = |threads| {
            let layout = Layout::build(&m, [&a, &b], threads, true).unwrap();
            let limit = layout.resident_bytes(kind) + layout.replay_bytes();
            layout.allocate_precision(kind, limit).unwrap()
        };
        let mut checked = build(3);
        let mut uninterrupted = build(1);
        for _ in 0..3 {
            let before = checked.evaluate();
            assert_eq!(before, checked.evaluate());
            checked.step();
            uninterrupted.step();
        }
        let mut a = Vec::new();
        let mut b = Vec::new();
        checked.write_average_native_v1(&mut a).unwrap();
        uninterrupted.write_average_native_v1(&mut b).unwrap();
        assert_eq!(a, b);
        let (ev, br) = checked.evaluate();
        let (ev64, br64) = checked.audit_physical().unwrap();
        for seat in 0..2 {
            assert!((ev[seat] - ev64[seat]).abs() < 0.002);
            assert!((br[seat] - br64[seat]).abs() < 0.002);
        }
    }
}

#[test]
fn direct_frozen_profiles_match_pair_oracles() {
    use crate::ir::{two_street::TurnTree, Kind, Tree};
    use crate::turn_policy::{evaluate, PublicNode};
    use std::collections::BTreeMap;
    let mut h = fixture();
    for side in &mut h {
        for (pair, _) in side.iter_mut() {
            pair.sort_unstable();
        }
        side.sort_by_key(|x| x.0);
    }
    let hands = h.each_ref().map(Vec::as_slice);
    let rules = Rules {
        pot: 201,
        stacks: [760; 2],
        minimum: 5,
        raise_cap: 2,
        bets: [vec![3300, 7500], vec![5000]],
        raises: [vec![5000], vec![7500]],
    };
    let run = |start| {
        let mut solver = Layout::from_start(start, hands, 3, true)
            .unwrap()
            .allocate_precision(Precision::Packed16, 512 << 20)
            .unwrap();
        for _ in 0..8 {
            solver.step();
        }
        let mut bytes = vec![];
        solver.write_average_v1(&mut bytes).unwrap();
        let data = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
            .collect::<Vec<_>>();
        (solver.evaluate(), data)
    };
    let compare = |(ev, br): ([f64; 2], [f64; 2]), x: [f64; 2], y: [f64; 2]| {
        for (a, b) in ev.into_iter().chain(br).zip(x.into_iter().chain(y)) {
            assert!((a - b).abs() < 0.005, "{a} vs {b}");
        }
    };
    let board = ["Jh", "9d", "2d", "4h", "8s"].map(|c| card(c).unwrap());
    let river = Tree::build(&rules).unwrap();
    let (actual, raw) = run(Start::River(&river, board));
    let mut oracle = crate::Solver::new(Tree::build(&rules).unwrap(), board, h.clone()).unwrap();
    let mut it = raw.into_iter();
    for node in &mut oracle.sum {
        if let Some(row) = node.first() {
            for action in 0..row.len() {
                for hand in node.iter_mut() {
                    hand[action] = it.next().unwrap();
                }
            }
        }
    }
    assert!(it.next().is_none());
    compare(actual, oracle.values(false), oracle.values(true));

    let turn = TurnTree::build(
        board[..4].try_into().unwrap(),
        &rules,
        &rules,
        MAX_PUBLIC_NODES,
    )
    .unwrap();
    let (actual, raw) = run(Start::Turn(&turn));
    let mut it = raw.into_iter();
    let mut rows = BTreeMap::new();
    let mut load = |tree: &Tree, key: &dyn Fn(usize) -> PublicNode, dead: Option<u8>| {
        for (id, node) in tree.nodes().iter().enumerate() {
            if let Kind::Decision(p) = node.kind {
                for _ in &node.edges {
                    for (cards, _) in hands[p] {
                        if !dead.is_some_and(|c| cards.contains(&c)) {
                            rows.entry((key(id), *cards))
                                .or_insert_with(Vec::new)
                                .push(it.next().unwrap());
                        }
                    }
                }
            }
        }
    };
    load(&turn.turn, &PublicNode::Turn, None);
    for card in 0..52 {
        for turn_terminal in 0..turn.turn.nodes().len() {
            if let Some(r) = turn.river_edge(turn_terminal, card).and_then(|e| e.betting) {
                load(
                    r,
                    &|node| PublicNode::River {
                        turn_terminal,
                        card,
                        node,
                    },
                    Some(card),
                );
            }
        }
    }
    assert!(it.next().is_none());
    let v = evaluate(
        &turn,
        hands,
        &|key, _, cards, _| crate::mix(&rows[&(key, cards)]),
        100_000_000,
    )
    .unwrap();
    compare(actual, v.ev, v.best_response);
}

#[test]
fn three_action_reach_normalization_preserves_exact_bits() {
    fn check<T: Cell, const R: bool>() {
        let h = 257;
        let input: Vec<f32> = (0..3 * h)
            .map(|i| {
                let hand = i % h;
                if hand % 7 == 0 {
                    if R {
                        -1.
                    } else {
                        0.
                    }
                } else if hand % 7 == 1 {
                    0.
                } else {
                    let x = ((i * 42931 % 997) as f32 - 431.) / 37.;
                    if R {
                        x
                    } else {
                        x.abs()
                    }
                }
            })
            .collect();
        let reach: Vec<f32> = (0..h).map(|i| (i % 73) as f32 / 73.).collect();
        let mut stored = vec![T::default(); input.len()];
        T::store::<R>(&mut stored, &input);
        let mut reference = vec![0.; input.len()];
        let mut actual = reference.clone();
        let mut tmp = vec![0.; h];
        bank::policy::<T, R>(&stored, 3, &mut reference, &mut tmp, None);
        for row in reference.chunks_exact_mut(h) {
            for (probability, &weight) in row.iter_mut().zip(&reach) {
                *probability *= weight;
            }
        }
        bank::policy::<T, R>(&stored, 3, &mut actual, &mut tmp, Some(&reach));
        assert!(reference
            .iter()
            .zip(actual)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    check::<u8, true>();
    check::<u8, false>();
    check::<u16, true>();
    check::<u16, false>();
    check::<f32, true>();
    check::<f32, false>();
}
