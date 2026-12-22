//! Optional second evaluator. Expand every physical deal in the existing FP64
//! arena. Match its decision rows back to compact state without a dense copy.
use super::*;
use crate::{
    flop_policy::{Arena, Node},
    frozen_flop::{walk_prepared, FlopPlanCache, PreparedStrategy},
};
use std::collections::BTreeMap;

#[derive(Default, Clone, Copy)]
struct Row {
    bank: usize,
    offset: usize,
    map: usize,
    width: usize,
}

struct Index<'a> {
    arena: &'a Arena,
    plan: &'a Plan,
    rows: Vec<Row>,
    // One permutation per physical board, reused across betting histories.
    hands: BTreeMap<(u8, u8), usize>,
    maps: Vec<[Vec<u16>; 2]>,
}
impl Index<'_> {
    fn projection(
        &mut self,
        board: &Board,
        turn: u8,
        river: u8,
        ts: (u8, u8),
        rs: (u8, u8),
    ) -> usize {
        if let Some(&index) = self.hands.get(&(turn, river)) {
            return index;
        }
        let n = self.maps.len();
        let mut positions = [u16::MAX; 2704];
        let key = |[a, b]: Combo| a as usize * 52 + b as usize;
        self.maps.push(std::array::from_fn(|p| {
            positions.fill(u16::MAX);
            for (j, h) in board.hands[p].iter().enumerate() {
                positions[key(h.cards)] = j as u16;
            }
            self.plan.board.hands[p]
                .iter()
                .map(|h| {
                    let mut mapped = h
                        .cards
                        .map(|c| plan::switch(plan::switch(c, ts.0, ts.1), rs.0, rs.1));
                    mapped.sort_unstable();
                    let at = positions[key(mapped)];
                    assert_eq!(
                        at == u16::MAX,
                        h.cards.contains(&turn) || h.cards.contains(&river)
                    );
                    at
                })
                .collect()
        }));
        self.hands.insert((turn, river), n);
        n
    }
    fn assign(
        &mut self,
        op: &Op,
        id: usize,
        board: &Board,
        mut row: Row,
        turn: u8,
        ts: (u8, u8),
    ) -> usize {
        let node = &self.arena.0[id];
        if let Node::Decision { children, .. } = node {
            if children.len() == 1 {
                return self.assign(op, children[0], board, row, turn, ts);
            }
        }
        match (op, node) {
            (Op::Act(p, kids), Node::Decision { seat, children, .. }) => {
                assert_eq!(p, seat);
                assert_eq!(children.len(), kids.len());
                row.width = board.hands[*p].len();
                self.rows[id] = row;
                row.offset += kids.len() * row.width;
                for (child, &j) in kids.iter().zip(children) {
                    row.offset = self.assign(child, j, board, row, turn, ts);
                }
            }
            (Op::Turn(branch), Node::Chance { children, .. }) => {
                let mut visited = 0;
                for (d, t) in board.deals.iter().enumerate() {
                    for &card in &t.represented {
                        let j = children.iter().find(|e| e.0 == card).unwrap().1;
                        let swap = (card % 4, t.card % 4);
                        let map = self.projection(t, card, 255, swap, (0, 0));
                        let bank = branch * board.deals.len() + d + 1;
                        self.assign(
                            &self.plan.turns[*branch],
                            j,
                            t,
                            Row {
                                bank,
                                map,
                                ..Row::default()
                            },
                            card,
                            swap,
                        );
                        visited += 1;
                    }
                }
                assert_eq!(visited, children.len());
            }
            (Op::River(child), Node::Chance { children, .. }) => {
                let mut visited = 0;
                for r in &board.deals {
                    let mut end = None;
                    for &card in &r.represented {
                        let physical = plan::switch(card, ts.0, ts.1);
                        let j = children.iter().find(|e| e.0 == physical).unwrap().1;
                        let map = self.projection(r, turn, physical, ts, (card % 4, r.card % 4));
                        let limit = self.assign(child, j, r, Row { map, ..row }, turn, ts);
                        if let Some(old) = end {
                            assert_eq!(old, limit);
                        }
                        end = Some(limit);
                        visited += 1;
                    }
                    row.offset = end.unwrap();
                }
                assert_eq!(visited, children.len());
            }
            (Op::Fold(p, ..), Node::Fold { seat, .. }) if p == seat => {}
            (Op::Show(_), Node::Show { .. }) => {}
            _ => panic!("IR mismatch in expanded reference replay"),
        }
        row.offset
    }
}
impl<T: Cell> Kernel<T> {
    fn audit(&self, plan: &Plan, model: &FlopTree) -> Result<([f64; 2], [f64; 2]), String> {
        let mut arena = Arena(Vec::with_capacity(model.expanded_nodes));
        arena.flop(model, 0)?;
        let mut idx = Index {
            plan,
            arena: &arena,
            rows: vec![Row::default(); arena.0.len()],
            maps: vec![],
            hands: BTreeMap::new(),
        };
        idx.projection(&plan.board, 255, 255, (0, 0), (0, 0));
        idx.assign(&plan.root, 0, &plan.board, Row::default(), 255, (0, 0));
        let hands = plan
            .board
            .hands
            .each_ref()
            .map(|r| r.iter().map(|h| h.cards).collect::<Vec<_>>());
        let mut plans = FlopPlanCache::new();
        let select = |i: usize, j: usize, out: &mut [f64]| {
            if out.len() == 1 {
                return;
            }
            let Node::Decision { seat, .. } = &arena.0[i] else {
                unreachable!()
            };
            let row = idx.rows[i];
            let h = idx.maps[row.map][*seat][j];
            if h == u16::MAX {
                return;
            }
            let bank = if row.bank == 0 {
                &self.flop
            } else {
                &self.jobs[row.bank - 1].bank
            };
            let mut sum = 0.;
            for (a, x) in out.iter_mut().enumerate() {
                *x = bank.average[row.offset + row.width * a + h as usize].read::<false>() as f64;
                sum += *x;
            }
            if sum == 0. {
                out.fill(1. / out.len() as f64);
            } else {
                for x in out {
                    *x /= sum;
                }
            }
        };
        let mut evaluate = |best| -> Result<[f64; 2], String> {
            let result = walk_prepared::<false, true>(
                &arena,
                hands.each_ref().map(Vec::as_slice),
                plan.weights.each_ref().map(Vec::as_slice),
                PreparedStrategy::ByIndex(&select),
                best,
                false,
                &mut plans,
                None,
                0,
                &mut Default::default(),
            )?
            .0;
            Ok([0, 1].map(|p| {
                result[p]
                    .iter()
                    .zip(&plan.weights[p])
                    .map(|(x, w)| x * w)
                    .sum::<f64>()
                    / plan.mass
            }))
        };
        Ok((
            evaluate(None)?,
            [evaluate(Some(0))?[0], evaluate(Some(1))?[1]],
        ))
    }
}
impl Solver<'_> {
    pub fn audit_physical(&self) -> Result<([f64; 2], [f64; 2]), String> {
        let Start::Flop(model) = self.model else {
            return Err("later streets require independent Study replay".into());
        };
        if model.expanded_nodes > V1_PUBLIC_NODES && !self.replay_admitted {
            return Err("memory-limit: expanded physical replay was not admitted".into());
        }
        match &self.storage {
            Storage::Byte(k) => k.audit(&self.plan, model),
            Storage::Compact(k) => k.audit(&self.plan, model),
            Storage::Float(k) => k.audit(&self.plan, model),
        }
    }
}
