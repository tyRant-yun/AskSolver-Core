//! The action IR depends on commitments, not on which public card is drawn.
//! Compile it once. Only the numeric banks are per (public history, deal).
use super::*;
use crate::cards::rank;
use crate::ir::{two_street::TurnTree, Kind, Tree};

pub(super) enum Op {
    Act(usize, Vec<Op>),
    Turn(usize),
    River(Box<Op>),
    Fold(usize, f32),
    Show(f32),
}

fn compile(
    tree: &Tree,
    i: usize,
    next: &mut impl FnMut(usize, f32) -> Result<Op, String>,
) -> Result<Op, String> {
    let n = &tree.nodes()[i];
    let pot = tree.pot as f32 * 0.5;
    Ok(match n.kind {
        Kind::Decision(_) if n.edges.len() == 1 => return compile(tree, n.edges[0].1, next),
        Kind::Decision(p) => Op::Act(
            p,
            n.edges
                .iter()
                .map(|e| compile(tree, e.1, next))
                .collect::<Result<_, _>>()?,
        ),
        Kind::Folded(p) => Op::Fold(p, pot + n.paid[p] as f32),
        Kind::Showdown => next(i, pot + n.paid[0] as f32)?,
    })
}
fn turn_ops(turn: &TurnTree) -> Result<Op, String> {
    let river = (0..52).find(|c| !turn.board.contains(c)).unwrap();
    compile(&turn.turn, 0, &mut |i, value| {
        let edge = turn.river_edge(i, river).ok_or("missing river")?;
        let child = if let Some(r) = edge.betting {
            compile(r, 0, &mut |_, v| Ok(Op::Show(v)))?
        } else {
            Op::Show(value)
        };
        Ok(Op::River(Box::new(child)))
    })
}
pub(super) fn start(model: Start) -> Result<(Op, Vec<Op>), String> {
    let show = |_: usize, v: f32| Ok(Op::Show(v));
    match model {
        Start::Flop(f) => program(f),
        Start::River(r, _) => Ok((compile(r, 0, &mut { show })?, vec![])),
        Start::Turn(t) => {
            let card = (0..52).find(|c| !t.board.contains(c)).unwrap();
            let mut branches = vec![];
            let root = compile(&t.turn, 0, &mut |i, v| {
                let id = branches.len();
                let edge = t.river_edge(i, card).ok_or("missing river")?;
                branches.push(match edge.betting {
                    Some(r) => compile(r, 0, &mut { show })?,
                    None => Op::Show(v),
                });
                Ok(Op::Turn(id))
            })?;
            Ok((root, branches))
        }
    }
}
pub(super) fn program(tree: &FlopTree) -> Result<(Op, Vec<Op>), String> {
    let t = (0..52).find(|c| !tree.board().contains(c)).unwrap();
    let mut turns = vec![];
    let root = compile(&tree.flop, 0, &mut |i, v| {
        let k = turns.len();
        turns.push(match tree.turn_tree(i, t)? {
            Some(turn) => turn_ops(&turn)?,
            None => Op::River(Box::new(Op::Show(v))),
        });
        Ok(Op::Turn(k))
    })?;
    Ok((root, turns))
}

#[derive(Default, Clone, Copy)]
pub(super) struct Count {
    pub cells: usize,
    pub rows: usize,
    pub scratch: usize,
}
// Board-independent counts, linear in the action template instead of
// walking every physical runout at every river decision during admission.
#[derive(Default)]
pub(super) struct Shape {
    actions: [[usize; 2]; 2],
    rows: [usize; 2],
    scratch: usize,
    pub ops: usize,
}
impl Op {
    pub fn shape(&self) -> Shape {
        let mut out = Shape::default();
        self.measure(&mut out, 0, 0);
        out
    }
    fn measure(&self, out: &mut Shape, street: usize, depth: usize) {
        out.ops += 1;
        out.scratch = out.scratch.max(depth);
        match self {
            Self::Act(p, kids) => {
                out.actions[street][*p] += kids.len();
                out.rows[street] += 1;
                for child in kids {
                    child.measure(out, street, depth + scratch(kids.len(), 1));
                }
            }
            // Training uses two reaches and one value. Evaluation needs
            // only opponent reach plus the two value vectors (EV and BR).
            Self::River(op) => op.measure(out, 1, depth + 3),
            _ => {}
        }
    }
}
impl Shape {
    pub fn count(&self, width: [usize; 2], rivers: [usize; 2], deals: usize) -> Count {
        let dot = |[a, b]: [usize; 2], [x, y]: [usize; 2]| a * x + b * y;
        Count {
            cells: dot(self.actions[0], width) + dot(self.actions[1], rivers),
            rows: self.rows[0] + deals * self.rows[1],
            scratch: self.scratch * width[0].max(width[1]),
        }
    }
}
pub(super) fn scratch(n: usize, h: usize) -> usize {
    (3 * n + 2) * h
}

pub(super) fn switch(c: u8, a: u8, b: u8) -> u8 {
    match c % 4 {
        s if s == a => c - c % 4 + b,
        s if s == b => c - c % 4 + a,
        _ => c,
    }
}
fn swapped(h: Combo, a: u8, b: u8) -> Combo {
    let mut both = h.map(|c| switch(c, a, b));
    both.sort_unstable();
    both
}
fn allowed(flop: &[u8], hands: &[Vec<Hand>; 2]) -> [[bool; 4]; 4] {
    let weights = hands.each_ref().map(|row| {
        row.iter()
            .copied()
            .collect::<std::collections::BTreeMap<_, _>>()
    });
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let (a, b) = (a as u8, b as u8);
            flop.iter().all(|&c| flop.contains(&switch(c, a, b)))
                && weights.iter().all(|row| {
                    row.iter()
                        .all(|(&h, w)| row.get(&swapped(h, a, b)) == Some(w))
                })
        })
    })
}

#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub cards: Combo,
    pub same: u16,
    pub lower: u16,
    pub upper: u16,
}
pub(super) struct Board {
    pub hands: Arc<[Vec<Entry>; 2]>,
    reused: bool,
    pub parent: [Vec<u16>; 2],
    pub aliases: Vec<[Vec<u16>; 2]>,
    pub represented: Vec<u8>,
    pub deals: Vec<Board>,
    pub card: u8,
}
impl Board {
    pub fn map_bytes(&self) -> usize {
        // Keep the allowance for parent and suit maps on both histories.
        // Only deduct the actual Entry rows shared by the second history.
        let per_hand = if self.reused {
            28 - std::mem::size_of::<Entry>()
        } else {
            28
        };
        let entries = self.width().iter().sum::<usize>();
        96 + per_hand * entries + self.deals.iter().map(Board::map_bytes).sum::<usize>()
    }
    pub fn width(&self) -> [usize; 2] {
        self.hands.each_ref().map(Vec::len)
    }
    pub fn root(flop: &[u8], ranges: &[Vec<Hand>; 2], iso: bool) -> Self {
        let maps = if iso {
            allowed(flop, ranges)
        } else {
            [[false; 4]; 4]
        };
        let cards = ranges.each_ref().map(|r| r.iter().map(|v| v.0).collect());
        Self::make(flop, &cards, &maps, &[])
    }
    fn make(
        board: &[u8],
        parent: &[Vec<Combo>; 2],
        maps: &[[bool; 4]; 4],
        earlier: &[Board],
    ) -> Self {
        let card = *board.last().unwrap();
        let mut indices: [Vec<(u32, u16)>; 2] = parent.each_ref().map(|row| {
            let mut order: Vec<_> = row
                .iter()
                .enumerate()
                .filter(|(_, h)| !h.contains(&card))
                .map(|(i, &h)| {
                    (
                        if board.len() == 5 {
                            rank(board.try_into().unwrap(), h)
                        } else {
                            0
                        },
                        i as u16,
                    )
                })
                .collect();
            if board.len() == 5 {
                order.sort_unstable();
            }
            order
        });
        let mut lookup = [[u16::MAX; 52 * 52]; 2];
        let key = |[a, b]: Combo| a as usize * 52 + b as usize;
        let cards: [Vec<Combo>; 2] = std::array::from_fn(|p| {
            indices[p]
                .iter()
                .enumerate()
                .map(|(j, &(_, i))| {
                    let h = parent[p][i as usize];
                    lookup[p][key(h)] = j as u16;
                    h
                })
                .collect()
        });
        let hands = std::array::from_fn(|p| {
            let other = &indices[1 - p];
            let (mut lower, mut upper) = (0, 0);
            indices[p]
                .iter()
                .zip(&cards[p])
                .map(|(&(r, _), &h)| {
                    // Both sides are already in nondecreasing rank order.
                    while lower < other.len() && other[lower].0 < r {
                        lower += 1;
                    }
                    upper = upper.max(lower);
                    while upper < other.len() && other[upper].0 <= r {
                        upper += 1;
                    }
                    Entry {
                        cards: h,
                        same: lookup[1 - p][key(h)],
                        lower: lower as u16,
                        upper: upper as u16,
                    }
                })
                .collect()
        });
        let mut deals: Vec<Board> = vec![];
        if board.len() < 5 {
            for c in 0..52u8 {
                if board.contains(&c) {
                    continue;
                }
                // A later deal may only exchange suits that also fix the turn.
                let a = c % 4;
                if let Some(rep) = deals.iter_mut().find(|d| {
                    let b = d.card % 4;
                    c / 4 == d.card / 4
                        && maps[a as usize][b as usize]
                        && (board.len() == 3 || switch(board[3], a, b) == board[3])
                }) {
                    rep.represented.push(c);
                    let b = rep.card % 4;
                    rep.aliases.push(std::array::from_fn(|p| {
                        rep.hands[p]
                            .iter()
                            .map(|h| {
                                let j = lookup[p][key(swapped(h.cards, a, b))];
                                assert_ne!(j, u16::MAX);
                                j
                            })
                            .collect()
                    }));
                } else if let Some(reverse) = earlier
                    .iter()
                    .find(|t| t.card == c)
                    .and_then(|t| t.deals.iter().find(|r| r.card == card))
                {
                    // (turn, river) and (river, turn) have the same live
                    // root order even within ties. Share only the immutable
                    // showdown index, never either action history or reach.
                    debug_assert_eq!(board.len(), 4);
                    let parent = std::array::from_fn(|p| {
                        reverse.hands[p]
                            .iter()
                            .map(|h| {
                                let j = lookup[p][key(h.cards)];
                                assert_ne!(j, u16::MAX);
                                j
                            })
                            .collect()
                    });
                    deals.push(Self {
                        hands: Arc::clone(&reverse.hands),
                        reused: true,
                        parent,
                        aliases: vec![],
                        represented: vec![c],
                        deals: vec![],
                        card: c,
                    });
                } else {
                    let mut next = board.to_vec();
                    next.push(c);
                    deals.push(Self::make(&next, &cards, maps, &deals));
                }
            }
        }
        Self {
            hands: Arc::new(hands),
            reused: false,
            parent: indices.each_mut().map(|r| r.iter().map(|v| v.1).collect()),
            aliases: vec![],
            represented: vec![card],
            deals,
            card,
        }
    }
    pub fn project(&self, p: usize, from: &[f32], to: &mut [f32]) {
        for (v, &j) in to.iter_mut().zip(&self.parent[p]) {
            *v = from[j as usize];
        }
    }
    pub fn scatter(&self, p: usize, from: &[f32], to: &mut [f32]) {
        for map in std::iter::once(&self.parent[p]).chain(self.aliases.iter().map(|m| &m[p])) {
            for (&i, &v) in map.iter().zip(from) {
                to[i as usize] += v;
            }
        }
    }
}
