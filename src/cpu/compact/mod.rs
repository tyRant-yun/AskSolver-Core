//! Independent resident alternating DCFR for two-seat flop games.
//! Opt-in training, evaluation and frozen Study emission.
mod audit;
mod export;
pub use export::topology;
mod bank;
mod plan;
mod terminal;
#[cfg(test)]
mod tests;
mod walk;

use crate::{
    cards::{mask, Combo},
    ir::three_street::FlopTree,
    turn_policy::checked_hands,
};
use bank::{Bank, Cell, Discount};
use plan::{Board, Count, Op};
use std::sync::Mutex;
use walk::{Pass, Stage};

/// Keep the compact census topology bound separate from resident memory.
pub const MAX_PUBLIC_NODES: usize = 100_000_000;
pub const V1_PUBLIC_NODES: usize = 8_000_000;
fn replay_bytes(model: &FlopTree) -> usize {
    // Expanded reference arena, reverse index, deal maps and evaluator cache.
    model.expanded_nodes * 256 + (192 << 20)
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Precision {
    Packed8,
    Packed16,
    Float32,
}
impl Precision {
    fn legacy(packed: bool) -> Self {
        if packed {
            Self::Packed16
        } else {
            Self::Float32
        }
    }
    fn pair_bytes(self) -> usize {
        match self {
            Self::Packed8 => 2,
            Self::Packed16 => 4,
            Self::Float32 => 8,
        }
    }
}
type Hand = (Combo, f64);
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Train,
    Fixed,
    Best,
}

struct Job<T> {
    branch: usize,
    deal: usize,
    bank: Bank<T>,
    result: Vec<f32>,
}
struct Worker {
    pair: [Vec<f32>; 2],
    scratch: Vec<f32>,
}
struct Kernel<T> {
    flop: Bank<T>,
    jobs: Vec<Job<T>>,
    workers: Vec<Worker>,
    flop_scratch: Vec<f32>,
    seeds: Vec<[Vec<f32>; 2]>,
    reach: [Vec<f32>; 2],
    ones: Vec<f32>,
    out: Vec<f32>,
}
struct Plan {
    root: Op,
    turns: Vec<Op>,
    board: Board,
    weights: [Vec<f64>; 2],
    mass: f64,
}
#[derive(Clone, Copy)]
pub enum Start<'m> {
    Flop(&'m FlopTree),
    Turn(&'m crate::ir::two_street::TurnTree),
    River(&'m crate::ir::Tree, [u8; 5]),
}
impl Start<'_> {
    pub fn nodes(self) -> usize {
        match self {
            Self::Flop(t) => t.expanded_nodes,
            Self::Turn(t) => t.expanded_nodes,
            Self::River(t, _) => t.nodes().len(),
        }
    }
}
pub struct Layout<'m> {
    model: Start<'m>,
    plan: Plan,
    root: Count,
    sizes: Vec<Count>,
    workspace: usize,
    threads: usize,
    pub cells: usize,
    pub scale_rows: usize,
    pub plan_bytes: usize,
}
impl<'m> Layout<'m> {
    pub fn build(
        model: &'m FlopTree,
        input: [&[Hand]; 2],
        threads: usize,
        iso: bool,
    ) -> Result<Self, String> {
        Self::from_start(Start::Flop(model), input, threads, iso)
    }
    pub fn from_start(
        model: Start<'m>,
        input: [&[Hand]; 2],
        threads: usize,
        iso: bool,
    ) -> Result<Self, String> {
        let public = match model {
            Start::Flop(t) => t.board().to_vec(),
            Start::Turn(t) => t.board.to_vec(),
            Start::River(_, b) => b.to_vec(),
        };
        if public
            .iter()
            .enumerate()
            .any(|(i, c)| *c >= 52 || public[..i].contains(c))
        {
            return Err("invalid public cards".into());
        }
        let threads = if public.len() == 5 && threads > 0 {
            1
        } else {
            threads
        };
        if usize::BITS < 64 || !(1..=64).contains(&threads) || model.nodes() > MAX_PUBLIC_NODES {
            return Err("compact CPU worker or public node bound exceeded".into());
        }
        let ban = public.iter().fold(0, |m, c| m | (1u64 << c));
        let ranges = [checked_hands(input[0], ban)?, checked_hands(input[1], ban)?];
        if ranges
            .iter()
            .flatten()
            .any(|(_, w)| (*w as f32) < f32::MIN_POSITIVE)
        {
            return Err("weights outside normal f32 range".into());
        }
        let mass = ranges[0]
            .iter()
            .map(|&(x, a)| {
                a * ranges[1]
                    .iter()
                    .filter(|(y, _)| mask(x) & mask(*y) == 0)
                    .map(|v| v.1)
                    .sum::<f64>()
            })
            .sum::<f64>();
        if mass <= 0. {
            return Err("no compatible hands".into());
        }

        // Test suit symmetry before normalization. Distinct weights can round
        // to the same value when divided by the maximum range weight.
        let raw = input.map(|r| {
            r.iter()
                .copied()
                .filter(|v| v.1 > 0.)
                .map(|(mut cards, w)| {
                    cards.sort_unstable();
                    (cards, w)
                })
                .collect::<Vec<_>>()
        });
        let board = Board::root(&public, &raw, iso);
        // On a river start the root itself is sorted by showdown rank.
        let weights = std::array::from_fn(|p| {
            board.parent[p]
                .iter()
                .map(|&i| ranges[p][i as usize].1)
                .collect()
        });
        let (op, turns) = plan::start(model)?;
        let shape = op.shape();
        let root = shape.count(board.width(), [0; 2], 0);
        let mut ops = shape.ops;
        let by_turn: Vec<_> = board
            .deals
            .iter()
            .map(|t| {
                let mut sums = [0usize; 2];
                for r in &t.deals {
                    let [x, y] = r.width();
                    sums[0] += x;
                    sums[1] += y;
                }
                (t.width(), sums, t.deals.len())
            })
            .collect();
        let mut cells = root.cells;
        let mut scale_rows = root.rows;
        let mut sizes = vec![];
        sizes
            .try_reserve_exact(turns.len() * by_turn.len())
            .map_err(|_| "memory-limit: turn job index")?;
        let mut workspace = 0;
        for branch in &turns {
            let shape = branch.shape();
            ops += shape.ops;
            for &(width, rivers, deals) in &by_turn {
                let c = shape.count(width, rivers, deals);
                workspace = workspace.max(c.scratch);
                cells += c.cells;
                scale_rows += c.rows;
                sizes.push(c);
            }
        }
        let slots = board.width().iter().sum::<usize>();
        let deal_slots = board
            .deals
            .iter()
            .map(|t| {
                t.width().iter().sum::<usize>()
                    + t.deals
                        .iter()
                        .map(|r| r.width().iter().sum::<usize>())
                        .sum::<usize>()
            })
            .sum::<usize>();
        // Conservative allowance for board maps, working vectors and scoped stacks.
        let plan_bytes = (48 << 20)
            + deal_slots * 28
            + threads * ((2 << 20) + 4 * (workspace + slots))
            + 4 * (root.scratch + (sizes.len() + turns.len() + 8) * slots)
            // Job metadata plus page rounding for the three bank buffers.
            + sizes.len() * (512 + 3 * 4096)
            + ops * 96;
        Ok(Self {
            model,
            plan: Plan {
                root: op,
                turns,
                board,
                weights,
                mass,
            },
            root,
            sizes,
            workspace,
            threads,
            cells,
            scale_rows,
            plan_bytes,
        })
    }
    pub fn bytes(&self, compressed: bool) -> usize {
        self.resident_bytes(Precision::legacy(compressed))
    }
    pub fn resident_bytes(&self, kind: Precision) -> usize {
        self.cells * kind.pair_bytes() + self.scale_rows * 8 + self.plan_bytes
    }
    pub fn replay_bytes(&self) -> usize {
        match self.model {
            Start::Flop(m) => replay_bytes(m),
            _ => 0,
        }
    }
    pub fn deals(&self) -> (usize, usize) {
        let v = &self.plan.board.deals;
        (v.len(), v.iter().map(|b| b.deals.len()).sum())
    }
    pub fn allocate(self, compressed: bool, budget: usize) -> Result<Solver<'m>, String> {
        self.allocate_precision(Precision::legacy(compressed), budget)
    }
    pub fn allocate_precision(self, kind: Precision, budget: usize) -> Result<Solver<'m>, String> {
        if self.resident_bytes(kind) > budget {
            return Err("memory-limit: resident layout exceeds budget".into());
        }
        let replay_admitted = self.resident_bytes(kind) + self.replay_bytes() <= budget;
        let storage = match kind {
            Precision::Packed8 => Storage::Byte(Kernel::<u8>::new(&self)?),
            Precision::Packed16 => Storage::Compact(Kernel::<u16>::new(&self)?),
            Precision::Float32 => Storage::Float(Kernel::<f32>::new(&self)?),
        };
        Ok(Solver {
            replay_admitted,
            model: self.model,
            plan: self.plan,
            storage,
            rounds: 0,
        })
    }
}
enum Storage {
    Byte(Kernel<u8>),
    Compact(Kernel<u16>),
    Float(Kernel<f32>),
}
pub struct Solver<'m> {
    replay_admitted: bool,
    model: Start<'m>,
    plan: Plan,
    storage: Storage,
    rounds: usize,
}
impl Solver<'_> {
    fn pass(&mut self, seat: usize, mode: Mode) -> f64 {
        let d = Discount::at(self.rounds);
        match &mut self.storage {
            Storage::Byte(k) => k.pass(&self.plan, seat, mode, d),
            Storage::Compact(k) => k.pass(&self.plan, seat, mode, d),
            Storage::Float(k) => k.pass(&self.plan, seat, mode, d),
        }
    }
    pub fn step(&mut self) {
        for seat in 0..2 {
            self.pass(seat, Mode::Train);
        }
        self.rounds += 1;
    }
    pub fn evaluate(&mut self) -> ([f64; 2], [f64; 2]) {
        (
            [0, 1].map(|s| self.pass(s, Mode::Fixed)),
            [0, 1].map(|s| self.pass(s, Mode::Best)),
        )
    }
}

impl<T: Cell> Kernel<T> {
    fn new(l: &Layout) -> Result<Self, String> {
        let width = l.plan.board.width();
        let size = width[0].max(width[1]);
        let pair = || width.map(|n| vec![0.; n]);
        let nt = l.plan.board.deals.len();
        Ok(Self {
            flop: Bank::new(l.root)?,
            jobs: l
                .sizes
                .iter()
                .enumerate()
                .map(|(i, &count)| {
                    Ok(Job {
                        branch: i / nt,
                        deal: i % nt,
                        bank: Bank::new(count)?,
                        result: vec![0.; size],
                    })
                })
                .collect::<Result<_, String>>()?,
            workers: (0..l.threads)
                .map(|_| Worker {
                    pair: pair(),
                    scratch: vec![0.; l.workspace],
                })
                .collect(),
            flop_scratch: vec![0.; l.root.scratch],
            seeds: l.plan.turns.iter().map(|_| pair()).collect(),
            reach: l
                .plan
                .weights
                .each_ref()
                .map(|r| r.iter().map(|w| *w as f32).collect()),
            ones: vec![1.; size],
            out: vec![0.; size],
        })
    }
    fn pass(&mut self, plan: &Plan, hero: usize, mode: Mode, discount: Discount) -> f64 {
        let mut reach = self.reach.each_ref().map(Vec::as_slice);
        reach[hero] = &self.ones[..reach[hero].len()];
        let out = &mut self.out[..reach[hero].len()];
        let flop = &plan.root;
        let board = &plan.board;
        let mut cursor = self.flop.cursor();
        Pass {
            hero,
            mode,
            discount,
            stage: Stage::Seed(&mut self.seeds),
        }
        .visit(flop, board, &mut cursor, reach, out, &mut self.flop_scratch);
        cursor.check();
        let seeds = &self.seeds;
        let run = |w: &mut Worker, j: &mut Job<T>| {
            let turn = &board.deals[j.deal];
            let [a, b] = &mut w.pair;
            let [h0, h1] = turn.width();
            turn.project(0, &seeds[j.branch][0], a);
            turn.project(1, &seeds[j.branch][1], b);
            let mut cursor = j.bank.cursor();
            Pass {
                hero,
                mode,
                discount,
                stage: Stage::Turns,
            }
            .visit(
                &plan.turns[j.branch],
                turn,
                &mut cursor,
                [&a[..h0], &b[..h1]],
                &mut j.result[..turn.hands[hero].len()],
                &mut w.scratch,
            );
            cursor.check();
        };
        if self.jobs.is_empty() {
            // A river has no chance fanout.
        } else if self.workers.len() == 1 {
            for j in &mut self.jobs {
                run(&mut self.workers[0], j);
            }
        } else {
            let queue = Mutex::new(self.jobs.iter_mut());
            std::thread::scope(|s| {
                for w in &mut self.workers {
                    let queue = &queue;
                    s.spawn(move || loop {
                        let Some(j) = queue.lock().unwrap().next() else {
                            break;
                        };
                        run(w, j);
                    });
                }
            });
        }
        let mut cursor = self.flop.cursor();
        Pass {
            hero,
            mode,
            discount,
            stage: Stage::Reduce(&self.jobs, board.deals.len()),
        }
        .visit(flop, board, &mut cursor, reach, out, &mut self.flop_scratch);
        cursor.check();
        plan.weights[hero]
            .iter()
            .zip(out)
            .map(|(w, v)| w * (*v as f64))
            .sum::<f64>()
            / plan.mass
    }
}
