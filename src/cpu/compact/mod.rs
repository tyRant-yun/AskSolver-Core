//! Independent resident alternating DCFR for two-seat flop games.
//! Experimental training/evaluation only. No product dispatch or archive.
mod audit;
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
pub struct Layout<'m> {
    model: &'m FlopTree,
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
        if usize::BITS < 64 || !(1..=64).contains(&threads) || model.expanded_nodes > 8_000_000 {
            return Err("compact CPU worker or public node bound exceeded".into());
        }
        let ban = model.board().iter().fold(0, |m, c| m | (1u64 << c));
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
        let weights = ranges.each_ref().map(|r| r.iter().map(|v| v.1).collect());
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
        let board = Board::root(model.board(), &raw, iso);
        let (op, turns) = plan::program(model)?;
        let mut root = Count::default();
        op.count(&board, &mut root, 0);
        let mut cells = root.cells;
        let mut scale_rows = root.rows;
        let mut sizes = vec![];
        let mut workspace = 0;
        for branch in &turns {
            for turn in &board.deals {
                let mut c = Count::default();
                branch.count(turn, &mut c, 0);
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
            + sizes.len() * 512;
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
        self.cells * if compressed { 4 } else { 8 } + self.scale_rows * 8 + self.plan_bytes
    }
    pub fn deals(&self) -> (usize, usize) {
        let v = &self.plan.board.deals;
        (v.len(), v.iter().map(|b| b.deals.len()).sum())
    }
    pub fn allocate(self, compressed: bool, budget: usize) -> Result<Solver<'m>, String> {
        if self.bytes(compressed) > budget {
            return Err("memory-limit: resident layout exceeds budget".into());
        }
        let storage = if compressed {
            Storage::Compact(Kernel::<u16>::new(&self))
        } else {
            Storage::Float(Kernel::<f32>::new(&self))
        };
        Ok(Solver {
            model: self.model,
            plan: self.plan,
            storage,
            rounds: 0,
        })
    }
}
enum Storage {
    Compact(Kernel<u16>),
    Float(Kernel<f32>),
}
pub struct Solver<'m> {
    model: &'m FlopTree,
    plan: Plan,
    storage: Storage,
    rounds: usize,
}
impl Solver<'_> {
    fn pass(&mut self, seat: usize, mode: Mode) -> f64 {
        let d = Discount::at(self.rounds);
        match &mut self.storage {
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
    fn new(l: &Layout) -> Self {
        let width = l.plan.board.width();
        let size = width[0].max(width[1]);
        let pair = || width.map(|n| vec![0.; n]);
        let nt = l.plan.board.deals.len();
        Self {
            flop: Bank::new(l.root),
            jobs: l
                .sizes
                .iter()
                .enumerate()
                .map(|(i, &count)| Job {
                    branch: i / nt,
                    deal: i % nt,
                    bank: Bank::new(count),
                    result: vec![0.; size],
                })
                .collect(),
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
        }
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
        if self.workers.len() == 1 {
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
