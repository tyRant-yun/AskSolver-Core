//! Reuse a solver's workers and scratch across alternating updates and checks.
//! The caller participates. Jobs return to their original slots before the
//! caller reduces them in physical order, regardless of completion order.
use super::*;
use std::mem;
use std::sync::{
    mpsc::{sync_channel, Receiver, SyncSender},
    Mutex,
};
use std::thread::{Builder, JoinHandle};

type Seed = [Vec<f32>; 2];

#[derive(Clone, Copy)]
pub(super) struct Task {
    pub hero: usize,
    pub mode: Mode,
    pub discount: Discount,
}

impl Task {
    pub fn visit<T: Cell>(self, plan: &Plan, seeds: &[Seed], w: &mut Worker, j: &mut Job<T>) {
        let turn = &plan.board.deals[j.deal];
        let [a, b] = &mut w.pair;
        let [h0, h1] = turn.width();
        turn.project(0, &seeds[j.branch][0], a);
        turn.project(1, &seeds[j.branch][1], b);
        let mut cursor = j.bank.cursor();
        Pass {
            hero: self.hero,
            mode: self.mode,
            discount: self.discount,
            stage: Stage::Turns,
        }
        .visit(
            &plan.turns[j.branch],
            turn,
            &mut cursor,
            [&a[..h0], &b[..h1]],
            &mut j.result[..self.mode.lanes() * turn.hands[self.hero].len()],
            &mut w.scratch,
        );
        cursor.check();
    }
}

struct Batch<T> {
    task: Task,
    seeds: Vec<Seed>,
    queue: Mutex<(usize, Vec<Job<T>>)>,
}

impl<T: Cell> Batch<T> {
    fn drain(&self, plan: &Plan, worker: &mut Worker) {
        let mut previous = None;
        loop {
            // Transfer just the Vec handles, never the table or its contents.
            let mut queue = self.queue.lock().unwrap();
            let (next, jobs) = &mut *queue;
            if let Some((i, job)) = previous {
                jobs[i] = job;
            }
            let i = *next;
            if i == jobs.len() {
                return;
            }
            *next += 1;
            let mut job = mem::take(&mut jobs[i]);
            drop(queue);
            self.task.visit(plan, &self.seeds, worker, &mut job);
            previous = Some((i, job));
        }
    }
}

struct Lane<T> {
    start: Option<SyncSender<Arc<Batch<T>>>>,
    // The solver remains Sync for read-only exports. Only run() can receive.
    done: Mutex<Receiver<()>>,
    handle: Option<JoinHandle<()>>,
}

impl<T> Drop for Lane<T> {
    fn drop(&mut self) {
        self.start.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub(super) struct Pool<T> {
    lanes: Vec<Lane<T>>,
    batch: Arc<Batch<T>>,
}

impl<T: Cell> Pool<T> {
    pub fn new(plan: &Arc<Plan>, workers: impl Iterator<Item = Worker>) -> Result<Self, String> {
        let mut lanes = Vec::new();
        for mut worker in workers {
            let (start, work) = sync_channel::<Arc<Batch<T>>>(1);
            // Bounded to one in-flight task. A lane must be able to finish
            // even if the caller unwinds before receiving its completion.
            let (finish, done) = sync_channel(1);
            let plan = Arc::clone(plan);
            let handle = Builder::new()
                .stack_size(2 << 20)
                .spawn(move || {
                    while let Ok(batch) = work.recv() {
                        batch.drain(&plan, &mut worker);
                        drop(batch);
                        if finish.send(()).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|e| format!("thread-limit: compact worker: {e}"))?;
            lanes.push(Lane {
                start: Some(start),
                done: Mutex::new(done),
                handle: Some(handle),
            });
        }
        Ok(Self {
            lanes,
            batch: Arc::new(Batch {
                task: Task {
                    hero: 0,
                    mode: Mode::Train,
                    discount: Discount::at(0),
                },
                seeds: Vec::new(),
                queue: Mutex::new((0, Vec::new())),
            }),
        })
    }

    pub fn run(
        &mut self,
        plan: &Plan,
        task: Task,
        caller: &mut Worker,
        jobs: &mut Vec<Job<T>>,
        seeds: &mut Vec<Seed>,
    ) {
        let batch = Arc::get_mut(&mut self.batch).unwrap();
        batch.task = task;
        batch.seeds = mem::take(seeds);
        *batch.queue.get_mut().unwrap() = (0, mem::take(jobs));
        for lane in &self.lanes {
            lane.start
                .as_ref()
                .unwrap()
                .send(Arc::clone(&self.batch))
                .unwrap();
        }
        self.batch.drain(plan, caller);
        for lane in &mut self.lanes {
            lane.done
                .get_mut()
                .unwrap()
                .recv()
                .expect("compact worker exited");
        }
        // Each acknowledgement follows drop(batch), so this is exclusive
        // again even if a thread immediately begins waiting for more work.
        let batch = Arc::get_mut(&mut self.batch).unwrap();
        *jobs = mem::take(&mut batch.queue.get_mut().unwrap().1);
        *seeds = mem::take(&mut batch.seeds);
    }
}
