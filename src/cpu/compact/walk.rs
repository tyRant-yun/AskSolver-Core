use super::*;
use bank::{policy, update, Cursor, Discount};

// A half-pass first distributes reaches from the frozen flop. Each job
// owns its tables and writes its values. Only then update the flop.
pub(super) enum Stage<'a, T> {
    Seed(&'a mut [[Vec<f32>; 2]]),
    Turns,
    Reduce(&'a [Job<T>], usize),
}
pub(super) struct Pass<'a, T> {
    pub hero: usize,
    pub mode: Mode,
    pub discount: Discount,
    pub stage: Stage<'a, T>,
}

// In an evaluation pass each action holds [EV hands | BR hands]. Both
// use the same opponent reach, terminals and chance weights. Only a
// choice by the responding seat differs. Its reach is never a BR weight.
fn scatter<const TRAIN: bool>(child: &Board, seat: usize, from: &[f32], to: &mut [f32]) {
    let width = child.hands[seat].len();
    if TRAIN {
        child.scatter(seat, &from[..width], to);
    } else {
        let (ev, br) = to.split_at_mut(to.len() / 2);
        child.scatter(seat, &from[..width], ev);
        child.scatter(seat, &from[width..2 * width], br);
    }
}

fn evaluate_choice(out: &mut [f32], values: &[f32], probs: &[f32]) {
    let width = out.len() / 2;
    let (fixed, best) = out.split_at_mut(width);
    // Keep the training evaluator's binary expression and multi-action
    // accumulation order, including the initial zero for the latter.
    if probs.len() == 2 * width {
        let (left, right) = values.split_at(2 * width);
        let (a, b) = probs.split_at(width);
        for i in 0..width {
            fixed[i] = left[i] * a[i] + right[i] * b[i];
            best[i] = left[width + i].max(right[width + i]);
        }
        return;
    }
    fixed.fill(0.);
    best.copy_from_slice(&values[width..2 * width]);
    for (row, prob) in values
        .chunks_exact(2 * width)
        .zip(probs.chunks_exact(width))
    {
        let (ev, br) = row.split_at(width);
        for ((v, &x), &s) in fixed.iter_mut().zip(ev).zip(prob) {
            *v += s * x;
        }
        for (v, &x) in best.iter_mut().zip(br) {
            *v = v.max(x);
        }
    }
}

impl<T: Cell> Pass<'_, T> {
    pub fn visit(
        &mut self,
        op: &Op,
        board: &Board,
        bank: &mut Cursor<T>,
        reach: [&[f32]; 2],
        out: &mut [f32],
        scratch: &mut [f32],
    ) {
        if self.mode == Mode::Train {
            self.walk::<true>(op, board, bank, reach, out, scratch);
        } else {
            self.walk::<false>(op, board, bank, reach, out, scratch);
        }
    }
    fn walk<const TRAIN: bool>(
        &mut self,
        op: &Op,
        board: &Board,
        bank: &mut Cursor<T>,
        reach: [&[f32]; 2],
        out: &mut [f32],
        scratch: &mut [f32],
    ) {
        let p = self.hero;
        let q = 1 - p;
        let width = board.hands[p].len();
        debug_assert_eq!(out.len(), if TRAIN { width } else { 2 * width });
        match op {
            Op::Fold(f, v) => {
                terminal::fold(
                    &board.hands[p],
                    &board.hands[q],
                    reach[q],
                    if *f == p { -*v } else { *v },
                    &mut out[..width],
                );
                if !TRAIN {
                    out.copy_within(..width, width);
                }
            }
            Op::Show(v) => {
                terminal::show(
                    &board.hands[p],
                    &board.hands[q],
                    reach[q],
                    *v,
                    &mut out[..width],
                );
                if !TRAIN {
                    out.copy_within(..width, width);
                }
            }
            Op::Turn(i) => match &mut self.stage {
                Stage::Seed(inputs) => {
                    for seat in 0..2 {
                        inputs[*i][seat].copy_from_slice(reach[seat]);
                    }
                    out.fill(0.);
                }
                Stage::Reduce(jobs, width) => {
                    out.fill(0.);
                    for job in &jobs[i * *width..(i + 1) * *width] {
                        let turn = &board.deals[job.deal];
                        scatter::<TRAIN>(turn, p, &job.result, out);
                    }
                    for v in out {
                        *v /= if board.deals[0].deals.is_empty() {
                            44.
                        } else {
                            45.
                        };
                    }
                }
                Stage::Turns => unreachable!(),
            },
            Op::River(child) => {
                let (opp, rest) = scratch.split_at_mut(reach[q].len());
                let (own, rest) = rest.split_at_mut(if TRAIN { width } else { 0 });
                let (values, rest) = rest.split_at_mut(out.len());
                out.fill(0.);
                for r in &board.deals {
                    let n = r.hands[p].len();
                    let mut sub = reach;
                    r.project(q, reach[q], opp);
                    sub[q] = &opp[..r.hands[q].len()];
                    if TRAIN {
                        r.project(p, reach[p], own);
                        sub[p] = &own[..n];
                    } else {
                        // Only the width is used; the hero never weights a
                        // fixed-policy or best-response continuation.
                        sub[p] = &reach[p][..n];
                    }
                    let dst = &mut values[..if TRAIN { n } else { 2 * n }];
                    self.walk::<TRAIN>(child, r, bank, sub, dst, rest);
                    scatter::<TRAIN>(r, p, dst, out);
                }
                for v in out {
                    *v /= 44.;
                }
            }
            Op::Act(actor, children) => {
                let seat = *actor;
                let n = children.len();
                let h = reach[seat].len();
                let k = out.len();
                let (r, a, scales) = bank.take(n * h);
                let (probs, rest) = scratch.split_at_mut(n * h);
                let (next, rest) = rest.split_at_mut(h);
                let (values, rest) = rest.split_at_mut(n * k);
                if TRAIN && scales[0] == 0. {
                    // A zero scale denotes a completely empty regret block.
                    let f = 1. / n as f32;
                    if seat == p {
                        probs.fill(f);
                    } else if h != 0 {
                        for row in probs.chunks_exact_mut(h) {
                            for (v, &w) in row.iter_mut().zip(reach[seat]) {
                                *v = w * f;
                            }
                        }
                    }
                } else if TRAIN {
                    policy::<_, true>(r, n, probs, next, (seat != p).then_some(reach[seat]));
                } else {
                    policy::<_, false>(a, n, probs, next, (seat != p).then_some(reach[seat]));
                }
                let mut start = 0;
                if let [Op::Fold(f, lose), Op::Show(pay), ..] = children.as_slice() {
                    debug_assert_eq!(*f, seat);
                    let (fold, others) = values.split_at_mut(k);
                    let call = &mut others[..k];
                    if p == seat {
                        terminal::response(
                            &board.hands[p],
                            &board.hands[q],
                            reach[q],
                            -*lose,
                            *pay,
                            &mut fold[..width],
                            &mut call[..width],
                        );
                    } else {
                        let (ps, tail) = probs.split_at_mut(h);
                        let cs = &mut tail[..h];
                        terminal::fold(
                            &board.hands[p],
                            &board.hands[q],
                            ps,
                            *lose,
                            &mut fold[..width],
                        );
                        terminal::show(
                            &board.hands[p],
                            &board.hands[q],
                            cs,
                            *pay,
                            &mut call[..width],
                        );
                    }
                    if !TRAIN {
                        fold.copy_within(..width, width);
                        call.copy_within(..width, width);
                    }
                    start = 2;
                }
                for (i, child) in children.iter().enumerate().skip(start) {
                    let mut sub = reach;
                    if p != seat {
                        sub[seat] = &probs[i * h..(i + 1) * h];
                    } else if TRAIN && !matches!(child, Op::Fold(..) | Op::Show(_)) {
                        let row = &probs[i * h..(i + 1) * h];
                        for ((v, &w), &s) in next.iter_mut().zip(reach[seat]).zip(row) {
                            *v = w * s;
                        }
                        sub[seat] = next;
                    }
                    self.walk::<TRAIN>(
                        child,
                        board,
                        bank,
                        sub,
                        &mut values[i * k..(i + 1) * k],
                        rest,
                    );
                }
                if matches!(self.stage, Stage::Seed(_)) || k == 0 {
                    return;
                }
                if !TRAIN && seat == p {
                    evaluate_choice(out, values, probs);
                } else if seat == p {
                    if n == 2 {
                        let (left, right) = values.split_at(k);
                        let (u, v) = probs.split_at_mut(k);
                        let w = reach[seat];
                        assert_eq!(right.len(), k);
                        assert_eq!(v.len(), k);
                        assert_eq!(w.len(), k);
                        for i in 0..k {
                            out[i] = left[i] * u[i] + right[i] * v[i];
                            u[i] *= w[i];
                            v[i] *= w[i];
                        }
                    } else {
                        out.fill(0.);
                        for (row, ps) in values.chunks_exact(k).zip(probs.chunks_exact_mut(k)) {
                            for (((v, s), &x), &w) in
                                out.iter_mut().zip(ps).zip(row).zip(reach[seat])
                            {
                                *v += *s * x;
                                *s *= w;
                            }
                        }
                    }
                    // Per-information-set constant factors (own hand weight,
                    // base compatible mass, board probability) cancel during
                    // normalization. Realization along own actions varies.
                    if TRAIN {
                        update(r, a, scales, values, probs, out, self.discount);
                    }
                } else {
                    let (left, right) = values.split_at(k);
                    for ((v, &x), &y) in out.iter_mut().zip(left).zip(right) {
                        *v = x + y;
                    }
                    for row in values[2 * k..].chunks_exact(k) {
                        for (v, &x) in out.iter_mut().zip(row) {
                            *v += x;
                        }
                    }
                }
            }
        }
    }
}
