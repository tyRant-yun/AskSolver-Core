#![allow(dead_code)]
use std::{hint::black_box, time::Instant};
struct Count {
    cells: usize,
    rows: usize,
}
#[path = "../../src/cpu/compact/bank.rs"]
mod new;
#[path = "old-bank.rs"]
mod old;

fn run<T: old::Cell + new::Cell, const R: bool>(h: usize, reps: usize) {
    let s: Vec<f32> = (0..3 * h)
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
                let raw = ((i * 42931 % 997) as f32 - 431.) / 37.;
                if R {
                    raw
                } else {
                    raw.abs()
                }
            }
        })
        .collect();
    let reach: Vec<f32> = (0..h).map(|i| (i % 73) as f32 / 73.).collect();
    let mut x = vec![T::default(); 3 * h];
    <T as old::Cell>::store::<R>(&mut x, &s);
    let mut a = vec![0.; 3 * h];
    let mut b = a.clone();
    let mut tmp = vec![0.; h];
    old::policy::<T, R>(&x, 3, &mut a, &mut tmp, Some(&reach));
    new::policy::<T, R>(&x, 3, &mut b, &mut tmp, Some(&reach));
    assert!(a.iter().zip(&b).all(|(l, r)| l.to_bits() == r.to_bits()));
    let mut times = vec![];
    for i in 0..7 {
        let mut old_ns = 0;
        let mut new_ns = 0;
        for first_old in [i % 2 == 0, i % 2 != 0] {
            let start = Instant::now();
            for _ in 0..reps {
                if first_old {
                    old::policy::<T, R>(
                        black_box(&x),
                        3,
                        black_box(&mut a),
                        black_box(&mut tmp),
                        Some(black_box(&reach)),
                    );
                    black_box(&a);
                } else {
                    new::policy::<T, R>(
                        black_box(&x),
                        3,
                        black_box(&mut b),
                        black_box(&mut tmp),
                        Some(black_box(&reach)),
                    );
                    black_box(&b);
                }
            }
            let ns = start.elapsed().as_nanos();
            if first_old {
                old_ns = ns;
            } else {
                new_ns = ns;
            }
        }
        times.push((old_ns, new_ns));
    }
    let mut old_times: Vec<_> = times.iter().map(|v| v.0).collect();
    let mut new_times: Vec<_> = times.iter().map(|v| v.1).collect();
    old_times.sort();
    new_times.sort();
    println!(
        "bits={} regret={} h={} med_old_ns={} med_new_ns={} ratio={:.3} all={:?}",
        std::mem::size_of::<T>() * 8,
        R,
        h,
        old_times[3],
        new_times[3],
        old_times[3] as f64 / new_times[3] as f64,
        times
    );
}
fn main() {
    for h in [381, 515, 1176] {
        run::<u16, true>(h, 5000);
        run::<u16, false>(h, 5000);
        run::<f32, true>(h, 5000);
    }
}
