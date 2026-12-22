//! River rows are stored in strength order, including equal-rank runs.
//! Each sweep visits each opposing hand at most once. A tie contributes zero.
use super::plan::Entry;

#[inline]
pub(super) fn fold(hero: &[Entry], opp: &[Entry], reach: &[f32], pay: f32, out: &mut [f32]) {
    let mut by_card = [0f64; 64];
    let mut sum = 0.;
    for (h, &r) in opp.iter().zip(reach) {
        let [x, y] = h.cards;
        sum += r as f64;
        by_card[x as usize & 63] += r as f64;
        by_card[y as usize & 63] += r as f64;
    }
    for (v, h) in out.iter_mut().zip(hero) {
        let [x, y] = h.cards;
        let overlap = reach.get(h.same as usize).copied().unwrap_or_default() as f64;
        *v = pay * (sum - by_card[x as usize & 63] - by_card[y as usize & 63] + overlap) as f32;
    }
}
#[inline]
pub(super) fn show(hero: &[Entry], opp: &[Entry], reach: &[f32], pay: f32, out: &mut [f32]) {
    sweep(hero, opp, reach, pay, out, None)
}
pub(super) fn response(
    hero: &[Entry],
    opp: &[Entry],
    reach: &[f32],
    lose: f32,
    pay: f32,
    fold: &mut [f32],
    call: &mut [f32],
) {
    sweep(hero, opp, reach, pay, call, Some((lose, fold)))
}
#[inline(always)]
fn sweep(
    hero: &[Entry],
    opp: &[Entry],
    reach: &[f32],
    pay: f32,
    out: &mut [f32],
    fold: Option<(f32, &mut [f32])>,
) {
    let mut by_card = [0f64; 64];
    let mut sum = 0.;
    let mut j = 0;
    for (h, v) in hero.iter().zip(out.iter_mut()) {
        while j < (h.lower as usize) {
            let [x, y] = opp[j].cards;
            let w = reach[j] as f64;
            by_card[x as usize & 63] += w;
            by_card[y as usize & 63] += w;
            sum += w;
            j += 1;
        }
        let [x, y] = h.cards;
        *v = (sum - by_card[x as usize & 63] - by_card[y as usize & 63]) as f32;
    }
    by_card.fill(0.);
    sum = 0.;
    j = opp.len();
    for (h, v) in hero.iter().zip(out).rev() {
        while j > h.upper as usize {
            j -= 1;
            let [x, y] = opp[j].cards;
            let w = reach[j] as f64;
            by_card[x as usize & 63] += w;
            by_card[y as usize & 63] += w;
            sum += w;
        }
        let [x, y] = h.cards;
        *v = pay * (*v - (sum - by_card[x as usize & 63] - by_card[y as usize & 63]) as f32);
    }
    if let Some((amount, dst)) = fold {
        for (h, &r) in opp[..j].iter().zip(reach) {
            let [x, y] = h.cards;
            sum += r as f64;
            by_card[x as usize & 63] += r as f64;
            by_card[y as usize & 63] += r as f64;
        }
        for (v, h) in dst.iter_mut().zip(hero) {
            let [x, y] = h.cards;
            let overlap = reach.get(h.same as usize).copied().unwrap_or_default() as f64;
            *v = amount
                * (sum - by_card[x as usize & 63] - by_card[y as usize & 63] + overlap) as f32;
        }
    }
}
