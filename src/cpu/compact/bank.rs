//! One scale per decision and per quantity. No global quantization state.
pub(super) trait Cell: Copy + Default + Send + Sync {
    const ONE: Self;
    fn write_code(self, w: &mut impl std::io::Write) -> std::io::Result<()>;
    fn read<const REGRET: bool>(self) -> f32;
    fn store<const REGRET: bool>(dst: &mut [Self], src: &[f32]) -> f32;
}
impl Cell for f32 {
    const ONE: Self = 1.0;
    #[inline]
    fn write_code(self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(&self.to_le_bytes())
    }
    #[inline(always)]
    fn read<const R: bool>(self) -> f32 {
        self
    }
    fn store<const R: bool>(dst: &mut [Self], src: &[f32]) -> f32 {
        dst.copy_from_slice(src);
        1.
    }
}
macro_rules! packed {
    ($word:ty, $signed:ty) => {
        impl Cell for $word {
            const ONE: Self = 1;
            #[inline]
            fn write_code(self, w: &mut impl std::io::Write) -> std::io::Result<()> {
                w.write_all(&self.to_le_bytes())
            }
            #[inline(always)]
            fn read<const R: bool>(self) -> f32 {
                if R {
                    self as $signed as f32
                } else {
                    self as f32
                }
            }
            #[inline]
            fn store<const R: bool>(dst: &mut [Self], src: &[f32]) -> f32 {
                // Positive float bit patterns are ordered by unsigned magnitude.
                let bits = src.iter().fold(0u32, |m, v| m.max(v.abs().to_bits()));
                let peak = f32::from_bits(bits);
                assert!(peak.is_finite());
                let levels = if R {
                    <$signed>::MAX as f32
                } else {
                    <$word>::MAX as f32
                };
                if peak == 0. {
                    dst.fill(0);
                    return 0.;
                }
                let scale = (peak / levels).max(f32::MIN_POSITIVE * 16.);
                let inv = scale.recip();
                // In this binade the spacing is one. Round to nearest even and
                // retain the low bits (signed for regret, unsigned for average).
                for (d, &v) in dst.iter_mut().zip(src) {
                    *d = (12582912.0 + v * inv).to_bits() as $word;
                }
                scale
            }
        }
    };
}
packed!(u8, i8);
packed!(u16, i16);

fn zeroed<T: Copy + Default>(n: usize) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| "memory-limit: cannot reserve resident bank")?;
    v.resize(n, T::default());
    Ok(v)
}
pub(super) struct Bank<T> {
    pub regret: Vec<T>,
    pub average: Vec<T>,
    pub scales: Vec<[f32; 2]>,
}
impl<T: Cell> Bank<T> {
    pub fn new(count: super::Count) -> Result<Self, String> {
        Ok(Self {
            regret: zeroed(count.cells)?,
            average: zeroed(count.cells)?,
            scales: zeroed(count.rows)?,
        })
    }
    pub fn cursor(&mut self) -> Cursor<'_, T> {
        Cursor {
            r: &mut self.regret,
            a: &mut self.average,
            s: &mut self.scales,
        }
    }
}
pub(super) struct Cursor<'a, T> {
    r: &'a mut [T],
    a: &'a mut [T],
    s: &'a mut [[f32; 2]],
}
impl<'a, T> Cursor<'a, T> {
    #[inline]
    pub fn take(&mut self, len: usize) -> (&'a mut [T], &'a mut [T], &'a mut [f32; 2]) {
        let (r, rr) = std::mem::take(&mut self.r).split_at_mut(len);
        let (a, aa) = std::mem::take(&mut self.a).split_at_mut(len);
        let (s, ss) = std::mem::take(&mut self.s).split_first_mut().unwrap();
        self.r = rr;
        self.a = aa;
        self.s = ss;
        (r, a, s)
    }
    pub fn check(self) {
        assert!(self.r.is_empty() && self.a.is_empty() && self.s.is_empty());
    }
}
#[inline(always)]
fn pos(v: f32) -> f32 {
    if v > 0. {
        v
    } else {
        0.
    }
}
#[inline]
pub(super) fn policy<T: Cell, const R: bool>(
    x: &[T],
    n: usize,
    out: &mut [f32],
    tmp: &mut [f32],
    reach: Option<&[f32]>,
) {
    let h = x.len() / n;
    if h == 0 {
        return;
    }
    // Both banks are normalized row-wise, so their scale divides out.
    if n == 2 && reach.is_some() {
        let (u, v) = x.split_at(h);
        let (a, b) = out.split_at_mut(h);
        let w = reach.unwrap();
        assert_eq!(h, a.len());
        assert_eq!(h, b.len());
        assert_eq!(h, w.len());
        assert_eq!(h, v.len());
        for i in 0..h {
            let l = pos(u[i].read::<R>());
            let r = pos(v[i].read::<R>());
            let sum = l + r;
            let p = if sum > 0. { l / sum } else { 0.5 };
            a[i] = p * w[i];
            b[i] = (1. - p) * w[i];
        }
    } else if n == 2 {
        let (u, v) = x.split_at(h);
        let (a, b) = out.split_at_mut(h);
        for (((s, t), y), z) in a.iter_mut().zip(b).zip(u).zip(v) {
            let l = pos(y.read::<R>());
            let r = pos(z.read::<R>());
            let sum = l + r;
            let p = if sum > 0. { l / sum } else { 0.5 };
            *s = p;
            *t = 1. - p;
        }
    } else if n == 3 {
        let (a, tail) = out.split_at_mut(h);
        let (b, c) = tail.split_at_mut(h);
        let (x, tail) = x.split_at(h);
        let (y, z) = tail.split_at(h);
        assert_eq!(c.len(), h);
        assert_eq!(z.len(), h);
        // Keep the same normalization and multiplication order; when
        // propagating opponent reach, avoid rereading and rewriting all
        // three already normalized rows.
        if let Some(weights) = reach {
            assert_eq!(weights.len(), h);
            for i in 0..h {
                let u = pos(x[i].read::<R>());
                let v = pos(y[i].read::<R>());
                let w = pos(z[i].read::<R>());
                let sum = u + v + w;
                let inv = sum.recip();
                let weight = weights[i];
                a[i] = (if sum > 0. { u * inv } else { 1. / 3. }) * weight;
                b[i] = (if sum > 0. { v * inv } else { 1. / 3. }) * weight;
                c[i] = (if sum > 0. { w * inv } else { 1. / 3. }) * weight;
            }
        } else {
            for i in 0..h {
                let u = pos(x[i].read::<R>());
                let v = pos(y[i].read::<R>());
                let w = pos(z[i].read::<R>());
                let sum = u + v + w;
                let inv = sum.recip();
                a[i] = if sum > 0. { u * inv } else { 1. / 3. };
                b[i] = if sum > 0. { v * inv } else { 1. / 3. };
                c[i] = if sum > 0. { w * inv } else { 1. / 3. };
            }
        }
    } else {
        let total = &mut tmp[..h];
        total.fill(0.);
        for (dst, src) in out.chunks_exact_mut(h).zip(x.chunks_exact(h)) {
            for ((d, v), s) in dst.iter_mut().zip(src).zip(total.iter_mut()) {
                *d = pos(v.read::<R>());
                *s += *d;
            }
        }
        for s in total.iter_mut() {
            *s = if *s > 0. { s.recip() } else { 0. };
        }
        if let Some(weights) = reach {
            for dst in out.chunks_exact_mut(h) {
                for ((d, &s), &w) in dst.iter_mut().zip(total.iter()).zip(weights) {
                    *d = if s > 0. {
                        *d * s * w
                    } else {
                        w * (1. / n as f32)
                    };
                }
            }
            return;
        }
        for dst in out.chunks_exact_mut(h) {
            for (d, &s) in dst.iter_mut().zip(total.iter()) {
                *d = if s > 0. { *d * s } else { 1. / n as f32 };
            }
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct Discount {
    pub positive: f32,
    pub history: f32,
}
impl Discount {
    pub fn at(t: usize) -> Self {
        let k = t as f64;
        let w = k * k.sqrt();
        Self {
            positive: (w / (1. + w)) as f32,
            history: (k / (k + 1.)).powi(3) as f32,
        }
    }
}
pub(super) fn update<T: Cell>(
    r: &mut [T],
    a: &mut [T],
    scales: &mut [f32; 2],
    actions: &mut [f32],
    weights: &mut [f32],
    value: &[f32],
    discount: Discount,
) {
    let width = value.len();
    if discount.history == 0. || scales == &[0., 0.] {
        for row in actions.chunks_exact_mut(width) {
            for (v, &baseline) in row.iter_mut().zip(value) {
                *v -= baseline;
            }
        }
        scales[0] = T::store::<true>(r, actions);
        scales[1] = T::store::<false>(a, weights);
        return;
    }
    let above = scales[0] * discount.positive;
    let below = scales[0] * 0.5;
    for (row, bank) in actions.chunks_exact_mut(width).zip(r.chunks_exact(width)) {
        for ((v, old), &baseline) in row.iter_mut().zip(bank).zip(value) {
            let previous = old.read::<true>();
            *v = (*v - baseline) + previous * if previous > 0. { above } else { below };
        }
    }
    scales[0] = T::store::<true>(r, actions);
    let carry = discount.history * scales[1];
    for (w, old) in weights.iter_mut().zip(a.iter()) {
        *w += old.read::<false>() * carry;
    }
    scales[1] = T::store::<false>(a, weights);
}
