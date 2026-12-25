//! Triangular solves with the factors, for blocks of right-hand sides.
//!
//! The K values of an unknown are stored next to each other, `[T; K]`, and
//! every entry of the factors is applied to all of them, so a block needs
//! hardly more time than one right-hand side: reading the factors from memory
//! is what takes the time.
//!
//! Disjoint subtrees of fronts are independent and run in parallel, then the
//! fronts above them follow one by one, with their large products split. How
//! the work is divided depends on the factors only, and so do the results.

use crate::lu::{Front, LuFactor};
use crate::scalar::Scalar;
use crate::symbolic::{Symbolic, NONE};
use crate::tree::zeros_lazy;

/// The largest number of right-hand sides solved together.
pub const MAX_BLOCK: usize = 16;
/// Triangles of this order are solved directly.
const TRI: usize = 16;
/// Factors with fewer entries than this are not split into subtrees.
const SPLIT_MIN: usize = 1 << 17;
/// The subtrees have at most 1/PARTS of the entries.
const PARTS: usize = 24;
/// Products with fewer multiply-adds than twice this are not split.
#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
const PAR_MIN: usize = 1 << 17;

/// Some neighbouring subtrees of fronts, solved as one job.
struct Group {
    fronts: std::ops::Range<usize>,
    /// the positions owned by these fronts
    lo: usize,
    hi: usize,
    /// the positions of ancestors that their rows and columns reach
    reach: Vec<usize>,
    /// their own positions that were left to an ancestor by delayed pivots
    delayed: Vec<usize>,
}

pub(crate) struct Plan {
    groups: Vec<Group>,
    /// the fronts outside of the groups
    top: Vec<usize>,
    /// pivots of the fronts before front s
    offset: Vec<usize>,
}

impl Plan {
    pub fn new<T>(sym: &Symbolic, fronts: &[Front<T>]) -> Plan {
        let ns = fronts.len();
        let size = |f: &Front<T>| f.l.len() + f.u.len();
        let mut offset = vec![0];
        let mut sub: Vec<usize> = fronts.iter().map(size).collect();
        let mut first: Vec<usize> = (0..ns).collect(); // first front of each subtree
        for s in 0..ns {
            offset.push(offset[s] + fronts[s].np);
            let p = sym.sn_parent[s];
            if p != NONE {
                sub[p] += sub[s];
                first[p] = first[p].min(first[s]);
            }
        }
        let total: usize = fronts.iter().map(size).sum();
        let limit = if total < SPLIT_MIN { 0 } else { total / PARTS };
        let mut top: Vec<usize> = (0..ns).filter(|&s| sub[s] > limit || limit == 0).collect();
        // the largest subtrees below the top fronts, neighbours joined up to the limit
        let mut groups: Vec<(usize, usize, usize)> = vec![]; // first, last, entries
        for s in 0..ns {
            let p = sym.sn_parent[s];
            if limit == 0 || sub[s] > limit || (p != NONE && sub[p] <= limit) {
                continue;
            }
            match groups.last_mut() {
                Some(g) if g.1 + 1 == first[s] && g.2 + sub[s] <= limit => (g.1, g.2) = (s, g.2 + sub[s]),
                _ => groups.push((first[s], s, sub[s])),
            }
        }
        if groups.len() < 2 {
            groups.clear();
            top = (0..ns).collect();
        }
        let groups = groups
            .into_iter()
            .map(|(a, b, _)| {
                let hi = sym.sn_start[b + 1];
                let mut reach: Vec<usize> = (a..=b)
                    .filter(|&s| sym.sn_parent[s] == NONE || sym.sn_parent[s] > b)
                    .flat_map(|s| fronts[s].rows[fronts[s].np..].iter().chain(&fronts[s].cols[fronts[s].np..]))
                    .copied()
                    .collect();
                reach.sort_unstable();
                reach.dedup();
                let above = reach.split_off(reach.partition_point(|&r| r < hi));
                Group { fronts: a..b + 1, lo: sym.sn_start[a], hi, reach: above, delayed: reach }
            })
            .collect();
        Plan { groups, top, offset }
    }
}

/// Values per vector in the products for wide blocks. The compiler reliably
/// turns loops over this many values into vector instructions if they work on
/// local arrays, which it does not do for loops over all K values.
const W: usize = 4;

/// The g-th group of W values.
#[inline(always)]
fn group<T: Scalar, const K: usize>(x: &[T; K], g: usize) -> [T; W] {
    let x = &x[g * W..g * W + W];
    [x[0], x[1], x[2], x[3]]
}

/// v - a x
#[inline(always)]
fn axpy<T: Scalar, const FMA: bool>(mut v: [T; W], a: T, x: &[T; W]) -> [T; W] {
    for r in 0..W {
        v[r] = v[r].mul_sub::<FMA>(a, x[r]);
    }
    v
}

/// y - a x for whole rows
#[inline(always)]
fn axpy_row<T: Scalar, const K: usize, const FMA: bool>(y: &mut [T; K], a: T, x: &[T; K]) {
    if K >= W {
        for g in 0..K / W {
            let v = axpy::<T, FMA>(group(y, g), a, &group(x, g));
            y[g * W..g * W + W].copy_from_slice(&v);
        }
    } else {
        for r in 0..K {
            y[r] = y[r].mul_sub::<FMA>(a, x[r]);
        }
    }
}

/// Define a function that is compiled for AVX-512, AVX2 and the baseline, and
/// picks the version for this CPU when called.
macro_rules! simd {
    ($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),*) $body:block) => {
        $(#[$doc])*
        #[inline]
        fn $name<T: Scalar, const K: usize>($($arg: $ty),*) {
            #[inline(always)]
            fn body<T: Scalar, const K: usize, const FMA: bool>($($arg: $ty),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
                unsafe fn avx512<T: Scalar, const K: usize>($($arg: $ty),*) {
                    body::<T, K, true>($($arg),*)
                }
                #[target_feature(enable = "avx2,fma")]
                unsafe fn avx2<T: Scalar, const K: usize>($($arg: $ty),*) {
                    body::<T, K, true>($($arg),*)
                }
                // SAFETY: called only if the CPU has these features
                if crate::kernels::has_avx512() {
                    return unsafe { avx512::<T, K>($($arg),*) };
                }
                if crate::kernels::has_avx2_fma() {
                    return unsafe { avx2::<T, K>($($arg),*) };
                }
            }
            body::<T, K, { cfg!(target_arch = "aarch64") }>($($arg),*)
        }
    };
}

simd! {
    /// y[i] -= sum_p a[i + p * lda] x[p]
    fn product(y: &mut [[T; K]], x: &[[T; K]], a: &[T], lda: usize) {
        let m = y.len();
        if m == 0 {
            return;
        }
        let mut p = 0;
        while K >= W && p + 8 <= x.len() {
            let a: [&[T]; 8] = std::array::from_fn(|e| &a[(p + e) * lda..(p + e) * lda + m]);
            for g in 0..K / W {
                let x: [[T; W]; 8] = std::array::from_fn(|e| group(&x[p + e], g));
                for (i, y) in y.iter_mut().enumerate() {
                    let mut v = group(y, g);
                    v = axpy::<T, FMA>(v, a[0][i], &x[0]);
                    v = axpy::<T, FMA>(v, a[1][i], &x[1]);
                    v = axpy::<T, FMA>(v, a[2][i], &x[2]);
                    v = axpy::<T, FMA>(v, a[3][i], &x[3]);
                    v = axpy::<T, FMA>(v, a[4][i], &x[4]);
                    v = axpy::<T, FMA>(v, a[5][i], &x[5]);
                    v = axpy::<T, FMA>(v, a[6][i], &x[6]);
                    v = axpy::<T, FMA>(v, a[7][i], &x[7]);
                    y[g * W..g * W + W].copy_from_slice(&v);
                }
            }
            p += 8;
        }
        while p + 4 <= x.len() {
            let [x0, x1, x2, x3] = [x[p], x[p + 1], x[p + 2], x[p + 3]];
            let a = &a[p * lda..];
            let (a0, a1, a2, a3) = (&a[..m], &a[lda..lda + m], &a[2 * lda..2 * lda + m], &a[3 * lda..3 * lda + m]);
            for i in 0..m {
                let mut v = y[i];
                for r in 0..K {
                    v[r] = v[r]
                        .mul_sub::<FMA>(a0[i], x0[r])
                        .mul_sub::<FMA>(a1[i], x1[r])
                        .mul_sub::<FMA>(a2[i], x2[r])
                        .mul_sub::<FMA>(a3[i], x3[r]);
                }
                y[i] = v;
            }
            p += 4;
        }
        for (p, x) in x.iter().enumerate().skip(p) {
            for (y, &a) in y.iter_mut().zip(&a[p * lda..p * lda + m]) {
                axpy_row::<T, K, FMA>(y, a, x);
            }
        }
    }
}

simd! {
    /// y[j] -= sum_p a[p + j * lda] x[p]
    fn product_transposed(y: &mut [[T; K]], x: &[[T; K]], a: &[T], lda: usize) {
        /// running sums per column: enough to keep the multiply-add units busy
        const LANES: usize = 8;
        let m = x.len();
        if m == 0 {
            return;
        }
        for (j, y) in y.iter_mut().enumerate() {
            let a = &a[j * lda..j * lda + m];
            if K >= W {
                for g in 0..K / W {
                    let mut s = [[T::ZERO; W]; 4];
                    let ((xs, x_rest), (us, a_rest)) = (x.as_chunks::<4>(), a.as_chunks::<4>());
                    for (x, a) in xs.iter().zip(us) {
                        s[0] = axpy::<T, FMA>(s[0], a[0], &group(&x[0], g));
                        s[1] = axpy::<T, FMA>(s[1], a[1], &group(&x[1], g));
                        s[2] = axpy::<T, FMA>(s[2], a[2], &group(&x[2], g));
                        s[3] = axpy::<T, FMA>(s[3], a[3], &group(&x[3], g));
                    }
                    let mut v = group(y, g);
                    for (x, &a) in x_rest.iter().zip(a_rest) {
                        v = axpy::<T, FMA>(v, a, &group(x, g));
                    }
                    for r in 0..W {
                        y[g * W + r] = v[r] + ((s[0][r] + s[1][r]) + (s[2][r] + s[3][r]));
                    }
                }
                continue;
            }
            let mut sums = [[T::ZERO; K]; LANES];
            let ((xs, x_rest), (us, a_rest)) = (x.as_chunks::<LANES>(), a.as_chunks::<LANES>());
            for (x, a) in xs.iter().zip(us) {
                for l in 0..LANES {
                    for r in 0..K {
                        sums[l][r] = sums[l][r].mul_sub::<FMA>(a[l], x[l][r]);
                    }
                }
            }
            for (x, &a) in x_rest.iter().zip(a_rest) {
                axpy_row::<T, K, FMA>(y, a, x);
            }
            for s in &sums {
                for r in 0..K {
                    y[r] += s[r];
                }
            }
        }
    }
}

simd! {
    /// x <- L^-1 x with the unit lower triangle of `a`
    fn lower(x: &mut [[T; K]], a: &[T], lda: usize) {
        for q in 0..x.len() {
            let (xq, col) = (x[q], &a[q * lda..]);
            for i in q + 1..x.len() {
                axpy_row::<T, K, FMA>(&mut x[i], col[i], &xq);
            }
        }
    }
}

simd! {
    /// x <- U^-1 x with the upper triangle of `a`
    fn upper(x: &mut [[T; K]], a: &[T], lda: usize) {
        for q in (0..x.len()).rev() {
            let col = &a[q * lda..];
            let xq = x[q].map(|v| v / col[q]);
            x[q] = xq;
            for i in 0..q {
                axpy_row::<T, K, FMA>(&mut x[i], col[i], &xq);
            }
        }
    }
}

simd! {
    /// x <- U^-T x
    fn upper_transposed(x: &mut [[T; K]], a: &[T], lda: usize) {
        for q in 0..x.len() {
            let col = &a[q * lda..];
            let mut v = x[q];
            for i in 0..q {
                axpy_row::<T, K, FMA>(&mut v, col[i], &x[i]);
            }
            x[q] = v.map(|v| v / col[q]);
        }
    }
}

simd! {
    /// x <- L^-T x
    fn lower_transposed(x: &mut [[T; K]], a: &[T], lda: usize) {
        for q in (0..x.len()).rev() {
            let col = &a[q * lda..];
            let mut v = x[q];
            for i in q + 1..x.len() {
                axpy_row::<T, K, FMA>(&mut v, col[i], &x[i]);
            }
            x[q] = v;
        }
    }
}

/// The column-compressed matrix of a residual.
#[derive(Clone, Copy)]
pub struct Matrix<'a, T> {
    pub ptr: &'a [usize],
    pub idx: &'a [usize],
    pub vals: &'a [T],
}

simd! {
    /// r -= A x and size += |A| |x|, or the same with A^T
    fn residual_rows(r: &mut [[T; K]], size: &mut [[f64; K]], x: &[[T; K]], a: Matrix<T>, transposed: bool) {
        for j in 0..x.len() {
            for (&i, &v) in a.idx[a.ptr[j]..a.ptr[j + 1]].iter().zip(&a.vals[a.ptr[j]..a.ptr[j + 1]]) {
                let (to, from) = if transposed { (j, i) } else { (i, j) };
                let (x, m) = (&x[from], v.mag());
                axpy_row::<T, K, FMA>(&mut r[to], v, x);
                axpy_row::<f64, K, FMA>(&mut size[to], -m, &x.map(T::mag));
            }
        }
    }
}

/// r = b - A x (or b - A^T x) for k interleaved columns, and |A| |x| + |b|.
pub fn residual<T: Scalar>(b: &[T], x: &[T], k: usize, a: Matrix<T>, transposed: bool) -> (Vec<T>, Vec<f64>) {
    fn fixed<T: Scalar, const K: usize>(r: &mut [T], size: &mut [f64], x: &[T], a: Matrix<T>, transposed: bool) {
        residual_rows(r.as_chunks_mut::<K>().0, size.as_chunks_mut::<K>().0, x.as_chunks::<K>().0, a, transposed)
    }
    let (mut r, mut size) = (b.to_vec(), b.iter().map(|b| b.mag()).collect::<Vec<f64>>());
    match k {
        1 => fixed::<T, 1>(&mut r, &mut size, x, a, transposed),
        2 => fixed::<T, 2>(&mut r, &mut size, x, a, transposed),
        4 => fixed::<T, 4>(&mut r, &mut size, x, a, transposed),
        8 => fixed::<T, 8>(&mut r, &mut size, x, a, transposed),
        16 => fixed::<T, 16>(&mut r, &mut size, x, a, transposed),
        _ => {
            for j in 0..a.ptr.len() - 1 {
                for p in a.ptr[j]..a.ptr[j + 1] {
                    let (to, from) = if transposed { (j, a.idx[p]) } else { (a.idx[p], j) };
                    for c in 0..k {
                        let x = x[from * k + c];
                        r[to * k + c] -= a.vals[p] * x;
                        size[to * k + c] += a.vals[p].mag() * x.mag();
                    }
                }
            }
        }
    }
    (r, size)
}

/// The products for real numbers and blocks of 8 or 16, about twice as fast as
/// what the compiler makes of the portable code.
#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::any::TypeId;
    use std::arch::x86_64::*;

    /// Returns false if the types or the CPU are not suited.
    pub fn multiply<T: 'static, const K: usize>(y: &mut [[T; K]], x: &[[T; K]], a: &[T], lda: usize, transposed: bool) -> bool {
        if !matches!(K, 8 | 16) || TypeId::of::<T>() != TypeId::of::<f64>() || !crate::kernels::has_avx512() {
            return false;
        }
        let (m, n) = (y.len(), x.len());
        if m == 0 || n == 0 {
            return true;
        }
        let last = if transposed { (m - 1) * lda + n } else { (n - 1) * lda + m };
        assert!(last <= a.len());
        let (y, x, a) = (y.as_mut_ptr() as *mut f64, x.as_ptr() as *const f64, a.as_ptr() as *const f64);
        // SAFETY: T is f64, the CPU has AVX-512, and all of `a` that the
        // products read lies before `last`
        unsafe {
            match (transposed, K) {
                (false, 8) => product::<1>(y, m, x, n, a, lda),
                (false, _) => product::<2>(y, m, x, n, a, lda),
                (true, 8) => product_transposed::<1>(y, m, x, n, a, lda),
                (true, _) => product_transposed::<2>(y, m, x, n, a, lda),
            }
        }
        true
    }

    /// G vectors per row; `product_step` applies E sources at a time
    #[target_feature(enable = "avx512f")]
    unsafe fn product<const G: usize>(y: *mut f64, m: usize, x: *const f64, n: usize, a: *const f64, lda: usize) {
        let mut p = 0;
        while p + 8 <= n {
            product_step::<G, 8>(y, m, x.add(p * G * 8), a.add(p * lda), lda);
            p += 8;
        }
        while p < n {
            product_step::<G, 1>(y, m, x.add(p * G * 8), a.add(p * lda), lda);
            p += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn product_step<const G: usize, const E: usize>(y: *mut f64, m: usize, x: *const f64, a: *const f64, lda: usize) {
        let mut xs = [[_mm512_setzero_pd(); G]; E];
        for e in 0..E {
            for g in 0..G {
                xs[e][g] = _mm512_loadu_pd(x.add((e * G + g) * 8));
            }
        }
        for i in 0..m {
            for g in 0..G {
                let c = y.add((i * G + g) * 8);
                let mut v = _mm512_loadu_pd(c);
                for e in 0..E {
                    v = _mm512_fnmadd_pd(_mm512_set1_pd(*a.add(i + e * lda)), xs[e][g], v);
                }
                _mm512_storeu_pd(c, v);
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn product_transposed<const G: usize>(y: *mut f64, m: usize, x: *const f64, n: usize, a: *const f64, lda: usize) {
        let mut j = 0;
        while j + 8 <= m {
            transposed_step::<G, 8>(y.add(j * G * 8), x, n, a.add(j * lda), lda);
            j += 8;
        }
        while j < m {
            transposed_step::<G, 1>(y.add(j * G * 8), x, n, a.add(j * lda), lda);
            j += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn transposed_step<const G: usize, const E: usize>(y: *mut f64, x: *const f64, n: usize, a: *const f64, lda: usize) {
        let mut v = [[_mm512_setzero_pd(); G]; E];
        for e in 0..E {
            for g in 0..G {
                v[e][g] = _mm512_loadu_pd(y.add((e * G + g) * 8));
            }
        }
        for p in 0..n {
            for g in 0..G {
                let xp = _mm512_loadu_pd(x.add((p * G + g) * 8));
                for e in 0..E {
                    v[e][g] = _mm512_fnmadd_pd(_mm512_set1_pd(*a.add(p + e * lda)), xp, v[e][g]);
                }
            }
        }
        for e in 0..E {
            for g in 0..G {
                _mm512_storeu_pd(y.add((e * G + g) * 8), v[e][g]);
            }
        }
    }
}

/// `product` or `product_transposed`; large ones are split over y. Every y[i]
/// receives the same operations either way.
fn multiply<T: Scalar, const K: usize>(y: &mut [[T; K]], x: &[[T; K]], a: &[T], lda: usize, transposed: bool) {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if y.len() * x.len() * K >= 2 * PAR_MIN && y.len() >= 2 && crate::pool::threads() > 1 {
        let h = y.len() / 2;
        let (y1, y2) = y.split_at_mut(h);
        let a2 = &a[if transposed { h * lda } else { h }..];
        rayon::join(|| multiply(y1, x, a, lda, transposed), || multiply(y2, x, a2, lda, transposed));
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx512::multiply(y, x, a, lda, transposed) {
        return;
    }
    if transposed {
        product_transposed(y, x, a, lda)
    } else {
        product(y, x, a, lda)
    }
}

/// Split a triangle, a multiple of `TRI` first; `None` if it is small.
fn halves(n: usize) -> Option<usize> {
    (n > TRI).then(|| (n / 2).next_multiple_of(TRI).min(n - 1))
}

fn solve_lower<T: Scalar, const K: usize>(x: &mut [[T; K]], a: &[T], lda: usize) {
    let Some(h) = halves(x.len()) else { return lower(x, a, lda) };
    let (x1, x2) = x.split_at_mut(h);
    solve_lower(x1, a, lda);
    multiply(x2, x1, &a[h..], lda, false);
    solve_lower(x2, &a[h * lda + h..], lda);
}

fn solve_upper<T: Scalar, const K: usize>(x: &mut [[T; K]], a: &[T], lda: usize) {
    let Some(h) = halves(x.len()) else { return upper(x, a, lda) };
    let (x1, x2) = x.split_at_mut(h);
    solve_upper(x2, &a[h * lda + h..], lda);
    multiply(x1, x2, &a[h * lda..], lda, false);
    solve_upper(x1, a, lda);
}

fn solve_upper_transposed<T: Scalar, const K: usize>(x: &mut [[T; K]], a: &[T], lda: usize) {
    let Some(h) = halves(x.len()) else { return upper_transposed(x, a, lda) };
    let (x1, x2) = x.split_at_mut(h);
    solve_upper_transposed(x1, a, lda);
    multiply(x2, x1, &a[h * lda..], lda, true);
    solve_upper_transposed(x2, &a[h * lda + h..], lda);
}

fn solve_lower_transposed<T: Scalar, const K: usize>(x: &mut [[T; K]], a: &[T], lda: usize) {
    let Some(h) = halves(x.len()) else { return lower_transposed(x, a, lda) };
    let (x1, x2) = x.split_at_mut(h);
    solve_lower_transposed(x2, &a[h * lda + h..], lda);
    multiply(x1, x2, &a[h..], lda, true);
    solve_lower_transposed(x1, a, lda);
}

impl<T: Scalar> Front<T> {
    /// First half of a solve: `y` holds the right-hand side at the positions
    /// from `lo` on and is updated, `w` receives the values at the pivots.
    fn forward<const K: usize>(&self, y: &mut [[T; K]], lo: usize, w: &mut [[T; K]], t: &mut Vec<[T; K]>, transposed: bool) {
        let (np, nf) = (self.np, self.nf);
        let idx = if transposed { &self.cols } else { &self.rows };
        for (w, &i) in w.iter_mut().zip(idx) {
            *w = y[i - lo];
        }
        if transposed {
            solve_upper_transposed(w, &self.l, nf);
        } else {
            solve_lower(w, &self.l, nf);
        }
        if np == nf {
            return;
        }
        t.clear();
        t.extend(idx[np..].iter().map(|&i| y[i - lo]));
        if transposed {
            multiply(t, w, &self.u, np, true);
        } else if np > 0 {
            multiply(t, w, &self.l[np..], nf, false);
        }
        for (t, &i) in t.iter().zip(&idx[np..]) {
            y[i - lo] = *t;
        }
    }

    /// Second half: `w` holds the values at the pivots.
    ///
    /// # Safety
    /// `x` must address all n unknowns. This reads those of the ancestors and
    /// writes those of the pivots of this front, which no other thread may use.
    unsafe fn backward<const K: usize>(&self, x: *mut [T; K], w: &mut [[T; K]], t: &mut Vec<[T; K]>, transposed: bool) {
        let (np, nf) = (self.np, self.nf);
        if np == 0 {
            return;
        }
        let idx = if transposed { &self.rows } else { &self.cols };
        if np < nf {
            t.clear();
            t.extend(idx[np..].iter().map(|&i| *x.add(i)));
            if transposed {
                multiply(w, t, &self.l[np..], nf, true);
            } else {
                multiply(w, t, &self.u, np, false);
            }
        }
        if transposed {
            solve_lower_transposed(w, &self.l, nf);
        } else {
            solve_upper(w, &self.l, nf);
        }
        for (w, &i) in w.iter().zip(idx) {
            *x.add(i) = *w;
        }
    }
}

/// Zeros; the memory is touched only where it is used.
fn zeros<T: Scalar, const K: usize>(len: usize) -> Vec<[T; K]> {
    let mut v = std::mem::ManuallyDrop::new(zeros_lazy::<T>(len * K).expect("not enough memory for the solution"));
    if len == 0 {
        return vec![];
    }
    // SAFETY: an allocation of exactly len * K values, i.e. len arrays
    unsafe { Vec::from_raw_parts(v.as_mut_ptr() as *mut [T; K], len, len) }
}

/// Run the jobs, in parallel if there are threads for it.
fn run_jobs<J: Send, R: Send>(jobs: Vec<J>, f: impl Fn(J) -> R + Sync + Send) -> Vec<R> {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if crate::pool::threads() > 1 && jobs.len() > 1 {
        use rayon::prelude::*;
        return jobs.into_par_iter().with_max_len(1).map(f).collect();
    }
    jobs.into_iter().map(f).collect()
}

struct Shared<P>(*mut P);
unsafe impl<P: Send> Send for Shared<P> {}
unsafe impl<P: Send> Sync for Shared<P> {}
impl<P> Shared<P> {
    fn get(&self) -> *mut P {
        self.0
    }
}

impl<T: Scalar> LuFactor<T> {
    /// Solve for `k <= MAX_BLOCK` right-hand sides at once, with A or with
    /// A^T. `b` and the result are interleaved: the k values of unknown i are
    /// `b[i * k..][..k]`.
    pub fn solve_block(&self, b: &[T], k: usize, transposed: bool) -> Vec<T> {
        match k {
            0 => vec![],
            1 => self.solve_k::<1>(b, k, transposed),
            2 => self.solve_k::<2>(b, k, transposed),
            3..=4 => self.solve_k::<4>(b, k, transposed),
            5..=8 => self.solve_k::<8>(b, k, transposed),
            _ => self.solve_k::<MAX_BLOCK>(b, k, transposed),
        }
    }

    /// `solve_block` with the block filled up to K columns.
    fn solve_k<const K: usize>(&self, b: &[T], k: usize, transposed: bool) -> Vec<T> {
        assert!(k <= K && b.len() == self.sym.n * k);
        let (order, plan) = (&self.sym.order, &self.plan);
        let n = self.sym.n;
        let mut y = zeros::<T, K>(n);
        for (y, &i) in y.iter_mut().zip(order) {
            y[..k].copy_from_slice(&b[i * k..(i + 1) * k]);
        }
        let mut w = zeros::<T, K>(n);

        // Every group works on a copy of its part of y. What it subtracts from
        // the unknowns of its ancestors is collected in the zeros behind it.
        let y_all = &y;
        let locals = run_jobs(self.parts(&mut w), |(g, w)| {
            let mut local = zeros::<T, K>(n - g.lo);
            local[..g.hi - g.lo].copy_from_slice(&y_all[g.lo..g.hi]);
            let mut t = vec![];
            for s in g.fronts.clone() {
                let w = &mut w[plan.offset[s] - plan.offset[g.fronts.start]..][..self.fronts[s].np];
                self.fronts[s].forward(&mut local, g.lo, w, &mut t, transposed);
            }
            local
        });
        for (g, local) in plan.groups.iter().zip(locals) {
            for &i in &g.delayed {
                y[i] = local[i - g.lo];
            }
            for &i in &g.reach {
                for r in 0..K {
                    y[i][r] += local[i - g.lo][r];
                }
            }
        }
        let mut t = vec![];
        for &s in &plan.top {
            let w = &mut w[plan.offset[s]..plan.offset[s + 1]];
            self.fronts[s].forward(&mut y, 0, w, &mut t, transposed);
        }

        let mut x = y;
        for &s in plan.top.iter().rev() {
            let w = &mut w[plan.offset[s]..plan.offset[s + 1]];
            // SAFETY: x has n elements and nothing else uses it
            unsafe { self.fronts[s].backward(x.as_mut_ptr(), w, &mut t, transposed) };
        }
        let xp = Shared(x.as_mut_ptr());
        run_jobs(self.parts(&mut w), |(g, w)| {
            let mut t = vec![];
            for s in g.fronts.clone().rev() {
                let w = &mut w[plan.offset[s] - plan.offset[g.fronts.start]..][..self.fronts[s].np];
                // SAFETY: a group writes the unknowns pivoted in its fronts, and
                // besides these reads only those of the top fronts
                unsafe { self.fronts[s].backward(xp.get(), w, &mut t, transposed) };
            }
        });

        let mut out = vec![T::ZERO; n * k];
        for (x, &i) in x.iter().zip(order) {
            out[i * k..(i + 1) * k].copy_from_slice(&x[..k]);
        }
        out
    }

    /// The groups, each with the part of `w` that belongs to its pivots.
    fn parts<'a, W>(&'a self, w: &'a mut [W]) -> Vec<(&'a Group, &'a mut [W])> {
        let (mut rest, mut at) = (w, 0);
        let offset = &self.plan.offset;
        let cut = |g: &'a Group| {
            let (a, b) = (offset[g.fronts.start], offset[g.fronts.end]);
            let (part, tail) = std::mem::take(&mut rest)[a - at..].split_at_mut(b - a);
            (rest, at) = (tail, b);
            (g, part)
        };
        self.plan.groups.iter().map(cut).collect()
    }
}
