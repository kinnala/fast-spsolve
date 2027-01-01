//! The matrix entry types: `f64` and `Complex64`.

use crate::kernels::{self, Work};
use num_complex::Complex64;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Sub, SubAssign};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for num_complex::Complex64 {}
}

/// An entry of a matrix, `f64` or [`Complex64`].
///
/// All-zero bytes represent zero for every implementor (buffers are allocated
/// zeroed), which is why the trait is sealed.
pub trait Scalar:
    sealed::Sealed
    + Copy
    + Send
    + Sync
    + PartialEq
    + std::fmt::Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    /// Magnitude used to choose pivots and to measure residuals: |x|, or
    /// |Re x| + |Im x| for complex numbers (as in LAPACK's `izamax`).
    fn mag(self) -> f64;
    fn conj(self) -> Self;
    fn is_finite(self) -> bool;
    /// self * s
    fn scale(self, s: f64) -> Self;
    /// self - a * b, with fused multiply-adds if `FMA` is set.
    #[doc(hidden)]
    fn mul_sub<const FMA: bool>(self, a: Self, b: Self) -> Self;
    /// C (m x n) -= A (m x k) * B (k x n), all column-major.
    ///
    /// # Safety
    /// The pointers must address the stated ranges; C overlaps neither A nor B.
    #[doc(hidden)]
    unsafe fn gemm_sub(
        m: usize, n: usize, k: usize, a: *const Self, lda: usize, b: *const Self, ldb: usize,
        c: *mut Self, ldc: usize, w: &mut Work, par: bool,
    );
    /// C (m x n, m >= n) -= A (m x k) * B (k x n), all column-major, for the
    /// entries on and below the diagonal. Those above it may be overwritten.
    ///
    /// # Safety
    /// As for `gemm_sub`.
    #[doc(hidden)]
    unsafe fn gemm_sub_lower(
        m: usize, n: usize, k: usize, a: *const Self, lda: usize, b: *const Self, ldb: usize,
        c: *mut Self, ldc: usize, w: &mut Work, par: bool,
    ) {
        if n <= 32 {
            return Self::gemm_sub(m, n, k, a, lda, b, ldb, c, ldc, w, par);
        }
        let h = (n / 2).next_multiple_of(16);
        Self::gemm_sub_lower(h, h, k, a, lda, b, ldb, c, ldc, w, par);
        Self::gemm_sub(m - h, h, k, a.add(h), lda, b, ldb, c.add(h), ldc, w, par);
        Self::gemm_sub_lower(m - h, n - h, k, a.add(h), lda, b.add(h * ldb), ldb, c.add(h * ldc + h), ldc, w, par);
    }
}

impl Scalar for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    #[inline(always)]
    fn mag(self) -> f64 {
        self.abs()
    }
    #[inline(always)]
    fn conj(self) -> f64 {
        self
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline(always)]
    fn scale(self, s: f64) -> f64 {
        self * s
    }
    #[inline(always)]
    fn mul_sub<const FMA: bool>(self, a: f64, b: f64) -> f64 {
        if FMA {
            (-a).mul_add(b, self)
        } else {
            self - a * b
        }
    }
    unsafe fn gemm_sub(
        m: usize, n: usize, k: usize, a: *const f64, lda: usize, b: *const f64, ldb: usize,
        c: *mut f64, ldc: usize, w: &mut Work, par: bool,
    ) {
        kernels::gemm_sub_par(m, n, k, a, lda, b, 1, ldb, c, ldc, false, w, par)
    }
    unsafe fn gemm_sub_lower(
        m: usize, n: usize, k: usize, a: *const f64, lda: usize, b: *const f64, ldb: usize,
        c: *mut f64, ldc: usize, w: &mut Work, par: bool,
    ) {
        kernels::gemm_sub_par(m, n, k, a, lda, b, 1, ldb, c, ldc, true, w, par)
    }
}

impl Scalar for Complex64 {
    const ZERO: Complex64 = Complex64::new(0.0, 0.0);
    const ONE: Complex64 = Complex64::new(1.0, 0.0);
    #[inline(always)]
    fn mag(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
    #[inline(always)]
    fn conj(self) -> Complex64 {
        Complex64::new(self.re, -self.im)
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    #[inline(always)]
    fn scale(self, s: f64) -> Complex64 {
        Complex64::new(self.re * s, self.im * s)
    }
    #[inline(always)]
    fn mul_sub<const FMA: bool>(self, a: Complex64, b: Complex64) -> Complex64 {
        Complex64::new(
            self.re.mul_sub::<FMA>(a.re, b.re).mul_sub::<FMA>(-a.im, b.im),
            self.im.mul_sub::<FMA>(a.re, b.im).mul_sub::<FMA>(a.im, b.re),
        )
    }
    unsafe fn gemm_sub(
        m: usize, n: usize, k: usize, a: *const Complex64, lda: usize, b: *const Complex64, ldb: usize,
        c: *mut Complex64, ldc: usize, w: &mut Work, par: bool,
    ) {
        kernels::zgemm_sub_par(m, n, k, a, lda, b, ldb, c, ldc, w, par)
    }
}
