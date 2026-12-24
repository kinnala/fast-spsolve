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
    /// C (m x n) -= A (m x k) * B (k x n), all column-major.
    ///
    /// # Safety
    /// The pointers must address the stated ranges; C overlaps neither A nor B.
    #[doc(hidden)]
    unsafe fn gemm_sub(
        m: usize, n: usize, k: usize, a: *const Self, lda: usize, b: *const Self, ldb: usize,
        c: *mut Self, ldc: usize, w: &mut Work, par: bool,
    );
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
    unsafe fn gemm_sub(
        m: usize, n: usize, k: usize, a: *const f64, lda: usize, b: *const f64, ldb: usize,
        c: *mut f64, ldc: usize, w: &mut Work, par: bool,
    ) {
        kernels::gemm_sub_par(m, n, k, a, lda, b, 1, ldb, c, ldc, false, w, par)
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
    unsafe fn gemm_sub(
        m: usize, n: usize, k: usize, a: *const Complex64, lda: usize, b: *const Complex64, ldb: usize,
        c: *mut Complex64, ldc: usize, w: &mut Work, par: bool,
    ) {
        kernels::zgemm_sub_par(m, n, k, a, lda, b, ldb, c, ldc, w, par)
    }
}
