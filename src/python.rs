//! The extension module `fast_spsolve._core`; `python/fast_spsolve` wraps it.

use crate::{Complex64, Csc, Error, Options, Ordering, Scalar, SparseLu, Trans};
use numpy::{Element, IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

pyo3::create_exception!(fast_spsolve._core, SingularError, PyRuntimeError, "The matrix is exactly singular.");

fn err(e: Error) -> PyErr {
    match e {
        Error::Singular => SingularError::new_err("Factor is exactly singular"),
        Error::OutOfMemory => PyMemoryError::new_err(e.to_string()),
        Error::InvalidInput(s) => PyValueError::new_err(s),
    }
}

/// Copy an index array; an index out of range becomes huge and fails validation.
fn indices(a: PyReadonlyArray1<i64>) -> PyResult<Vec<usize>> {
    Ok(a.as_slice()?.iter().map(|&i| usize::try_from(i).unwrap_or(usize::MAX)).collect())
}

enum Lu {
    Real(SparseLu<f64>),
    Complex(SparseLu<Complex64>),
}

macro_rules! each {
    ($self:expr, $lu:ident => $e:expr) => {
        match &$self.0 {
            Lu::Real($lu) => $e,
            Lu::Complex($lu) => $e,
        }
    };
}

#[pyclass(frozen, module = "fast_spsolve._core")]
struct Factorization(Lu);

type PyCsc<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>);

fn to_py<'py, T: Element + Scalar>(py: Python<'py>, (p, i, x): Csc<T>) -> PyCsc<'py> {
    (ints(py, p), ints(py, i), x.into_pyarray(py).into_any())
}

fn ints(py: Python<'_>, v: Vec<usize>) -> Bound<'_, PyArray1<i64>> {
    v.into_iter().map(|i| i as i64).collect::<Vec<_>>().into_pyarray(py)
}

fn solve<'py, T: Element + Scalar>(
    py: Python<'py>, lu: &SparseLu<T>, b: &Bound<'py, PyAny>, nrhs: usize, trans: Trans,
) -> PyResult<(Bound<'py, PyAny>, f64)> {
    let b: PyReadonlyArray1<T> = b.extract().map_err(|_| PyTypeError::new_err("wrong type of right-hand side"))?;
    // a copy: other Python threads may write to b while the GIL is released
    let b = b.as_slice()?.to_vec();
    let (x, error) = py.detach(|| lu.solve_checked(&b, nrhs, trans)).map_err(err)?;
    Ok((x.into_pyarray(py).into_any(), error))
}

#[pymethods]
impl Factorization {
    #[new]
    fn new(
        py: Python<'_>, n: usize, indptr: PyReadonlyArray1<i64>, indices_: PyReadonlyArray1<i64>, data: &Bound<'_, PyAny>,
        ordering: &str, diag_pivot_threshold: f64, refine: bool, equilibrate: bool,
        symmetry_tolerance: Option<f64>,
    ) -> PyResult<Self> {
        let ordering = match ordering {
            "auto" => Ordering::Auto,
            "amd" => Ordering::Amd,
            "metis" => Ordering::Metis,
            "natural" => Ordering::Natural,
            o => return Err(PyValueError::new_err(format!("unknown ordering '{o}'"))),
        };
        let opts = Options { ordering, diag_pivot_threshold, refine, equilibrate, symmetry_tolerance };
        let (p, i) = (indices(indptr)?, indices(indices_)?);
        if let Ok(x) = data.extract::<PyReadonlyArray1<f64>>() {
            let x = x.as_slice()?.to_vec();
            return Ok(Factorization(Lu::Real(py.detach(|| SparseLu::new(n, &p, &i, &x, opts)).map_err(err)?)));
        }
        let x = data.extract::<PyReadonlyArray1<Complex64>>().map_err(|_| PyTypeError::new_err("wrong type of values"))?;
        let x = x.as_slice()?.to_vec();
        Ok(Factorization(Lu::Complex(py.detach(|| SparseLu::new(n, &p, &i, &x, opts)).map_err(err)?)))
    }

    fn refactorize(&self, py: Python<'_>, indptr: PyReadonlyArray1<i64>, indices_: PyReadonlyArray1<i64>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (p, i) = (indices(indptr)?, indices(indices_)?);
        let wrong = |_| PyTypeError::new_err("wrong type of values");
        Ok(Factorization(match &self.0 {
            Lu::Real(lu) => {
                let x = data.extract::<PyReadonlyArray1<f64>>().map_err(wrong)?.as_slice()?.to_vec();
                Lu::Real(py.detach(|| lu.refactorize(&p, &i, &x)).map_err(err)?)
            }
            Lu::Complex(lu) => {
                let x = data.extract::<PyReadonlyArray1<Complex64>>().map_err(wrong)?.as_slice()?.to_vec();
                Lu::Complex(py.detach(|| lu.refactorize(&p, &i, &x)).map_err(err)?)
            }
        }))
    }

    /// Solve for `nrhs` right-hand sides stored one after another.
    /// The solutions and their largest backward error.
    fn solve<'py>(
        &self, py: Python<'py>, b: &Bound<'py, PyAny>, nrhs: usize, trans: &str,
    ) -> PyResult<(Bound<'py, PyAny>, f64)> {
        let trans = match trans {
            "N" => Trans::No,
            "T" => Trans::Transpose,
            "H" => Trans::Conjugate,
            _ => return Err(PyValueError::new_err("trans must be N, T, or H")),
        };
        match &self.0 {
            Lu::Real(lu) => solve(py, lu, b, nrhs, trans),
            Lu::Complex(lu) => solve(py, lu, b, nrhs, trans),
        }
    }

    fn permutations<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>) {
        let (r, c) = each!(self, lu => lu.permutations());
        (ints(py, r), ints(py, c))
    }

    fn factors<'py>(&self, py: Python<'py>) -> (PyCsc<'py>, PyCsc<'py>) {
        each!(self, lu => {
            let (l, u) = py.detach(|| lu.factors());
            (to_py(py, l), to_py(py, u))
        })
    }

    #[getter]
    fn nnz(&self) -> usize {
        each!(self, lu => lu.nnz())
    }
    #[getter]
    fn delayed_pivots(&self) -> usize {
        each!(self, lu => lu.delayed_pivots())
    }
    #[getter]
    fn ordering(&self) -> &'static str {
        each!(self, lu => lu.ordering())
    }
    #[getter]
    fn symmetric(&self) -> bool {
        each!(self, lu => lu.is_symmetric())
    }
    #[getter]
    fn row_matched(&self) -> bool {
        each!(self, lu => lu.row_matched())
    }
}

/// Set the number of threads (0: the default).
#[pyfunction]
fn set_num_threads(n: usize) {
    crate::set_num_threads(n)
}

/// The number of threads that large factorizations use.
#[pyfunction]
fn get_num_threads() -> usize {
    crate::num_threads()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Factorization>()?;
    m.add("SingularError", m.py().get_type::<SingularError>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_num_threads, m)?)
}
