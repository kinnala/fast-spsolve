/// Why a factorization or a solve failed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The matrix is exactly singular (or contains NaN).
    Singular,
    /// The factors do not fit in memory.
    OutOfMemory,
    /// The arrays do not describe a matrix or vector of the right shape.
    InvalidInput(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Singular => f.write_str("matrix is exactly singular"),
            Error::OutOfMemory => f.write_str("not enough memory for the factors"),
            Error::InvalidInput(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {}
