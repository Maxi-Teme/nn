use crate::Float;
use std::fmt;

/// Everything that can go wrong in this crate.
#[derive(Debug)]
pub enum NNError {
    /// Reading or writing a model file failed.
    FileSystem(std::io::Error),
    /// A model file could not be written or read: wrong format, another
    /// type, or a build with different number width.
    Format { path: String, message: String },
    /// The model has no layers.
    EmptyModel,
    /// An array did not have the expected shape.
    ShapeMismatch {
        what: &'static str,
        expected: String,
        actual: String,
    },
    /// An input or label contained NaN or an infinity.
    NonFinite { what: &'static str },
    /// A class label was negative, fractional or not finite.
    InvalidLabel { index: usize, value: Float },
    /// A one-hot encoded row had no non-zero entry.
    EmptyOneHotRow { index: usize },
    /// A batch size of zero was requested.
    ZeroBatchSize,
}

impl fmt::Display for NNError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileSystem(e) => write!(f, "file system error: {e}"),
            Self::Format { path, message } => {
                write!(f, "cannot use model file {path}: {message}")
            }
            Self::EmptyModel => write!(f, "model has no layers"),
            Self::ShapeMismatch {
                what,
                expected,
                actual,
            } => write!(f, "{what}: expected {expected}, got {actual}"),
            Self::NonFinite { what } => {
                write!(f, "{what} contain NaN or infinite values")
            }
            Self::InvalidLabel { index, value } => write!(
                f,
                "label {value} at index {index} is not a non-negative integer"
            ),
            Self::EmptyOneHotRow { index } => {
                write!(f, "one-hot row {index} has no non-zero entry")
            }
            Self::ZeroBatchSize => write!(f, "batch size must be at least 1"),
        }
    }
}

impl std::error::Error for NNError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::FileSystem(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for NNError {
    fn from(e: std::io::Error) -> Self {
        Self::FileSystem(e)
    }
}
