use std::fmt;

/// Everything that can go wrong in this crate.
///
/// Functions that read files or check data coming from outside the
/// program (a model's inputs and labels, a saved model) return this.
/// Mistakes in the calling code, such as multiplying matrices of
/// mismatched shapes or building a layer with a pooling window of 0,
/// panic instead, as in `ndarray`; each such function says so under
/// "Panics".
#[derive(Debug)]
pub enum Error {
    /// Reading or writing a file failed.
    Io(std::io::Error),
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
    /// A class label was not below the number of classes.
    LabelOutOfRange {
        index: usize,
        label: usize,
        classes: usize,
    },
    /// A batch size of zero was requested.
    ZeroBatchSize,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "file system error: {e}"),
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
            Self::LabelOutOfRange {
                index,
                label,
                classes,
            } => write!(
                f,
                "label {label} at index {index} is not below the number of \
                 classes, {classes}"
            ),
            Self::ZeroBatchSize => write!(f, "batch size must be at least 1"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
