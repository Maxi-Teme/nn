//! A small neural-network library built on `ndarray`, for learning how
//! neural networks work from the ground up. See `ROADMAP.md`.

// Links the BLAS implementation that ndarray calls with the `blas` feature.
#[cfg(feature = "accelerate")]
extern crate blas_src;

pub mod autograd;
pub mod conversions;
pub mod data;
mod error;
pub mod format;
pub mod functions;
pub mod helpers;
pub mod language_model;
mod layer;
mod loss;
mod model;
pub mod modules;
pub mod optimizer;
pub mod random;
pub mod reader;
pub mod recurrent;
pub mod retrieval;
pub mod schedule;
pub mod text;
pub mod word2vec;

/// The number type of every tensor: `f32` by default, `f64` with the `f64`
/// feature.
///
/// `f32` halves memory and roughly doubles the speed of matrix products,
/// and is what neural networks are normally trained in. `f64` is kept for
/// gradient checks, whose finite differences need the extra precision.
#[cfg(not(feature = "f64"))]
pub type Float = f32;
#[cfg(feature = "f64")]
pub type Float = f64;

pub use error::NNError;
pub use layer::{
    Conv1d, Conv2d, Dense, Dropout, Layer, MaxPool1d, MaxPool2d, ReLU, Softmax,
};
pub use loss::Loss;
pub use model::Sequential;
pub use optimizer::Optimizer;
pub use recurrent::{Gru, Lstm};
