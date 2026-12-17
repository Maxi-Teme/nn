//! A small neural-network library built on `ndarray`.

pub mod conversions;
mod error;
pub mod functions;
pub mod helpers;
mod layer;
mod loss;
mod model;
pub mod optimizer;

pub use error::NNError;
pub use layer::{Dense, Dropout, Layer, ReLU, Softmax};
pub use loss::{
    CategoricalCrossEntropy, Loss, SoftmaxAndCategoricalCrossEntropy,
};
pub use model::Sequential;
pub use optimizer::Optimizer;
