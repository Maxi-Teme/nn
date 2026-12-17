//! Building blocks for models beyond [`Sequential`](crate::Sequential).
//!
//! Each module owns its parameters as [`Tensor`](crate::autograd::Tensor)s,
//! has a `forward` method made of tensor operations, and lists its
//! parameters in `params()` for the optimizer. Models are plain structs
//! that hold modules and call them in order.

mod attention;
mod embedding;
mod layer_norm;
mod transformer;

pub use attention::{MultiHeadAttention, attention_mask};
pub use embedding::Embedding;
pub use layer_norm::LayerNorm;
pub use transformer::{FeedForward, TransformerBlock};
