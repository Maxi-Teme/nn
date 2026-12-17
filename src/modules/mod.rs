//! Building blocks for models beyond [`Sequential`](crate::Sequential).
//!
//! Each module owns its parameters as [`Tensor`](crate::autograd::Tensor)s,
//! has a `forward` method made of tensor operations, and lists its
//! parameters in `params()` for the optimizer. Models are plain structs
//! that hold modules and call them in order.

mod embedding;

pub use embedding::Embedding;
