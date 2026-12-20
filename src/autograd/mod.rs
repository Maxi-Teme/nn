//! Reverse-mode automatic differentiation ("autograd") on 2-D tensors.
//!
//! # The idea in one paragraph
//!
//! Every computation on [`Tensor`]s is recorded as a graph: each result
//! remembers which operation produced it and from which inputs. A loss is
//! the last node of that graph. Calling [`Tensor::backward`] on it walks the
//! graph from the loss back to the parameters and applies the chain rule
//! once per node: every operation knows how to turn "the gradient of the
//! loss with respect to my output" into "the gradient of the loss with
//! respect to each of my inputs". When the walk is done, every parameter
//! holds `d loss / d parameter` in [`Tensor::grad`], and an optimizer can
//! use it to take a step.
//!
//! This replaces writing a `backward` method for every layer by hand: a
//! layer is now just a forward computation built from the operations in
//! this module, and the gradients come for free.
//!
//! # Why only 2-D?
//!
//! Every tensor here is an `ndarray::Array2<Float>` (`f32` by default): a matrix. A scalar is a
//! 1x1 matrix and a vector is a 1xN row. Batches of samples are rows. This
//! is enough for every model on the roadmap (see `ROADMAP.md`) and keeps
//! shapes easy to reason about. A batch of sequences is stored as stacked
//! rows, one row per position.
//!
//! # Where to read on
//!
//! - [`Tensor`] (in `tensor.rs`): the graph node and the backward walk.
//! - `ops.rs`: every operation with its forward and backward formula. This
//!   is where the calculus lives.
//! - `fused.rs`: whole layers (dense, layer norm, attention) as single
//!   operations with hand-written backward rules, for speed.
//! - `losses.rs`: squared error and Huber loss for regression.
//! - [`check_gradients`] (in `gradcheck.rs`): compares autograd against
//!   finite differences, the standard way to test a backward formula.

mod fused;
mod gradcheck;
mod losses;
mod ops;
mod tensor;

pub use gradcheck::{GRADIENT_TOLERANCE, check_gradients, numeric_gradient};
pub use tensor::{Tensor, is_grad_enabled, no_grad};
