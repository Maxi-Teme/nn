//! Reverse-mode automatic differentiation ("autograd") on n-dimensional
//! tensors.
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
//! # Shapes
//!
//! A tensor holds an `ndarray::ArrayD<Float>` (`f32` by default) with any
//! number of axes. The models in nn mostly use matrices: a scalar is a 1x1
//! matrix, a vector a 1xN row, a batch one row per sample, and a batch of
//! sequences stacked rows, one row per position. With more axes, the
//! operations follow NumPy and PyTorch:
//!
//! - Element-wise operations broadcast: shapes line up at the last axis,
//!   and an axis of length 1 (or a missing leading axis) is repeated.
//! - [`Tensor::matmul`] multiplies the last two axes and treats the ones in
//!   front as a batch; [`Tensor::t`] swaps the last two axes.
//! - Row-wise operations (softmax, layer norm, a dense layer,
//!   cross-entropy) act on the last axis; all other axes count rows.
//! - [`Tensor::reshape`], [`Tensor::permute`], [`Tensor::narrow`],
//!   [`Tensor::concat`] and [`Tensor::sum_axis`] move entries between axes.
//!
//! [`Tensor::value`] returns the `ArrayD`; [`AsMatrix::matrix`] views it as
//! a matrix when the 2-D methods (`row`, `[(i, j)]`, `dot`) are needed.
//!
//! # Where to read on
//!
//! - [`Tensor`] (in `tensor.rs`): the graph node and the backward walk.
//! - `ops.rs`: every operation with its forward and backward formula. This
//!   is where the calculus lives.
//! - `fused.rs`: whole layers (dense, layer norm, attention) as single
//!   operations with hand-written backward rules, for speed.
//! - `conv.rs`: convolution and max pooling on `(batch, channels,
//!   height, width)` images and `(batch, channels, length)` sequences,
//!   also with hand-written backward rules.
//! - `losses.rs`: squared error and Huber loss for regression.
//! - [`check_gradients`] (in `gradcheck.rs`): compares autograd against
//!   finite differences, the standard way to test a backward formula.

mod conv;
mod fused;
mod gradcheck;
mod losses;
mod matrix;
mod ops;
mod tensor;

pub use gradcheck::{GRADIENT_TOLERANCE, check_gradients, numeric_gradient};
pub use matrix::AsMatrix;
pub use tensor::{Tensor, is_grad_enabled, no_grad};
