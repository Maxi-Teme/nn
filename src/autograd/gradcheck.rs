//! Gradient checking: compare autograd with finite differences.
//!
//! The derivative of `f` at `x` is approximately
//! `(f(x + eps) - f(x - eps)) / (2 eps)` for a small `eps` (the "central
//! difference"). It is far too slow for training (two forward passes per
//! parameter entry) but needs no calculus, so it is the standard way to test
//! a hand-written backward rule.

use crate::Float;
use ndarray::ArrayD;

use super::{Tensor, no_grad};

/// Finite-difference gradient of the scalar `f()` with respect to `param`.
///
/// `f` must recompute its result from the current value of `param` on every
/// call.
pub fn numeric_gradient(
    param: &Tensor,
    f: impl Fn() -> Tensor,
    eps: Float,
) -> ArrayD<Float> {
    let mut grad = ArrayD::zeros(param.shape());
    let eval = || no_grad(|| f().item());

    for (idx, g) in grad.indexed_iter_mut() {
        let original = param.value()[&idx];

        param.value_mut()[&idx] = original + eps;
        let plus = eval();
        param.value_mut()[&idx] = original - eps;
        let minus = eval();
        param.value_mut()[&idx] = original;

        *g = (plus - minus) / (2.0 * eps);
    }

    grad
}

/// Step for the finite differences. In `f32`, a step much smaller than
/// this drowns in rounding error.
#[cfg(not(feature = "f64"))]
const EPS: Float = 1e-2;
#[cfg(feature = "f64")]
const EPS: Float = 1e-6;

/// Largest error from [`check_gradients`] that still counts as a match.
///
/// With `f64` (the `f64` feature) finite differences are precise and a
/// correct rule gives about `1e-8`. With `f32` they are rough, so the bar
/// is much lower; wrong rules still typically give `1e-1` or more. Run the
/// tests with `--features f64` for the strict check.
#[cfg(not(feature = "f64"))]
pub const GRADIENT_TOLERANCE: Float = 2e-2;
#[cfg(feature = "f64")]
pub const GRADIENT_TOLERANCE: Float = 1e-6;

/// Runs `f().backward()` and compares the gradient of every tensor in
/// `params` with [`numeric_gradient`].
///
/// Returns the largest relative error `|a - n| / max(1, |a| + |n|)` over all
/// entries; below [`GRADIENT_TOLERANCE`] means the backward rules are
/// right.
///
/// The gradients of `params` are cleared before and left filled after.
///
/// ```
/// use ndarray::array;
/// use nn::autograd::{Tensor, check_gradients};
///
/// let x = Tensor::param(array![[1.0, -2.0], [0.5, 3.0]]);
/// let error = check_gradients(&[x.clone()], || x.tanh().mul(&x).sum());
/// assert!(error < nn::autograd::GRADIENT_TOLERANCE);
/// ```
pub fn check_gradients(params: &[Tensor], f: impl Fn() -> Tensor) -> Float {
    for param in params {
        param.zero_grad();
    }
    f().backward();

    let mut max_error: Float = 0.0;
    for param in params {
        let numeric = numeric_gradient(param, &f, EPS);
        let analytic = param
            .grad()
            .map(|g| g.clone())
            .unwrap_or_else(|| ArrayD::zeros(param.shape()));
        for (a, n) in analytic.iter().zip(&numeric) {
            let error = (a - n).abs() / (a.abs() + n.abs()).max(1.0);
            max_error = max_error.max(error);
        }
    }

    max_error
}
