//! Gradient checking: compare autograd with finite differences.
//!
//! The derivative of `f` at `x` is approximately
//! `(f(x + eps) - f(x - eps)) / (2 eps)` for a small `eps` (the "central
//! difference"). It is far too slow for training (two forward passes per
//! parameter entry) but needs no calculus, so it is the standard way to test
//! a hand-written backward rule.

use ndarray::Array2;

use super::{Tensor, no_grad};

/// Finite-difference gradient of the scalar `f()` with respect to `param`.
///
/// `f` must recompute its result from the current value of `param` on every
/// call.
pub fn numeric_gradient(
    param: &Tensor,
    f: impl Fn() -> Tensor,
    eps: f64,
) -> Array2<f64> {
    let mut grad = Array2::zeros(param.shape());
    let eval = || no_grad(|| f().item());

    for (idx, g) in grad.indexed_iter_mut() {
        let original = param.value()[idx];

        param.value_mut()[idx] = original + eps;
        let plus = eval();
        param.value_mut()[idx] = original - eps;
        let minus = eval();
        param.value_mut()[idx] = original;

        *g = (plus - minus) / (2.0 * eps);
    }

    grad
}

/// Runs `f().backward()` and compares the gradient of every tensor in
/// `params` with [`numeric_gradient`].
///
/// Returns the largest relative error `|a - n| / max(1, |a| + |n|)` over all
/// entries. Values around `1e-8` or smaller mean the backward rules are
/// right; a wrong rule typically gives `1e-2` or more.
///
/// The gradients of `params` are cleared before and left filled after.
///
/// ```
/// use ndarray::array;
/// use nn::autograd::{Tensor, check_gradients};
///
/// let x = Tensor::param(array![[1.0, -2.0], [0.5, 3.0]]);
/// let error = check_gradients(&[x.clone()], || x.tanh().mul(&x).sum());
/// assert!(error < 1e-8);
/// ```
pub fn check_gradients(params: &[Tensor], f: impl Fn() -> Tensor) -> f64 {
    for param in params {
        param.zero_grad();
    }
    f().backward();

    let mut max_error: f64 = 0.0;
    for param in params {
        let numeric = numeric_gradient(param, &f, 1e-6);
        let analytic = param
            .grad()
            .map(|g| g.clone())
            .unwrap_or_else(|| Array2::zeros(param.shape()));
        for (a, n) in analytic.iter().zip(&numeric) {
            let error = (a - n).abs() / (a.abs() + n.abs()).max(1.0);
            max_error = max_error.max(error);
        }
    }

    max_error
}
