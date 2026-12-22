//! Losses for predicting numbers (regression), built from the operations
//! in `ops.rs`, so their gradients come from the rules there.

use super::Tensor;
use crate::Float;

impl Tensor {
    /// Mean squared error against `targets` of the same shape, as a 1x1
    /// tensor: `mean (prediction - target)^2`.
    ///
    /// Squaring makes large errors count much more than small ones, which
    /// is right when errors are well behaved and wrong when a few targets
    /// are wild; see [`Tensor::huber`].
    pub fn mse(&self, targets: &Tensor) -> Tensor {
        let error = self.sub(targets);
        error.mul(&error).mean()
    }

    /// Mean Huber loss against `targets` of the same shape, as a 1x1
    /// tensor. With `e = prediction - target`:
    ///
    /// ```text
    /// |e| <= delta:  e^2 / 2                   (like squared error)
    /// |e| >  delta:  delta * (|e| - delta / 2) (a straight line)
    /// ```
    ///
    /// The gradient with respect to the prediction is `e` cut off at
    /// `±delta`: beyond `delta` an error pulls with constant force however
    /// large it is. That keeps single extreme targets, such as a faulty
    /// sensor reading, from dominating a step.
    ///
    /// Both cases are `c * e - c^2 / 2` with `c = clamp(e, -delta, delta)`
    /// held constant, which is how it is computed here.
    pub fn huber(&self, targets: &Tensor, delta: Float) -> Tensor {
        assert!(delta > 0.0, "delta must be positive");
        let error = self.sub(targets);
        let cut = error.clamp(-delta, delta).detach();
        cut.mul(&error).sub(&cut.mul(&cut).scale(0.5)).mean()
    }
}
