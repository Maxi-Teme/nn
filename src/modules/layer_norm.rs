use crate::Float;
use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::autograd::Tensor;

/// Layer normalization (Ba et al., 2016).
///
/// Every row (one token's vector) is shifted and scaled to mean 0 and
/// variance 1, then multiplied by a learned `gamma` and shifted by a
/// learned `beta`:
///
/// ```text
/// y = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta
/// ```
///
/// Deep stacks of layers tend to let activations drift to ever larger or
/// smaller values, which makes training unstable. Normalizing every row
/// keeps each layer's input in a predictable range. `gamma` and `beta`
/// let the model undo the normalization where that helps.
///
/// [`forward`](Self::forward) is one fused operation with a hand-written
/// backward rule ([`Tensor::layer_norm`]);
/// [`forward_unfused`](Self::forward_unfused) builds the same thing from
/// basic operations and lets autograd differentiate through the mean and
/// variance.
#[derive(Debug, Serialize, Deserialize)]
pub struct LayerNorm {
    /// `1 x dim`, starts at 1.
    pub gamma: Tensor,
    /// `1 x dim`, starts at 0.
    pub beta: Tensor,
    pub eps: Float,
}

impl LayerNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            gamma: Tensor::param(Array2::ones((1, dim))),
            beta: Tensor::param(Array2::zeros((1, dim))),
            eps: 1e-5,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.layer_norm(&self.gamma, &self.beta, self.eps)
    }

    /// The same as [`forward`](Self::forward) from basic operations: eight
    /// graph nodes instead of one. The readable reference for the tests.
    pub fn forward_unfused(&self, x: &Tensor) -> Tensor {
        let mean = x.mean_axis(1); // n x 1
        let centered = x.sub(&mean); // broadcast over columns
        let variance = centered.powf(2.0).mean_axis(1); // n x 1
        let inv_std = variance.add_scalar(self.eps).powf(-0.5);
        centered.mul(&inv_std).mul(&self.gamma).add(&self.beta)
    }

    pub fn params(&self) -> Vec<Tensor> {
        vec![self.gamma.clone(), self.beta.clone()]
    }
}

impl Clone for LayerNorm {
    fn clone(&self) -> Self {
        Self {
            gamma: self.gamma.deep_copy(),
            beta: self.beta.deep_copy(),
            eps: self.eps,
        }
    }
}
