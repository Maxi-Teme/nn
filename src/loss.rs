//! Loss functions for [`Sequential`](crate::Sequential), built from
//! [`Tensor`] operations so autograd differentiates them.

use crate::Float;
use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::autograd::{Tensor, no_grad};
use crate::functions::accuracy;

/// Keeps probabilities away from 0 and 1 so that `ln` stays finite.
const PROBABILITY_EPSILON: Float = 1e-7;

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub enum Loss {
    /// Cross-entropy of probabilities, for models that end in a
    /// [`Softmax`](crate::Softmax) layer.
    #[default]
    CategoricalCrossEntropy,
    /// Softmax and cross-entropy in one, for models that output raw scores
    /// (logits). Faster and numerically stabler than a softmax layer
    /// followed by [`Loss::CategoricalCrossEntropy`].
    SoftmaxAndCategoricalCrossEntropy,
}

impl Loss {
    pub fn new_cce() -> Self {
        Self::CategoricalCrossEntropy
    }

    pub fn new_scce() -> Self {
        Self::SoftmaxAndCategoricalCrossEntropy
    }

    /// Mean loss over the batch, as a 1x1 tensor that can be
    /// [backpropagated](Tensor::backward).
    ///
    /// `targets` are one-hot rows (or any probability distributions).
    /// Cross-entropy is `-sum_i t_i ln p_i` per row: only the log
    /// probability of the true class counts.
    pub fn forward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let n = predictions.shape2().0 as Float;
        let log_probabilities = match self {
            Self::CategoricalCrossEntropy => predictions
                .clamp(PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON)
                .ln(),
            Self::SoftmaxAndCategoricalCrossEntropy => {
                predictions.log_softmax()
            }
        };
        log_probabilities.mul(targets).sum().scale(-1.0 / n)
    }

    /// Mean loss as a number, without recording a graph.
    pub fn mean_loss(
        &self,
        predictions: &Array2<Float>,
        targets: &Array2<Float>,
    ) -> Float {
        no_grad(|| {
            self.forward(
                &Tensor::new(predictions.clone()),
                &Tensor::new(targets.clone()),
            )
            .item()
        })
    }

    /// Fraction of rows whose highest score is the target class. Softmax
    /// does not change which entry is highest, so this works for
    /// probabilities and logits alike.
    pub fn accuracy(
        &self,
        predictions: &Array2<Float>,
        targets: &Array2<Float>,
    ) -> Float {
        accuracy(predictions, targets)
    }
}
