//! Loss functions for [`Sequential`](crate::Sequential), built from
//! [`Tensor`] operations so autograd differentiates them.

use crate::Float;
use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::autograd::{Tensor, no_grad};

/// Keeps probabilities away from 0 and 1 so that `ln` stays finite.
const PROBABILITY_EPSILON: Float = 1e-7;

/// What a [`Sequential`](crate::Sequential) model minimizes.
///
/// The cross-entropy losses are for classification and take one-hot
/// target rows ([`one_hot`](crate::data::one_hot)), or any probability
/// distributions. The others are for predicting numbers (regression) and
/// take targets of the same shape as the output.
#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize, Serialize)]
pub enum Loss {
    /// Softmax and cross-entropy in one, for models whose last layer
    /// outputs raw scores (logits): no [`Softmax`](crate::Softmax) layer
    /// at the end. Faster and numerically stabler than a softmax layer
    /// followed by [`Loss::CrossEntropy`]. The default.
    #[default]
    SoftmaxCrossEntropy,
    /// Cross-entropy of probabilities, for models that end in a
    /// [`Softmax`](crate::Softmax) layer.
    CrossEntropy,
    /// Mean squared error, `mean (prediction - target)^2`. See
    /// [`Tensor::mse`].
    MeanSquaredError,
    /// Squared error for small errors and absolute error beyond `delta`,
    /// so a few wild targets do not dominate. See [`Tensor::huber`].
    Huber { delta: Float },
}

impl Loss {
    /// Mean loss over the batch, as a 1x1 tensor that can be
    /// [backpropagated](Tensor::backward).
    ///
    /// Cross-entropy is `-sum_i t_i ln p_i` per row: with one-hot targets
    /// only the log probability of the true class counts.
    ///
    /// # Panics
    ///
    /// Panics if the shapes of `predictions` and `targets` differ.
    pub fn forward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        assert_eq!(
            predictions.shape(),
            targets.shape(),
            "loss: predictions and targets differ in shape"
        );
        let cross_entropy = |log_probabilities: Tensor| {
            let n = predictions.shape2().0 as Float;
            log_probabilities.mul(targets).sum().scale(-1.0 / n)
        };
        match *self {
            Self::SoftmaxCrossEntropy => {
                cross_entropy(predictions.log_softmax())
            }
            Self::CrossEntropy => cross_entropy(
                predictions
                    .clamp(PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON)
                    .ln(),
            ),
            Self::MeanSquaredError => predictions.mse(targets),
            Self::Huber { delta } => predictions.huber(targets, delta),
        }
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
}
