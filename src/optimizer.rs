use serde::{Deserialize, Serialize};

use crate::Layer;

/// Default learning rate of [`Optimizer::default`].
pub const DEFAULT_LEARNING_RATE: f64 = 0.1;

/// Updates the parameters of a model's layers from the gradients computed in
/// the backward pass.
///
/// The optimizer belongs to the model, not to individual layers, so
/// optimizers that keep state between steps (momentum, Adam) can be added as
/// new variants.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub enum Optimizer {
    Sgd(Sgd),
}

impl Optimizer {
    /// Plain stochastic gradient descent.
    pub fn sgd(learning_rate: f64) -> Self {
        Self::Sgd(Sgd { learning_rate })
    }

    pub fn learning_rate(&self) -> f64 {
        match self {
            Self::Sgd(sgd) => sgd.learning_rate,
        }
    }

    pub fn set_learning_rate(&mut self, learning_rate: f64) {
        match self {
            Self::Sgd(sgd) => sgd.learning_rate = learning_rate,
        }
    }

    /// Applies one update to every trainable layer, using the gradients of
    /// each layer's last `backward` call.
    pub fn step(&mut self, layers: &mut [Layer]) {
        match self {
            Self::Sgd(sgd) => sgd.step(layers),
        }
    }
}

impl Default for Optimizer {
    fn default() -> Self {
        Self::sgd(DEFAULT_LEARNING_RATE)
    }
}

/// Stochastic gradient descent: `param -= learning_rate * grad`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Sgd {
    pub learning_rate: f64,
}

impl Sgd {
    fn step(&self, layers: &mut [Layer]) {
        for layer in layers {
            if let Layer::Dense(dense) = layer {
                let (weights, dweights, biases, dbiases) =
                    dense.params_and_grads();
                // No backward pass yet, so there is nothing to apply.
                if dweights.dim() != weights.dim() {
                    continue;
                }
                weights.scaled_add(-self.learning_rate, dweights);
                biases.scaled_add(-self.learning_rate, dbiases);
            }
        }
    }
}
