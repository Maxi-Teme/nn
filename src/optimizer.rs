use serde::{Deserialize, Serialize};

use crate::autograd::Tensor;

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

    /// Applies one update to every parameter, using the gradient left by
    /// the last [`Tensor::backward`]. Parameters without a gradient are
    /// skipped.
    pub fn step(&mut self, params: &[Tensor]) {
        match self {
            Self::Sgd(sgd) => sgd.step(params),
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
    fn step(&self, params: &[Tensor]) {
        for param in params {
            if let Some(grad) = param.grad() {
                param.value_mut().scaled_add(-self.learning_rate, &grad);
            }
        }
    }
}
