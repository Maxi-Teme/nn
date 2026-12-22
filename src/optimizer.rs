//! Optimizers: turn gradients into parameter updates.
//!
//! After [`Tensor::backward`] every parameter holds `g = dL/dp`. The
//! simplest update is `p -= lr * g` (SGD). The others in this module keep a
//! little memory between steps to make better use of noisy mini-batch
//! gradients:
//!
//! - **Momentum** averages recent gradients, so steps that agree add up and
//!   steps that flip back and forth cancel out.
//! - **Adam** also tracks the average *squared* gradient per entry and
//!   divides by its square root, so every entry gets a step of roughly the
//!   same size no matter how large its gradients are. This is why Adam
//!   works with one learning rate for embeddings, attention and output
//!   layers alike, and is the default for transformers.
//!
//! Optimizer state is matched to parameters by position: always pass the
//! parameters in the same order (as [`Sequential::params`] does).
//!
//! [`Sequential::params`]: crate::Sequential::params

use crate::Float;
use ndarray::{ArrayD, Zip};
use serde::{Deserialize, Serialize};

use crate::autograd::Tensor;

/// Updates parameters from the gradients computed in the backward pass.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub enum Optimizer {
    Sgd(Sgd),
    Adam(Adam),
}

impl Optimizer {
    /// Plain stochastic gradient descent: `p -= lr * g`.
    pub fn sgd(learning_rate: Float) -> Self {
        Self::Sgd(Sgd::new(learning_rate, 0.0))
    }

    /// SGD with momentum, typically `momentum = 0.9`.
    pub fn sgd_momentum(learning_rate: Float, momentum: Float) -> Self {
        Self::Sgd(Sgd::new(learning_rate, momentum))
    }

    /// Adam with the usual defaults (`beta1 = 0.9`, `beta2 = 0.999`,
    /// `epsilon = 1e-8`, no weight decay). Typical learning rates are
    /// `1e-3` to `3e-4`.
    pub fn adam(learning_rate: Float) -> Self {
        Self::Adam(Adam::new(learning_rate))
    }

    /// Adam with decoupled weight decay (AdamW): every step also shrinks
    /// the parameters by `learning_rate * weight_decay * p`, which keeps
    /// weights small. Typical `weight_decay` is `0.01` to `0.1`.
    pub fn adamw(learning_rate: Float, weight_decay: Float) -> Self {
        let mut adam = Adam::new(learning_rate);
        adam.weight_decay = weight_decay;
        Self::Adam(adam)
    }

    pub fn learning_rate(&self) -> Float {
        match self {
            Self::Sgd(sgd) => sgd.learning_rate,
            Self::Adam(adam) => adam.learning_rate,
        }
    }

    /// Changes the learning rate, for example from a
    /// [`Schedule`](crate::schedule::Schedule) before every step. Keeps the
    /// optimizer's memory.
    pub fn set_learning_rate(&mut self, learning_rate: Float) {
        match self {
            Self::Sgd(sgd) => sgd.learning_rate = learning_rate,
            Self::Adam(adam) => adam.learning_rate = learning_rate,
        }
    }

    /// Forgets the memory kept between steps (momentum, Adam's running
    /// averages and step count), keeping the settings. The next step
    /// starts as if it were the first. Also makes a saved model smaller.
    pub fn reset(&mut self) {
        match self {
            Self::Sgd(sgd) => sgd.velocities.clear(),
            Self::Adam(adam) => {
                adam.t = 0;
                adam.m.clear();
                adam.v.clear();
            }
        }
    }

    /// Applies one update to every parameter, using the gradient left by
    /// the last [`Tensor::backward`]. Parameters without a gradient are
    /// skipped.
    pub fn step(&mut self, params: &[Tensor]) {
        match self {
            Self::Sgd(sgd) => sgd.step(params),
            Self::Adam(adam) => adam.step(params),
        }
    }
}

/// Stochastic gradient descent with optional momentum.
///
/// ```text
/// v = momentum * v + g
/// p = p - learning_rate * v
/// ```
///
/// With `momentum = 0` this is `p -= learning_rate * g`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Sgd {
    pub learning_rate: Float,
    pub momentum: Float,
    /// One velocity per parameter. Saved, so training can resume exactly.
    velocities: Vec<ArrayD<Float>>,
}

impl Sgd {
    pub fn new(learning_rate: Float, momentum: Float) -> Self {
        Self {
            learning_rate,
            momentum,
            velocities: Vec::new(),
        }
    }

    fn step(&mut self, params: &[Tensor]) {
        if self.momentum == 0.0 {
            for param in params {
                if let Some(grad) = param.grad() {
                    param.value_mut().scaled_add(-self.learning_rate, &grad);
                }
            }
            return;
        }

        ensure_state(&mut self.velocities, params);
        for (param, velocity) in params.iter().zip(&mut self.velocities) {
            let Some(grad) = param.grad() else { continue };
            Zip::from(&mut *velocity)
                .and(&*grad)
                .for_each(|v, &g| *v = self.momentum * *v + g);
            param.value_mut().scaled_add(-self.learning_rate, velocity);
        }
    }
}

/// Adam: adaptive moment estimation (Kingma and Ba, 2014), with optional
/// decoupled weight decay (AdamW, Loshchilov and Hutter, 2017).
///
/// Per entry of every parameter, with step number `t = 1, 2, ...`:
///
/// ```text
/// m = beta1 * m + (1 - beta1) * g        running mean of the gradient
/// v = beta2 * v + (1 - beta2) * g^2      running mean of its square
/// m_hat = m / (1 - beta1^t)              undo the bias towards 0 that
/// v_hat = v / (1 - beta2^t)              starting at m = v = 0 causes
/// p = p - lr * (m_hat / (sqrt(v_hat) + epsilon) + weight_decay * p)
/// ```
///
/// `m_hat / sqrt(v_hat)` is about ±1 when the gradient points the same way
/// every step and near 0 when it is noise, so `lr` is roughly the largest
/// step any entry takes.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Adam {
    pub learning_rate: Float,
    pub beta1: Float,
    pub beta2: Float,
    pub epsilon: Float,
    pub weight_decay: Float,
    /// Steps taken so far, for the bias correction.
    t: i32,
    /// Running means of the gradient and of its square, one array per
    /// parameter. Saved with the optimizer, so training resumes where it
    /// stopped instead of starting Adam's averages from zero again.
    m: Vec<ArrayD<Float>>,
    v: Vec<ArrayD<Float>>,
}

impl Adam {
    pub fn new(learning_rate: Float) -> Self {
        Self {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0,
            t: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    fn step(&mut self, params: &[Tensor]) {
        ensure_state(&mut self.m, params);
        ensure_state(&mut self.v, params);
        self.t += 1;

        let (beta1, beta2) = (self.beta1, self.beta2);
        let m_correction = 1.0 - beta1.powi(self.t);
        let v_correction = 1.0 - beta2.powi(self.t);
        let (lr, eps, decay) =
            (self.learning_rate, self.epsilon, self.weight_decay);

        for ((param, m), v) in params.iter().zip(&mut self.m).zip(&mut self.v) {
            let Some(grad) = param.grad() else { continue };
            let mut value = param.value_mut();
            Zip::from(&mut *value).and(m).and(v).and(&*grad).for_each(
                |p, m, v, &g| {
                    *m = beta1 * *m + (1.0 - beta1) * g;
                    *v = beta2 * *v + (1.0 - beta2) * g * g;
                    let m_hat = *m / m_correction;
                    let v_hat = *v / v_correction;
                    *p -= lr * (m_hat / (v_hat.sqrt() + eps) + decay * *p);
                },
            );
        }
    }
}

/// Makes `state` hold one zero array per parameter, shaped like it. Resets
/// the state if the parameters changed shape (a different model).
fn ensure_state(state: &mut Vec<ArrayD<Float>>, params: &[Tensor]) {
    let matches = state.len() == params.len()
        && state
            .iter()
            .zip(params)
            .all(|(s, p)| s.shape() == p.shape().as_slice());
    if !matches {
        *state = params.iter().map(|p| ArrayD::zeros(p.shape())).collect();
    }
}

/// Scales all gradients down so that their combined length (the L2 norm
/// over every entry of every parameter) is at most `max_norm`. Returns the
/// norm before clipping.
///
/// One unlucky batch can produce a huge gradient that throws a model far
/// off; clipping caps the damage. Common in transformer training with
/// `max_norm = 1.0`. Call it between `backward` and `step`.
pub fn clip_grad_norm(params: &[Tensor], max_norm: Float) -> Float {
    let squared: Float = params
        .iter()
        .filter_map(|p| {
            p.grad().map(|g| g.iter().map(|x| x * x).sum::<Float>())
        })
        .sum();
    let norm = squared.sqrt();

    if norm > max_norm {
        let factor = max_norm / norm;
        for param in params {
            param.scale_grad(factor);
        }
    }
    norm
}
