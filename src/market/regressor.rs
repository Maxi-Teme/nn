//! A small neural network that predicts one number per row.
//!
//! The network is a stack of [`Dense`] layers with ReLU in between (a
//! multi-layer perceptron). Unlike [`Ridge`](super::Ridge) it can learn
//! that features matter in combination: "a drop on heavy selling reverts,
//! a drop on thin volume does not" is an interaction no linear model can
//! express.
//!
//! # Training on noise
//!
//! Hourly returns are about 99% noise. A network with a few thousand
//! weights can memorise noise, so three things hold it back:
//!
//! - **Huber loss** ([`Tensor::huber`]): extreme targets pull with limited
//!   force.
//! - **Weight decay** (AdamW): weights that are not earning their keep
//!   shrink toward zero.
//! - **Early stopping**: after every pass over the training rows the
//!   network predicts a later, unseen stretch of time (the validation
//!   block). The weights from the pass with the best validation result
//!   are the ones that are kept. Training loss keeps falling long after
//!   that point; that further "progress" is memorisation.

use ndarray::{Array1, Array2, s};
use serde::{Deserialize, Serialize};

use super::metrics::{correlation, wide};
use crate::autograd::{Tensor, no_grad};
use crate::data::{batches, select_rows};
use crate::optimizer::{Optimizer, clip_grad_norm};
use crate::{Dense, Float};

/// A multi-layer perceptron with one output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Regressor {
    pub layers: Vec<Dense>,
}

impl Regressor {
    /// A network from `n_inputs` features through hidden layers of the
    /// given sizes to one output. `hidden = &[]` is a linear model.
    ///
    /// The output layer starts at zero, so an untrained network predicts
    /// 0 for every row, the right starting guess for a relative return,
    /// and the first steps are not spent undoing a random output.
    pub fn new(n_inputs: usize, hidden: &[usize]) -> Self {
        let mut sizes = vec![n_inputs];
        sizes.extend_from_slice(hidden);
        sizes.push(1);
        let layers: Vec<Dense> = sizes
            .windows(2)
            .map(|pair| Dense::new(pair[0], pair[1]))
            .collect();
        layers
            .last()
            .expect("at least the output layer")
            .weights
            .value_mut()
            .fill(0.0);
        Self { layers }
    }

    /// Predictions for a batch (one row per sample) as an `n x 1` tensor.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let last = self.layers.len() - 1;
        let mut x = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x);
            if i < last {
                x = x.relu();
            }
        }
        x
    }

    pub fn params(&self) -> Vec<Tensor> {
        self.layers.iter().flat_map(Dense::params).collect()
    }

    /// Number of trainable weights.
    pub fn n_params(&self) -> usize {
        self.params().iter().map(|p| p.value().len()).sum()
    }

    /// One prediction per row, without recording a graph.
    pub fn predict(&self, x: &Array2<Float>) -> Array1<f64> {
        const CHUNK: usize = 8192;
        let mut out = Vec::with_capacity(x.nrows());
        no_grad(|| {
            for start in (0..x.nrows()).step_by(CHUNK) {
                let end = (start + CHUNK).min(x.nrows());
                let batch = Tensor::new(x.slice(s![start..end, ..]).to_owned());
                let predictions = self.forward(&batch);
                out.extend(predictions.value().iter().map(|&v| wide(v)));
            }
        });
        Array1::from(out)
    }
}

/// Settings of [`train`].
#[derive(Debug, Clone)]
pub struct TrainConfig {
    /// Most passes over the training rows.
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: Float,
    pub weight_decay: Float,
    /// Errors beyond this many typical moves pull with constant force.
    pub huber_delta: Float,
    /// Stop after this many epochs in a row without a better validation
    /// result.
    pub patience: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 20,
            batch_size: 1024,
            learning_rate: 1e-3,
            weight_decay: 0.05,
            huber_delta: 1.0,
            patience: 4,
        }
    }
}

/// What one epoch achieved.
#[derive(Debug, Clone)]
pub struct Epoch {
    pub number: usize,
    /// Mean Huber loss over the epoch's training batches.
    pub train_loss: f64,
    /// Correlation of predictions and targets on the validation rows.
    pub validation_correlation: f64,
}

/// Trains `model` in place and leaves it with the weights of its best
/// epoch on the validation rows. Returns the epochs that ran.
pub fn train(
    model: &mut Regressor,
    x_train: &Array2<Float>,
    y_train: &Array2<Float>,
    x_validation: &Array2<Float>,
    y_validation: &Array2<Float>,
    config: &TrainConfig,
) -> Vec<Epoch> {
    let params = model.params();
    let mut optimizer =
        Optimizer::adam_w(config.learning_rate, config.weight_decay);
    let validation_targets: Vec<f64> =
        y_validation.iter().map(|&v| wide(v)).collect();
    let score = |model: &Regressor| {
        let predictions = model.predict(x_validation).to_vec();
        let c = correlation(&predictions, &validation_targets);
        // A network that predicts the same number everywhere has no
        // correlation; count it as "knows nothing".
        if c.is_nan() { 0.0 } else { c }
    };

    let mut best = model.clone();
    let mut best_score = score(model);
    let mut since_best = 0;
    let mut history = Vec::new();

    for number in 1..=config.epochs {
        let (mut total, mut steps) = (0.0, 0usize);
        for batch in batches(x_train.nrows(), config.batch_size, true) {
            let x = Tensor::new(select_rows(x_train, &batch));
            let y = Tensor::new(select_rows(y_train, &batch));
            let loss = model.forward(&x).huber(&y, config.huber_delta);
            for param in &params {
                param.zero_grad();
            }
            loss.backward();
            clip_grad_norm(&params, 1.0);
            optimizer.step(&params);
            total += wide(loss.item());
            steps += 1;
        }

        let validation_correlation = score(model);
        history.push(Epoch {
            number,
            train_loss: total / steps.max(1) as f64,
            validation_correlation,
        });
        if validation_correlation > best_score {
            best_score = validation_correlation;
            best = model.clone();
            since_best = 0;
        } else {
            since_best += 1;
            if since_best >= config.patience {
                break;
            }
        }
    }
    *model = best;
    history
}
