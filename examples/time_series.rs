//! Forecasting a time series with a small network.
//!
//! cargo run --release --example time_series
//!
//! The data is the Mackey-Glass series, a classic test for forecasting. It
//! describes how the number of blood cells rises and falls when the body
//! reacts to it with a delay. The curve swings in a rhythm that never quite
//! repeats, and a little measurement noise is added on top. The task: from
//! the last 24 values, predict the value 12 steps ahead.
//!
//! Four things differ from training on images or text:
//!
//! 1. **Windows.** A sample is a stretch of the past (the inputs) and one
//!    later value (the target).
//! 2. **Split by time.** Train on the oldest part, validate on the next,
//!    test on the newest. Shuffling first would put almost identical
//!    neighbouring windows into training and test, and train on the future
//!    of the test samples.
//! 3. **Scale from the past.** Mean and spread come from the training part
//!    only; taking them from the whole series leaks the future.
//! 4. **Baselines.** An error means little on its own. "Nothing changes" is
//!    often hard to beat, and a linear model shows whether the network's
//!    hidden layers are worth having.

use std::ops::Range;

use ndarray::{Array2, s};
use ndarray_rand::rand;
use ndarray_rand::rand_distr::{Distribution, Normal};
use nn::autograd::{AsMatrix, Tensor, no_grad};
use nn::data::{batches, select_rows};
use nn::optimizer::clip_grad_norm;
use nn::{Dense, Float, Optimizer};

const LENGTH: usize = 4000;
/// Values the model sees.
const WINDOW: usize = 24;
/// Steps from the last value seen to the value to predict.
const HORIZON: usize = 12;
/// Standard deviation of the measurement noise. The noise in the target
/// cannot be predicted, so no model gets an error below this.
const NOISE: Float = 0.02;

const MAX_EPOCHS: usize = 200;
/// Stop after this many epochs without a better validation error.
const PATIENCE: usize = 20;
const BATCH_SIZE: usize = 64;

fn main() {
    let series = noisy_mackey_glass(LENGTH);

    // The oldest 70 % for training, then 15 % each for validation and test.
    // The ranges say where the *target* lies. The inputs of the first test
    // samples reach back into the validation part, which is fine: by then
    // those values are known.
    let train_end = LENGTH * 70 / 100;
    let validation_end = LENGTH * 85 / 100;
    let first_target = WINDOW + HORIZON - 1;

    let scale = Scale::of(&series[..train_end]);
    let scaled: Vec<Float> = series.iter().map(|&v| scale.apply(v)).collect();
    let train_set = windows(&scaled, first_target..train_end);
    let validation_set = windows(&scaled, train_end..validation_end);
    let test_set = windows(&scaled, validation_end..LENGTH);
    println!(
        "{} training, {} validation and {} test samples\n",
        train_set.x.nrows(),
        validation_set.x.nrows(),
        test_set.x.nrows()
    );

    let mut linear = Mlp::new(&[WINDOW, 1]);
    train("linear model", &mut linear, &train_set, &validation_set);
    let mut network = Mlp::new(&[WINDOW, 64, 64, 1]);
    train("network", &mut network, &train_set, &validation_set);

    // Only now look at the test part, once, in the units of the series.
    let last_value = test_set.x.slice(s![.., WINDOW - 1..]).to_owned();
    let mean = Array2::zeros(test_set.y.raw_dim());
    println!("typical error (RMSE) on the test part, lower is better:");
    for (name, predictions) in [
        ("always the mean", mean),
        ("nothing changes", last_value),
        ("linear model", linear.predict(&test_set.x)),
        ("network", network.predict(&test_set.x)),
    ] {
        let error = rmse(&predictions, &test_set.y) * scale.spread;
        println!("  {name:<18} {error:.4}");
    }
    println!("  {:<18} {NOISE:.4}", "(noise, the limit)");
}

/// The Mackey-Glass equation, one value per time unit:
///
/// ```text
/// dx/dt = 0.2 x(t - 17) / (1 + x(t - 17)^10) - 0.1 x(t)
/// ```
///
/// solved with small Euler steps, plus measurement noise.
fn noisy_mackey_glass(length: usize) -> Vec<Float> {
    const STEPS_PER_UNIT: usize = 10;
    const DELAY: usize = 17 * STEPS_PER_UNIT;
    // Left out, so that the arbitrary start has faded.
    const WARMUP: usize = 300;

    let mut x: Vec<Float> = vec![1.2; DELAY + 1];
    while x.len() < (WARMUP + length) * STEPS_PER_UNIT {
        let now = x[x.len() - 1];
        let delayed = x[x.len() - 1 - DELAY];
        let change = 0.2 * delayed / (1.0 + delayed.powi(10)) - 0.1 * now;
        x.push(now + change / STEPS_PER_UNIT as Float);
    }

    let noise = Normal::new(0.0, NOISE).expect("valid deviation");
    let mut rng = rand::rng();
    x.iter()
        .step_by(STEPS_PER_UNIT)
        .skip(WARMUP)
        .map(|v| v + noise.sample(&mut rng))
        .collect()
}

/// Shifts and scales values to mean 0 and standard deviation 1, the range
/// networks train best in.
struct Scale {
    mean: Float,
    spread: Float,
}

impl Scale {
    fn of(values: &[Float]) -> Self {
        let n = values.len() as Float;
        let mean = values.iter().sum::<Float>() / n;
        let variance =
            values.iter().map(|v| (v - mean).powi(2)).sum::<Float>() / n;
        Self {
            mean,
            spread: variance.sqrt(),
        }
    }

    fn apply(&self, value: Float) -> Float {
        (value - self.mean) / self.spread
    }
}

struct Samples {
    /// One window per row, oldest value first.
    x: Array2<Float>,
    /// The value `HORIZON` steps after the end of the window.
    y: Array2<Float>,
}

/// One sample for every target position in `targets`.
fn windows(series: &[Float], targets: Range<usize>) -> Samples {
    let n = targets.len();
    let start = targets.start - (WINDOW + HORIZON - 1);
    Samples {
        x: Array2::from_shape_fn((n, WINDOW), |(i, j)| series[start + i + j]),
        y: Array2::from_shape_fn((n, 1), |(i, _)| series[targets.start + i]),
    }
}

/// Dense layers with ReLU in between. The last layer has no activation,
/// because the output is a number and not a class.
#[derive(Clone)]
struct Mlp {
    layers: Vec<Dense>,
}

impl Mlp {
    /// `sizes` runs from inputs to outputs; `[n, 1]` is a linear model.
    fn new(sizes: &[usize]) -> Self {
        let layers = sizes.windows(2).map(|s| Dense::new(s[0], s[1]));
        Self {
            layers: layers.collect(),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let (last, hidden) = self.layers.split_last().expect("a layer");
        let x = hidden
            .iter()
            .fold(x.clone(), |x, layer| layer.forward(&x).relu());
        last.forward(&x)
    }

    fn predict(&self, x: &Array2<Float>) -> Array2<Float> {
        no_grad(|| {
            self.forward(&Tensor::new(x.clone()))
                .value()
                .matrix()
                .to_owned()
        })
    }

    fn params(&self) -> Vec<Tensor> {
        self.layers.iter().flat_map(Dense::params).collect()
    }
}

/// Trains until the validation error stops improving, and keeps the
/// weights of the best epoch (early stopping).
fn train(name: &str, model: &mut Mlp, train: &Samples, validation: &Samples) {
    println!("training the {name}");
    let params = model.params();
    let mut optimizer = Optimizer::adam(1e-3);
    let mut best = model.clone();
    let mut best_error = Float::INFINITY;
    let mut best_epoch = 0;

    for epoch in 1..=MAX_EPOCHS {
        // Shuffling *within* the training part is fine and helps.
        for batch in batches(train.x.nrows(), BATCH_SIZE, true) {
            let x = Tensor::new(select_rows(&train.x, &batch));
            let y = Tensor::new(select_rows(&train.y, &batch));
            let loss = model.forward(&x).mse(&y);
            for param in &params {
                param.zero_grad();
            }
            loss.backward();
            clip_grad_norm(&params, 1.0);
            optimizer.step(&params);
        }

        let error = rmse(&model.predict(&validation.x), &validation.y);
        if error < best_error {
            best = model.clone();
            best_error = error;
            best_epoch = epoch;
        }
        if epoch == 1 || epoch % 20 == 0 {
            let train_error = rmse(&model.predict(&train.x), &train.y);
            println!(
                "  epoch {epoch:3}: training error {train_error:.3}, \
                 validation error {error:.3}"
            );
        }
        if epoch - best_epoch >= PATIENCE {
            break;
        }
    }
    println!("  kept epoch {best_epoch}\n");
    *model = best;
}

/// Root mean squared error: the typical size of a miss.
fn rmse(predictions: &Array2<Float>, targets: &Array2<Float>) -> Float {
    let squares = (predictions - targets).mapv(|e| e * e);
    squares.mean().expect("at least one sample").sqrt()
}
