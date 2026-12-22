//! Forecasting a time series, and a comparison of the layers that can do
//! it: dense layers (MLP), 1-D convolutions (CNN), and the recurrent GRU
//! and LSTM.
//!
//! ```text
//! cargo run --release --features accelerate --example time_series
//! cargo run --release --example time_series -- --models gru:32,lstm:32 --seeds 1
//! ```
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
//!
//! # The models (`--models`, separated by commas)
//!
//! - `linear`: one dense layer from the 24 values to the prediction.
//! - `mlp:64x64`: dense layers of these sizes with ReLU, then the output.
//!   It sees the window as 24 unrelated numbers.
//! - `cnn:16x32:32`: per number before the colon, a 1-D convolution with
//!   that many channels (kernel 5, padding 2), ReLU and max pooling by 2;
//!   then dense layers of the sizes after the colon (optional) and the
//!   output. The same small filters slide along the window, so a pattern
//!   is recognized wherever it appears.
//! - `gru:32`, `lstm:32`: a recurrent layer with a state of that size
//!   reads the window one value at a time; a dense layer turns its last
//!   state into the prediction. `gru:32x32` stacks two.
//!
//! Every model trains the same way: Adam (learning rate `--lr`), batches
//! of 64, gradients clipped to norm 1, early stopping on the validation
//! error (at most `--max-epochs`, stop after `--patience` epochs without
//! improvement, keep the best epoch). Each model is trained once per seed
//! in `--seeds`; the seed fixes initial weights and batch order. The series
//! itself is the same for every run.
//!
//! The table reports the test error (mean and spread over the seeds), the
//! parameters, training time (including the validation pass of every
//! epoch), epochs, the size of the saved model file, and the prediction
//! time per sample for the whole test set at once. The saved models go to
//! `data/models/time_series/`.

mod common;

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

use common::Args;
use ndarray::{Array2, s};
use ndarray_rand::rand::SeedableRng;
use ndarray_rand::rand::rngs::StdRng;
use ndarray_rand::rand_distr::{Distribution, Normal};
use nn::autograd::{AsMatrix, Tensor, no_grad};
use nn::data::{batches, select_rows};
use nn::optimizer::clip_grad_norm;
use nn::random::set_seed;
use nn::recurrent::Output;
use nn::{Float, Layer, Optimizer};

const LENGTH: usize = 4000;
/// Values the model sees.
const WINDOW: usize = 24;
/// Steps from the last value seen to the value to predict.
const HORIZON: usize = 12;
/// Standard deviation of the measurement noise. The noise in the target
/// cannot be predicted, so no model gets an error below this.
const NOISE: Float = 0.02;
/// Seed of the measurement noise.
const DATA_SEED: u64 = 0;
const BATCH_SIZE: usize = 64;
/// Kernel size of the convolutions.
const KERNEL: usize = 5;

const DEFAULT_MODELS: &str = "linear,mlp:64x64,cnn:16x32:32,gru:32,lstm:32";

struct Settings {
    learning_rate: Float,
    max_epochs: usize,
    patience: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = Args::parse();
    let specs = args.get("models", DEFAULT_MODELS.to_owned());
    let seeds = args.get("seeds", "1,2,3".to_owned());
    let settings = Settings {
        learning_rate: args.get("lr", 1e-3),
        max_epochs: args.get("max-epochs", 200),
        patience: args.get("patience", 20),
    };
    let out_dir =
        PathBuf::from(args.get("out", "data/models/time_series".to_owned()));
    args.finish();
    let specs: Vec<ModelSpec> =
        specs.split(',').map(ModelSpec::parse).collect();
    let seeds: Vec<u64> = seeds
        .split(',')
        .map(|s| s.trim().parse().expect("seeds are whole numbers"))
        .collect();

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
    let data = Data {
        train: windows(&scaled, first_target..train_end),
        validation: windows(&scaled, train_end..validation_end),
        test: windows(&scaled, validation_end..LENGTH),
    };
    println!(
        "{} training, {} validation and {} test samples, {} threads, \
         {}-bit floats{}\n",
        data.train.x.nrows(),
        data.validation.x.nrows(),
        data.test.x.nrows(),
        rayon::current_num_threads(),
        8 * size_of::<Float>(),
        if cfg!(feature = "accelerate") {
            ", Accelerate"
        } else {
            ""
        }
    );
    std::fs::create_dir_all(&out_dir)?;

    let mut rows = Vec::new();
    for spec in &specs {
        let mut runs = Vec::new();
        for &seed in &seeds {
            let path =
                out_dir.join(format!("{}-seed{seed}.nn", spec.file_name()));
            let run = run(spec, seed, &data, &settings, &path)?;
            println!(
                "{:<14} seed {seed}: kept epoch {:3} of {:3}, test error \
                 {:.4}, {:.1} s",
                spec.name,
                run.best_epoch,
                run.epochs,
                run.test_rmse * scale.spread,
                run.seconds
            );
            runs.push(run);
        }
        rows.push((spec.name.clone(), runs));
    }

    // Baselines need no training.
    let last_value = data.test.x.slice(s![.., WINDOW - 1..]).to_owned();
    let mean = Array2::zeros(data.test.y.raw_dim());
    let baseline =
        |predictions| rmse(&predictions, &data.test.y) * scale.spread;

    println!(
        "\ntypical error (RMSE) on the test part in the units of the series, \
         lower is better; mean ± standard deviation over {} seed(s)\n",
        seeds.len()
    );
    println!(
        "| model | test RMSE | parameters | training | per epoch | epochs \
         (kept) | file | predict |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    println!("| always the mean | {:.4} | | | | | | |", baseline(mean));
    println!(
        "| nothing changes | {:.4} | | | | | | |",
        baseline(last_value)
    );
    for (name, runs) in &rows {
        let errors: Vec<f64> = runs
            .iter()
            .map(|r| wide(r.test_rmse * scale.spread))
            .collect();
        let (error, spread) = mean_and_sd(&errors);
        let average = |f: &dyn Fn(&Run) -> f64| {
            runs.iter().map(f).sum::<f64>() / runs.len() as f64
        };
        let seconds = average(&|r| r.seconds);
        let epochs = average(&|r| r.epochs as f64);
        println!(
            "| {name} | {error:.4} ± {spread:.4} | {} | {seconds:.1} s | \
             {:.0} ms | {epochs:.0} ({:.0}) | {:.1} kB | {:.2} µs |",
            runs[0].params,
            1e3 * seconds / epochs,
            average(&|r| r.best_epoch as f64),
            runs[0].file_bytes as f64 / 1e3,
            average(&|r| r.predict_us),
        );
    }
    println!("| (noise, the limit) | {NOISE:.4} | | | | | | |");
    Ok(())
}

/// Training, validation and test samples.
struct Data {
    train: Samples,
    validation: Samples,
    test: Samples,
}

/// What one training run gave.
struct Run {
    /// In scaled units.
    test_rmse: Float,
    params: usize,
    seconds: f64,
    epochs: usize,
    best_epoch: usize,
    file_bytes: u64,
    /// Prediction time per sample, for the whole test set at once.
    predict_us: f64,
}

/// Trains one model with one seed, saves it to `path` and measures it.
fn run(
    spec: &ModelSpec,
    seed: u64,
    data: &Data,
    settings: &Settings,
    path: &Path,
) -> Result<Run, Box<dyn std::error::Error>> {
    set_seed(seed);
    let mut model = spec.build();
    let params = model.params().iter().map(Tensor::len).sum();

    let start = Instant::now();
    let (epochs, best_epoch) = train(&mut model, data, settings);
    let seconds = start.elapsed().as_secs_f64();

    let test_rmse = rmse(&model.predict(&data.test.x), &data.test.y);
    let mut predict_seconds = f64::INFINITY;
    for _ in 0..3 {
        let start = Instant::now();
        model.predict(&data.test.x);
        predict_seconds = predict_seconds.min(start.elapsed().as_secs_f64());
    }

    nn::format::save(&model.layers, path)?;
    let file_bytes = std::fs::metadata(path)?.len();
    // The saved model gives the same answers.
    let reloaded = Model {
        layers: nn::format::load(path)?,
    };
    assert_eq!(reloaded.predict(&data.test.x), model.predict(&data.test.x));

    Ok(Run {
        test_rmse,
        params,
        seconds,
        epochs,
        best_epoch,
        file_bytes,
        predict_us: 1e6 * predict_seconds / data.test.x.nrows() as f64,
    })
}

/// A parsed `--models` entry.
struct ModelSpec {
    name: String,
    kind: Kind,
}

enum Kind {
    Linear,
    Mlp(Vec<usize>),
    Cnn {
        channels: Vec<usize>,
        dense: Vec<usize>,
    },
    Gru(Vec<usize>),
    Lstm(Vec<usize>),
}

impl ModelSpec {
    fn parse(spec: &str) -> Self {
        let spec = spec.trim();
        let sizes = |part: &str| -> Vec<usize> {
            part.split('x')
                .filter(|s| !s.is_empty())
                .map(|s| {
                    s.parse().unwrap_or_else(|_| {
                        panic!("bad size {s:?} in {spec:?}")
                    })
                })
                .collect()
        };
        let (kind, rest) = spec.split_once(':').unwrap_or((spec, ""));
        let kind = match kind {
            "linear" => Kind::Linear,
            "mlp" => Kind::Mlp(sizes(rest)),
            "cnn" => {
                let (channels, dense) =
                    rest.split_once(':').unwrap_or((rest, ""));
                Kind::Cnn {
                    channels: sizes(channels),
                    dense: sizes(dense),
                }
            }
            "gru" | "lstm" => {
                let hidden = sizes(rest);
                assert!(
                    !hidden.is_empty(),
                    "{spec}: give the state size, e.g. {kind}:32"
                );
                if kind == "gru" {
                    Kind::Gru(hidden)
                } else {
                    Kind::Lstm(hidden)
                }
            }
            _ => panic!(
                "unknown model {spec:?}; use linear, mlp:64x64, cnn:16x32:32, \
                 gru:32 or lstm:32"
            ),
        };
        Self {
            name: spec.to_owned(),
            kind,
        }
    }

    fn file_name(&self) -> String {
        self.name.replace(':', "-")
    }

    fn build(&self) -> Model {
        let mut layers = Vec::new();
        // Input columns of the next layer.
        let mut width = WINDOW;
        // Dense layers of `sizes`, each followed by ReLU.
        fn dense_stack(
            layers: &mut Vec<Layer>,
            width: &mut usize,
            sizes: &[usize],
        ) {
            for &size in sizes {
                layers.push(Layer::new_dense(*width, size));
                layers.push(Layer::new_relu());
                *width = size;
            }
        }
        match &self.kind {
            Kind::Linear => {}
            Kind::Mlp(sizes) => dense_stack(&mut layers, &mut width, sizes),
            Kind::Cnn { channels, dense } => {
                // One channel in: the series itself.
                let mut previous = 1;
                for &c in channels {
                    layers.push(Layer::new_conv1d(
                        previous,
                        c,
                        KERNEL,
                        1,
                        KERNEL / 2,
                    ));
                    layers.push(Layer::new_relu());
                    layers.push(Layer::new_max_pool1d(c, 2));
                    previous = c;
                }
                width = layers
                    .iter()
                    .fold(WINDOW, |width, layer| layer.n_outputs(width));
                dense_stack(&mut layers, &mut width, dense);
            }
            Kind::Gru(sizes) | Kind::Lstm(sizes) => {
                let mut features = 1;
                for (i, &hidden) in sizes.iter().enumerate() {
                    let output = if i + 1 == sizes.len() {
                        Output::Last
                    } else {
                        Output::Sequence
                    };
                    layers.push(match self.kind {
                        Kind::Gru(_) => {
                            Layer::new_gru(features, hidden, output)
                        }
                        _ => Layer::new_lstm(features, hidden, output),
                    });
                    features = hidden;
                }
                width = features;
            }
        }
        // The output: a number, so no activation.
        layers.push(Layer::new_dense(width, 1));
        Model { layers }
    }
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

    // The noise has its own fixed seed: every run and every model sees the
    // same series, whatever `--seeds` says.
    let noise = Normal::new(0.0, NOISE).expect("valid deviation");
    let mut rng = StdRng::seed_from_u64(DATA_SEED);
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

/// A stack of layers that predicts one number per sample.
#[derive(Clone)]
struct Model {
    layers: Vec<Layer>,
}

impl Model {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.layers
            .iter()
            .fold(x.clone(), |x, layer| layer.forward(&x, true))
    }

    fn predict(&self, x: &Array2<Float>) -> Array2<Float> {
        no_grad(|| {
            let x = Tensor::new(x.clone());
            let y = self
                .layers
                .iter()
                .fold(x, |x, layer| layer.forward(&x, false));
            y.value().matrix().to_owned()
        })
    }

    fn params(&self) -> Vec<Tensor> {
        self.layers.iter().flat_map(Layer::params).collect()
    }
}

/// Trains until the validation error stops improving, and keeps the
/// weights of the best epoch (early stopping). Returns the number of
/// epochs run and the best one.
fn train(
    model: &mut Model,
    data: &Data,
    settings: &Settings,
) -> (usize, usize) {
    let (train, validation) = (&data.train, &data.validation);
    let params = model.params();
    let mut optimizer = Optimizer::adam(settings.learning_rate);
    let mut best = model.clone();
    let mut best_error = Float::INFINITY;
    let mut best_epoch = 0;

    let mut epoch = 0;
    while epoch < settings.max_epochs && epoch - best_epoch < settings.patience
    {
        epoch += 1;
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
    }
    *model = best;
    (epoch, best_epoch)
}

/// Root mean squared error: the typical size of a miss.
fn rmse(predictions: &Array2<Float>, targets: &Array2<Float>) -> Float {
    let squares = (predictions - targets).mapv(|e| e * e);
    squares.mean().expect("at least one sample").sqrt()
}

fn mean_and_sd(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, variance.sqrt())
}

/// A tensor number as `f64`. (`Float` is already `f64` with the `f64`
/// feature, hence the allow.)
#[allow(clippy::unnecessary_cast)]
fn wide(v: Float) -> f64 {
    v as f64
}
