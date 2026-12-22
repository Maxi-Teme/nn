//! MNIST benchmark: trains a model on the 60,000 training digits and
//! measures it on the 10,000 test digits.
//!
//! Every run is seeded (same seed, same initial weights, batch order and
//! dropout masks) and records:
//!
//! - test accuracy several times per epoch, against the training time so
//!   far (evaluation time excluded), so models can be compared by the time
//!   they need to reach the same accuracy;
//! - the final test accuracy (after the last epoch, not the best one: no
//!   picking on the test set);
//! - parameter count, size in memory (`f32`), size of the saved model file,
//!   and inference speed.
//!
//! Results go to `data/results/mnist/<model>-seed<n>.json`, and `--compare`
//! prints a table over all of them.
//!
//! ```text
//! scripts/download_mnist.sh
//! cargo run --release --features accelerate --example mnist -- --model mlp
//! cargo run --release --features accelerate --example mnist -- --model cnn
//! cargo run --release --example mnist -- --compare data/results/mnist
//! ```
//!
//! Models (`--model`):
//!
//! - `mlp:800` (alias `mlp`): 784-800-10, ReLU, dropout after the hidden
//!   layer. Hidden sizes are separated by `x`: `mlp:1024x1024` has two.
//! - `cnn:8,16` (alias `cnn-small`): one block per number, each a 5x5
//!   convolution with that many channels (padding 2), ReLU and 2x2 max
//!   pooling, then a dense layer to the 10 classes.
//! - `cnn:32,64:128` (alias `cnn`): the same with hidden dense layers
//!   after the colon (sizes separated by `x`), each with ReLU and dropout.
//!
//! All models train the same way: Adam, mini-batches of 128, linear
//! warmup then cosine decay of the learning rate, softmax cross-entropy,
//! pixels standardized to mean 0 and standard deviation 1. No data
//! augmentation.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::Args;
use ndarray::{Array1, Array2, s};
use nn::conversions::one_hot_encode;
use nn::data::{batches, select_rows};
use nn::random::set_seed;
use nn::schedule::Schedule;
use nn::{Float, Layer, Loss, Optimizer, Sequential};
use serde::{Deserialize, Serialize};

const IMAGE: (usize, usize, usize) = (1, 28, 28);
const CLASSES: usize = 10;
/// Mean and standard deviation of the MNIST training pixels (in 0..1).
const PIXEL_MEAN: Float = 0.1307;
const PIXEL_STD: Float = 0.3081;
/// Rows per forward pass when evaluating. Bounds the memory of the
/// convolution's patch matrix.
const EVAL_CHUNK: usize = 250;

type Dataset = (Array2<Float>, Array1<usize>);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = Args::parse();
    let out_dir =
        PathBuf::from(args.get("out", "data/results/mnist".to_owned()));
    if let Some(dir) = args.get_opt("compare") {
        let targets = args.get("targets", "0.98,0.985,0.99,0.992".to_owned());
        args.finish();
        print_comparison(Path::new(&dir), &parse_list(&targets))?;
        return Ok(());
    }

    let data_dir = PathBuf::from(args.get("data", "data/mnist".to_owned()));
    let spec = ModelSpec::parse(&args.get("model", "mlp".to_owned()));
    let epochs = args.get("epochs", spec.default_epochs());
    let batch_size: usize = args.get("batch", 128);
    let learning_rate: Float = args.get("lr", 1e-3);
    let dropout: Float = args.get("dropout", 0.2);
    let seeds: Vec<u64> = parse_list(&args.get("seeds", "1,2,3".to_owned()));
    let evals_per_epoch: usize = args.get("evals-per-epoch", 4);
    let train_limit: usize = args.get("train-limit", 0);
    let test_limit: usize = args.get("test-limit", 0);
    let save = args.get("save-model", true);
    args.finish();

    let (train, test) = load_mnist(&data_dir, train_limit, test_limit)?;
    println!(
        "MNIST: {} training and {} test images, {} threads, {}-bit floats{}",
        train.0.nrows(),
        test.0.nrows(),
        rayon::current_num_threads(),
        8 * size_of::<Float>(),
        if cfg!(feature = "accelerate") {
            ", Accelerate"
        } else {
            ""
        }
    );
    let y_train = one_hot(&train.1)?;
    std::fs::create_dir_all(&out_dir)?;

    for &seed in &seeds {
        let settings = Settings {
            model: spec.name(),
            seed,
            epochs,
            batch_size,
            learning_rate,
            dropout,
            train_images: train.0.nrows(),
            test_images: test.0.nrows(),
        };
        println!("\n== {} seed {seed}: {epochs} epochs ==", spec.name());
        let result = run(
            &spec,
            settings,
            &train,
            &y_train,
            &test,
            evals_per_epoch,
            save,
        )?;
        let path =
            out_dir.join(format!("{}-seed{seed}.json", spec.file_name()));
        serde_json::to_writer_pretty(std::fs::File::create(&path)?, &result)?;
        println!(
            "final test accuracy {:.2}%, {:.1} s training, {} parameters, \
             saved model {:.2} MB -> {}",
            100.0 * result.final_accuracy,
            result.train_seconds,
            result.params,
            result.saved_model_bytes as f64 / 1e6,
            path.display()
        );
    }

    println!();
    print_comparison(&out_dir, &[0.98, 0.985, 0.99, 0.992])?;
    Ok(())
}

/// Trains one model with one seed and measures it.
fn run(
    spec: &ModelSpec,
    settings: Settings,
    (x_train, labels_train): &Dataset,
    y_train: &Array2<Float>,
    test: &Dataset,
    evals_per_epoch: usize,
    save: bool,
) -> Result<RunResult, Box<dyn std::error::Error>> {
    set_seed(settings.seed);
    let mut model = spec.build(settings.dropout);
    let params: usize = model.params().iter().map(|p| p.len()).sum();
    println!("{} parameters", params);

    let n = x_train.nrows();
    let steps_per_epoch = n.div_ceil(settings.batch_size);
    let total_steps = steps_per_epoch * settings.epochs;
    // Evaluate after every 1/evals_per_epoch of an epoch, the last time
    // exactly at its end.
    let evals = evals_per_epoch.clamp(1, steps_per_epoch);
    let checkpoint =
        |step_in_epoch: usize| step_in_epoch * evals / steps_per_epoch;
    let schedule = Schedule::warmup_cosine(
        settings.learning_rate,
        (total_steps / 50).min(500),
        total_steps,
        settings.learning_rate / 100.0,
    );
    model
        .set_loss_fn(Loss::new_scce())
        .set_optimizer(Optimizer::adam(schedule.at(0)));
    debug_assert_eq!(labels_train.len(), n);

    let mut curve = Vec::new();
    let mut train_time = Duration::ZERO;
    let (mut step, mut loss_sum, mut loss_count) = (0, 0.0, 0);
    for epoch in 0..settings.epochs {
        for batch in batches(n, settings.batch_size, true) {
            let start = Instant::now();
            let x = select_rows(x_train, &batch);
            let y = select_rows(y_train, &batch);
            model.set_learning_rate(schedule.at(step));
            loss_sum += wide(model.fit(&x, &y)?);
            train_time += start.elapsed();
            step += 1;
            loss_count += 1;

            let in_epoch = step - epoch * steps_per_epoch;
            if checkpoint(in_epoch) != checkpoint(in_epoch - 1) {
                let (accuracy, loss) = evaluate(&model, test)?;
                let point = CurvePoint {
                    epoch: step as f64 / steps_per_epoch as f64,
                    train_seconds: train_time.as_secs_f64(),
                    train_loss: loss_sum / loss_count as f64,
                    test_loss: loss,
                    test_accuracy: accuracy,
                };
                println!(
                    "epoch {:5.2}  {:7.1} s  train loss {:.4}  test loss \
                     {:.4}  test accuracy {:.2}%",
                    point.epoch,
                    point.train_seconds,
                    point.train_loss,
                    point.test_loss,
                    100.0 * point.test_accuracy
                );
                curve.push(point);
                (loss_sum, loss_count) = (0.0, 0);
            }
        }
        debug_assert_eq!(step, (epoch + 1) * steps_per_epoch);
    }

    // Inference speed over the whole test set (best of 3, after warmup).
    let mut inference = f64::INFINITY;
    for _ in 0..3 {
        let start = Instant::now();
        evaluate(&model, test)?;
        inference = inference.min(start.elapsed().as_secs_f64());
    }

    // The saved file holds the weights only: optimizer state (Adam keeps
    // two more numbers per weight) is not part of the model's size.
    let mut weights_only = model.clone();
    weights_only.set_optimizer(Optimizer::sgd(0.0));
    let model_path = PathBuf::from(format!(
        "data/models/mnist-{}-seed{}.json",
        spec.file_name(),
        settings.seed
    ));
    std::fs::create_dir_all("data/models")?;
    weights_only.save(&model_path)?;
    let saved_model_bytes = std::fs::metadata(&model_path)?.len();
    // Check the saved model gives the same answers.
    let reloaded = evaluate(&Sequential::load(&model_path)?, test)?.0;
    if !save {
        std::fs::remove_file(&model_path)?;
    }

    let last = curve.last().expect("at least one evaluation");
    assert!(
        (reloaded - last.test_accuracy).abs() < 1e-9,
        "reloaded model scores {reloaded}, trained model {}",
        last.test_accuracy
    );
    Ok(RunResult {
        final_accuracy: last.test_accuracy,
        final_test_loss: last.test_loss,
        train_seconds: last.train_seconds,
        params,
        param_bytes: params * size_of::<Float>(),
        saved_model_bytes,
        inference_us_per_image: 1e6 * inference / test.0.nrows() as f64,
        threads: rayon::current_num_threads(),
        accelerate: cfg!(feature = "accelerate"),
        settings,
        curve,
    })
}

/// Test accuracy and mean cross-entropy, in chunks to bound memory.
fn evaluate(
    model: &Sequential,
    (x, labels): &Dataset,
) -> Result<(f64, f64), nn::NNError> {
    let (mut correct, mut loss) = (0usize, 0.0f64);
    for start in (0..x.nrows()).step_by(EVAL_CHUNK) {
        let end = (start + EVAL_CHUNK).min(x.nrows());
        let logits = model.predict(&x.slice(s![start..end, ..]).to_owned())?;
        for (row, &label) in logits
            .rows()
            .into_iter()
            .zip(&labels.as_slice().expect("contiguous")[start..end])
        {
            let (best, max) = row.iter().enumerate().fold(
                (0, Float::NEG_INFINITY),
                |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                },
            );
            correct += usize::from(best == label);
            let log_sum: f64 =
                row.iter().map(|&v| wide(v - max).exp()).sum::<f64>().ln()
                    + wide(max);
            loss += log_sum - wide(row[label]);
        }
    }
    let n = x.nrows() as f64;
    Ok((correct as f64 / n, loss / n))
}

/// What a run was trained with.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Settings {
    model: String,
    seed: u64,
    epochs: usize,
    batch_size: usize,
    learning_rate: Float,
    dropout: Float,
    train_images: usize,
    test_images: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CurvePoint {
    epoch: f64,
    /// Training time up to this point, without evaluation.
    train_seconds: f64,
    /// Mean training loss since the previous point.
    train_loss: f64,
    test_loss: f64,
    test_accuracy: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RunResult {
    settings: Settings,
    final_accuracy: f64,
    final_test_loss: f64,
    train_seconds: f64,
    params: usize,
    param_bytes: usize,
    saved_model_bytes: u64,
    inference_us_per_image: f64,
    threads: usize,
    accelerate: bool,
    curve: Vec<CurvePoint>,
}

/// A model architecture, parsed from `--model`.
#[derive(Debug, Clone, PartialEq)]
enum ModelSpec {
    Mlp {
        hidden: Vec<usize>,
    },
    Cnn {
        channels: Vec<usize>,
        hidden: Vec<usize>,
    },
}

impl ModelSpec {
    fn parse(text: &str) -> Self {
        let text = match text {
            "mlp" => "mlp:800",
            "cnn-small" => "cnn:8,16",
            "cnn" => "cnn:32,64:128",
            other => other,
        };
        let sizes = |list: &str, sep: char| -> Vec<usize> {
            list.split(sep)
                .filter(|s| !s.is_empty())
                .map(|s| {
                    s.parse().unwrap_or_else(|_| {
                        panic!("bad size {s:?} in --model {text}")
                    })
                })
                .collect()
        };
        match text.split_once(':') {
            Some(("mlp", hidden)) => Self::Mlp {
                hidden: sizes(hidden, 'x'),
            },
            Some(("cnn", rest)) => {
                let (channels, hidden) =
                    rest.split_once(':').unwrap_or((rest, ""));
                let channels = sizes(channels, ',');
                assert!(
                    !channels.is_empty(),
                    "--model cnn needs channels, e.g. cnn:8,16"
                );
                Self::Cnn {
                    channels,
                    hidden: sizes(hidden, 'x'),
                }
            }
            _ => panic!(
                "unknown --model {text:?}: use mlp, cnn-small, cnn, \
                 mlp:<sizes, e.g. 1024x1024> or cnn:<channels, e.g. 16,32>[:<dense sizes>]"
            ),
        }
    }

    fn name(&self) -> String {
        let join = |v: &[usize], sep: &str| {
            v.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(sep)
        };
        match self {
            Self::Mlp { hidden } => format!("mlp:{}", join(hidden, "x")),
            Self::Cnn { channels, hidden } if hidden.is_empty() => {
                format!("cnn:{}", join(channels, ","))
            }
            Self::Cnn { channels, hidden } => {
                format!("cnn:{}:{}", join(channels, ","), join(hidden, "x"))
            }
        }
    }

    fn file_name(&self) -> String {
        self.name().replace([':', ',', 'x'], "-")
    }

    fn default_epochs(&self) -> usize {
        match self {
            Self::Mlp { .. } => 20,
            Self::Cnn { .. } => 12,
        }
    }

    fn build(&self, dropout: Float) -> Sequential {
        let mut model = Sequential::new();
        let (mlp_hidden, mut width) = match self {
            Self::Mlp { hidden } => (hidden, IMAGE.0 * IMAGE.1 * IMAGE.2),
            Self::Cnn { channels, hidden } => {
                let mut shape = IMAGE;
                for &c in channels {
                    let conv = nn::Conv2d::new(shape, c, 5, 1, 2);
                    let pool = nn::MaxPool2d::new(conv.output_shape(), 2);
                    shape = pool.output_shape();
                    model
                        .add_layer(Layer::Conv2d(conv))
                        .add_layer(Layer::new_relu())
                        .add_layer(Layer::MaxPool2d(pool));
                }
                (hidden, shape.0 * shape.1 * shape.2)
            }
        };
        let percent = (dropout * 100.0).round() as u32;
        for &size in mlp_hidden {
            model
                .add_layer(Layer::new_dense(width, size))
                .add_layer(Layer::new_relu());
            if percent > 0 {
                model.add_layer(Layer::new_dropout(size, percent, 100));
            }
            width = size;
        }
        model.add_layer(Layer::new_dense(width, CLASSES));
        model
    }
}

/// Loads the four IDX files, standardizes the pixels, and keeps the first
/// `train_limit` / `test_limit` images (0 = all).
fn load_mnist(
    dir: &Path,
    train_limit: usize,
    test_limit: usize,
) -> Result<(Dataset, Dataset), Box<dyn std::error::Error>> {
    let pixels = IMAGE.1 * IMAGE.2;
    let load = |images: &str,
                labels: &str,
                limit: usize|
     -> Result<Dataset, Box<dyn std::error::Error>> {
        let x: Vec<Float> = mnist_read::read_data(
            idx_path(dir, images)?.to_str().expect("utf-8 path"),
        )
        .into_iter()
        .map(|p| (p as Float / 255.0 - PIXEL_MEAN) / PIXEL_STD)
        .collect();
        let y: Vec<usize> = mnist_read::read_labels(
            idx_path(dir, labels)?.to_str().expect("utf-8 path"),
        )
        .into_iter()
        .map(usize::from)
        .collect();
        let mut x = Array2::from_shape_vec((x.len() / pixels, pixels), x)?;
        let mut y = Array1::from_vec(y);
        assert_eq!(
            x.nrows(),
            y.len(),
            "{images} and {labels} differ in length"
        );
        if limit > 0 && limit < y.len() {
            x = x.slice(s![..limit, ..]).to_owned();
            y = y.slice(s![..limit]).to_owned();
        }
        Ok((x, y))
    };
    Ok((
        load("train-images", "train-labels", train_limit)?,
        load("t10k-images", "t10k-labels", test_limit)?,
    ))
}

/// `train-images.idx3-ubyte` or `train-images-idx3-ubyte` (both names are
/// in circulation).
fn idx_path(
    dir: &Path,
    stem: &str,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let kind = if stem.ends_with("images") {
        "idx3"
    } else {
        "idx1"
    };
    for sep in ['.', '-'] {
        let path = dir.join(format!("{stem}{sep}{kind}-ubyte"));
        if path.exists() {
            return Ok(path);
        }
    }
    Err(format!(
        "{stem} not found in {}: run scripts/download_mnist.sh",
        dir.display()
    )
    .into())
}

fn one_hot(labels: &Array1<usize>) -> Result<Array2<Float>, nn::NNError> {
    let mut y = one_hot_encode(labels.mapv(|l| l as Float))?;
    // Every class must have a column, even if a small slice misses one.
    if y.ncols() < CLASSES {
        let mut full = Array2::zeros((y.nrows(), CLASSES));
        full.slice_mut(s![.., ..y.ncols()]).assign(&y);
        y = full;
    }
    Ok(y)
}

fn parse_list<T: std::str::FromStr>(text: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    text.split(',')
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|e| panic!("bad list entry {s:?}: {e:?}"))
        })
        .collect()
}

/// Prints one row per model over every result file in `dir`: accuracy
/// (mean and spread over seeds), size, speed, and the training time each
/// model needed to first reach every accuracy in `targets`.
fn print_comparison(
    dir: &Path,
    targets: &[f64],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut by_model: BTreeMap<String, Vec<RunResult>> = BTreeMap::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "json") {
            let result: RunResult =
                serde_json::from_reader(std::fs::File::open(&path)?)?;
            by_model
                .entry(result.settings.model.clone())
                .or_default()
                .push(result);
        }
    }
    if by_model.is_empty() {
        println!("no results in {}", dir.display());
        return Ok(());
    }

    let mut header = "| model | params | weights (f32) | saved file | epochs | seeds | test accuracy | train time | time/epoch | inference |".to_owned();
    let mut rule =
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned();
    for target in targets {
        header += &format!(" to {:.1}% |", 100.0 * target);
        rule += "---:|";
    }
    println!("{header}\n{rule}");

    let mut models: Vec<_> = by_model.into_iter().collect();
    models.sort_by_key(|(_, runs)| runs[0].params);
    for (model, runs) in models {
        let accuracies: Vec<f64> =
            runs.iter().map(|r| r.final_accuracy).collect();
        let (mean, spread) = mean_std(&accuracies);
        let train =
            mean_std(&runs.iter().map(|r| r.train_seconds).collect::<Vec<_>>())
                .0;
        let epochs = runs[0].settings.epochs;
        let inference = mean_std(
            &runs
                .iter()
                .map(|r| r.inference_us_per_image)
                .collect::<Vec<_>>(),
        )
        .0;
        let mut row = format!(
            "| {model} | {} | {} | {} | {epochs} | {} | {:.2}% ± {:.2} | {} | {} | {:.0} µs/img |",
            runs[0].params,
            megabytes(runs[0].param_bytes as f64),
            megabytes(runs[0].saved_model_bytes as f64),
            runs.len(),
            100.0 * mean,
            100.0 * spread,
            duration(train),
            duration(train / epochs as f64),
            inference,
        );
        for &target in targets {
            let reached: Vec<f64> = runs
                .iter()
                .filter_map(|r| {
                    r.curve
                        .iter()
                        .find(|p| p.test_accuracy >= target)
                        .map(|p| p.train_seconds)
                })
                .collect();
            row += &match reached.len() {
                0 => " – |".to_owned(),
                k if k == runs.len() => {
                    format!(" {} |", duration(mean_std(&reached).0))
                }
                k => format!(
                    " {} ({k}/{}) |",
                    duration(mean_std(&reached).0),
                    runs.len()
                ),
            };
        }
        println!("{row}");
    }
    println!(
        "\ntest accuracy: after the last epoch, mean ± standard deviation over seeds. \
         \"to X%\": training time until the test accuracy first reached X% (mean over \
         the seeds that reached it; checked --evals-per-epoch times per epoch). \
         Times exclude evaluation."
    );
    Ok(())
}

fn mean_std(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
        / (n - 1.0).max(1.0);
    (mean, var.sqrt())
}

fn megabytes(bytes: f64) -> String {
    if bytes >= 1e6 {
        format!("{:.2} MB", bytes / 1e6)
    } else {
        format!("{:.0} kB", bytes / 1e3)
    }
}

fn duration(seconds: f64) -> String {
    if seconds >= 120.0 {
        format!("{:.1} min", seconds / 60.0)
    } else {
        format!("{seconds:.1} s")
    }
}

/// A tensor number as `f64`, for sums over many values. (`Float` is
/// already `f64` with the `f64` feature, hence the allow.)
#[allow(clippy::unnecessary_cast)]
fn wide(v: Float) -> f64 {
    v as f64
}
