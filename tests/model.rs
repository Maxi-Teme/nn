mod common;

use common::{random, temp_path};
use ndarray::{Array2, array};
use nn::data::one_hot;
use nn::recurrent::Output;
use nn::{
    Dense, Dropout, Error, Gru, Loss, Optimizer, ReLU, Sequential, Sigmoid,
    Softmax, Tanh,
};
use nn::{Float, Layer};

/// Two well separated clusters: class 0 around (-2, -2), class 1 around
/// (2, 2).
fn two_blobs(n: usize) -> (Array2<Float>, Array2<Float>) {
    let mut x = random(2 * n, 2, -0.5, 0.5);
    let mut labels = vec![0; 2 * n];
    for i in 0..2 * n {
        let (offset, class) = if i < n { (-2.0, 0) } else { (2.0, 1) };
        x[(i, 0)] += offset;
        x[(i, 1)] += offset;
        labels[i] = class;
    }
    (x, one_hot(&labels, 2).unwrap())
}

fn train(
    model: &mut Sequential,
    x: &Array2<Float>,
    y: &Array2<Float>,
) -> Float {
    let before = model.loss(x, y).unwrap();
    for _ in 0..200 {
        model.train_step(x, y).unwrap();
    }
    let after = model.loss(x, y).unwrap();
    assert!(after < before, "loss went from {before} to {after}");
    after
}

fn small_model() -> Sequential {
    let mut model = Sequential::new();
    model
        .add(Dense::new(2, 8))
        .add(ReLU)
        .add(Dense::new(8, 2))
        .set_optimizer(Optimizer::sgd(0.1));
    model
}

#[test]
fn defaults_are_softmax_cross_entropy_and_adam() {
    let model = Sequential::new();
    assert_eq!(model.loss_function(), Loss::SoftmaxCrossEntropy);
    assert!(matches!(model.optimizer(), Optimizer::Adam(_)));
    assert_eq!(model.optimizer().learning_rate(), 1e-3);
}

#[test]
fn learns_two_blobs_with_softmax_cross_entropy() {
    let (x, y) = two_blobs(50);
    let mut model = small_model();
    train(&mut model, &x, &y);
    assert_eq!(model.accuracy(&x, &y).unwrap(), 1.0);
}

#[test]
fn learns_two_blobs_with_softmax_layer_and_cross_entropy() {
    let (x, y) = two_blobs(50);
    let mut model = small_model();
    model.add(Softmax).set_loss(Loss::CrossEntropy);

    train(&mut model, &x, &y);
    assert_eq!(model.accuracy(&x, &y).unwrap(), 1.0);
}

#[test]
fn train_epoch_learns_two_blobs_in_mini_batches() {
    let (x, y) = two_blobs(50);
    let mut model = small_model();

    let before = model.loss(&x, &y).unwrap();
    for _ in 0..20 {
        // 100 samples in batches of 16: the last batch has 4.
        model.train_epoch(&x, &y, 16).unwrap();
    }
    assert!(model.loss(&x, &y).unwrap() < before);
    assert_eq!(model.accuracy(&x, &y).unwrap(), 1.0);
}

/// y = sin(x0) + x1 / 2, learned with the regression losses and every
/// activation.
#[test]
fn regression_losses_learn_a_smooth_function() {
    let x = random(200, 2, -2.0, 2.0);
    let y = Array2::from_shape_fn((200, 1), |(i, _)| {
        x[(i, 0)].sin() + x[(i, 1)] / 2.0
    });
    for loss in [Loss::MeanSquaredError, Loss::Huber { delta: 0.5 }] {
        for activation in [Layer::from(ReLU), Sigmoid.into(), Tanh.into()] {
            let mut model = Sequential::new();
            model
                .add(Dense::new(2, 16))
                .add(activation.clone())
                .add(Dense::new(16, 1))
                .set_loss(loss)
                .set_optimizer(Optimizer::adam(1e-2));
            let before = model.loss(&x, &y).unwrap();
            for _ in 0..60 {
                model.train_epoch(&x, &y, 32).unwrap();
            }
            let after = model.loss(&x, &y).unwrap();
            assert!(
                after < before / 4.0,
                "{loss:?} {activation:?}: {before} -> {after}"
            );
        }
    }
}

#[test]
fn gradient_clipping_limits_the_step() {
    // One huge target makes a huge gradient; with clipping, SGD with
    // learning rate 1 moves the parameters by at most 1 in total.
    let x = array![[1.0, 1.0]];
    let y = array![[1e6]];
    let mut model = Sequential::new();
    model
        .add(Dense::new(2, 1))
        .set_loss(Loss::MeanSquaredError)
        .set_optimizer(Optimizer::sgd(1.0))
        .set_max_grad_norm(Some(1.0));
    let before: Vec<_> =
        model.params().iter().map(|p| p.value().clone()).collect();
    model.train_step(&x, &y).unwrap();
    let moved: Float = model
        .params()
        .iter()
        .zip(&before)
        .map(|(p, b)| (&*p.value() - b).mapv(|d| d * d).sum())
        .sum::<Float>()
        .sqrt();
    assert!((moved - 1.0).abs() < 1e-4, "moved {moved}");
}

#[test]
fn train_epoch_rejects_zero_batch_size() {
    let (x, y) = two_blobs(5);
    let err = small_model().train_epoch(&x, &y, 0).unwrap_err();
    assert!(matches!(err, Error::ZeroBatchSize), "{err}");
}

#[test]
fn zero_learning_rate_leaves_model_unchanged() {
    let (x, y) = two_blobs(5);
    let mut model = small_model();
    model.optimizer_mut().set_learning_rate(0.0);
    let before = model.predict(&x).unwrap();
    model.train_step(&x, &y).unwrap();
    assert_eq!(model.predict(&x).unwrap(), before);
}

#[test]
fn output_width_follows_the_layers() {
    let mut model = Sequential::new();
    model
        .add(Gru::new(3, 5, Output::Sequence))
        .add(Gru::new(5, 4, Output::Last))
        .add(Dense::new(4, 2));
    // Any number of steps of 3 features.
    assert_eq!(model.output_width(3 * 7).unwrap(), 2);
    assert_eq!(model.output_width(3).unwrap(), 2);
    assert_eq!(
        model.n_params(),
        3 * 5 * (3 + 5 + 2) + 3 * 4 * (5 + 4 + 2) + 10
    );
}

// ---------------------------------------------------------------- errors

#[test]
fn empty_model_is_an_error() {
    let err = Sequential::new().predict(&array![[1.0]]).unwrap_err();
    assert!(matches!(err, Error::EmptyModel), "{err}");
}

#[test]
fn wrong_input_width_is_an_error() {
    let err = small_model().predict(&random(3, 5, 0.0, 1.0)).unwrap_err();
    assert!(matches!(err, Error::ShapeMismatch { .. }), "{err}");
}

#[test]
fn sequence_rows_that_are_not_whole_steps_are_an_error() {
    let mut model = Sequential::new();
    model
        .add(Gru::new(3, 4, Output::Last))
        .add(Dense::new(4, 1));
    let err = model.predict(&random(2, 10, 0.0, 1.0)).unwrap_err();
    assert!(matches!(err, Error::ShapeMismatch { .. }), "{err}");
}

#[test]
fn layers_that_do_not_chain_are_an_error() {
    let mut model = Sequential::new();
    model.add(Dense::new(2, 4)).add(Dense::new(5, 2));
    let err = model.predict(&random(3, 2, 0.0, 1.0)).unwrap_err();
    assert!(matches!(err, Error::ShapeMismatch { .. }), "{err}");
}

#[test]
fn non_finite_inputs_are_an_error() {
    let (mut x, y) = two_blobs(5);
    x[(0, 0)] = Float::NAN;
    let err = small_model().train_step(&x, &y).unwrap_err();
    assert!(matches!(err, Error::NonFinite { what: "inputs" }), "{err}");
}

#[test]
fn target_shape_mismatch_is_an_error() {
    let (x, _) = two_blobs(5);
    let y = Array2::zeros((x.nrows(), 3));
    let err = small_model().train_step(&x, &y).unwrap_err();
    assert!(matches!(err, Error::ShapeMismatch { .. }), "{err}");
}

// ---------------------------------------------------------------- save/load

#[test]
fn save_load_preserves_predictions_loss_and_optimizer() {
    let mut model = Sequential::new();
    model
        .add(Dense::new(3, 4))
        .add(ReLU)
        .add(Dense::new(4, 2))
        .add(Softmax)
        .set_loss(Loss::CrossEntropy)
        .set_optimizer(Optimizer::sgd_momentum(0.05, 0.9))
        .set_max_grad_norm(Some(2.0));

    let path = temp_path("save_load_preserves_predictions");
    model.save(&path).unwrap();
    let loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let x = random(5, 3, -1.0, 1.0);
    assert_eq!(loaded.predict(&x).unwrap(), model.predict(&x).unwrap());
    assert_eq!(loaded.loss_function(), Loss::CrossEntropy);
    assert_eq!(loaded.optimizer().learning_rate(), 0.05);
}

#[test]
fn optimizer_reset_makes_the_saved_file_smaller() {
    let (x, y) = two_blobs(10);
    let mut model = small_model();
    model.set_optimizer(Optimizer::adam(1e-2));
    model.train_step(&x, &y).unwrap();

    let size = |model: &Sequential, name| {
        let path = temp_path(name);
        model.save(&path).unwrap();
        let bytes = std::fs::metadata(&path).unwrap().len();
        std::fs::remove_file(&path).ok();
        bytes
    };
    let with_state = size(&model, "optimizer_reset_with");
    model.optimizer_mut().reset();
    let without = size(&model, "optimizer_reset_without");
    assert!(without * 2 < with_state, "{without} vs {with_state}");
}

/// Regression: a loaded Dropout layer used to have an empty mask and panic.
#[test]
fn loaded_model_with_dropout_can_predict() {
    let mut model = Sequential::new();
    model
        .add(Dense::new(3, 4))
        .add(Dropout::new(0.1))
        .add(Dense::new(4, 2));

    let path = temp_path("loaded_model_with_dropout_can_predict");
    model.save(&path).unwrap();
    let loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let x = random(5, 3, -1.0, 1.0);
    assert_eq!(loaded.predict(&x).unwrap().shape(), &[5, 2]);
}

/// Regression: a loaded model used to have learning rate 0.0, so training
/// silently did nothing.
#[test]
fn loaded_model_keeps_learning() {
    let (x, y) = two_blobs(10);
    let mut model = Sequential::new();
    model.add(Dense::new(2, 2));

    let path = temp_path("loaded_model_keeps_learning");
    model.save(&path).unwrap();
    let mut loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let before = loaded.predict(&x).unwrap();
    loaded.train_step(&x, &y).unwrap();
    assert_ne!(
        loaded.predict(&x).unwrap(),
        before,
        "training changed nothing"
    );
}
