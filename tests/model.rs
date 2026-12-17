mod common;

use common::{random, temp_path};
use ndarray::{Array1, Array2, array};
use nn::conversions::one_hot_encode;
use nn::{Layer, Loss, NNError, Optimizer, Sequential};

/// Two well separated clusters: class 0 around (-2, -2), class 1 around
/// (2, 2).
fn two_blobs(n: usize) -> (Array2<f64>, Array2<f64>) {
    let mut x = random(2 * n, 2, -0.5, 0.5);
    let mut labels = Array1::zeros(2 * n);
    for i in 0..2 * n {
        let (offset, class) = if i < n { (-2.0, 0.0) } else { (2.0, 1.0) };
        x[(i, 0)] += offset;
        x[(i, 1)] += offset;
        labels[i] = class;
    }
    (x, one_hot_encode(labels).unwrap())
}

fn train(model: &mut Sequential, x: &Array2<f64>, y: &Array2<f64>) -> f64 {
    let before = model.loss(x, y).unwrap();
    for _ in 0..200 {
        model.fit(x, y).unwrap();
    }
    let after = model.loss(x, y).unwrap();
    assert!(after < before, "loss went from {before} to {after}");
    after
}

fn small_model() -> Sequential {
    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_dense(2, 8))
        .add_layer(Layer::new_relu())
        .add_layer(Layer::new_dense(8, 2));
    model
}

#[test]
fn learns_two_blobs_with_combined_softmax_loss() {
    let (x, y) = two_blobs(50);
    let mut model = small_model();
    model.set_loss_fn(Loss::new_scce());

    train(&mut model, &x, &y);
    assert_eq!(model.accuracy(&x, &y).unwrap(), 1.0);
}

/// The default loss (CCE) with an explicit Softmax layer.
#[test]
fn learns_two_blobs_with_softmax_layer_and_default_loss() {
    let (x, y) = two_blobs(50);
    let mut model = small_model();
    model.add_layer(Layer::new_softmax());

    train(&mut model, &x, &y);
    assert_eq!(model.accuracy(&x, &y).unwrap(), 1.0);
}

#[test]
fn fit_epoch_learns_two_blobs_in_mini_batches() {
    let (x, y) = two_blobs(50);
    let mut model = small_model();
    model.set_loss_fn(Loss::new_scce());

    let before = model.loss(&x, &y).unwrap();
    for _ in 0..20 {
        // 100 samples in batches of 16: the last batch has 4.
        model.fit_epoch(&x, &y, 16).unwrap();
    }
    assert!(model.loss(&x, &y).unwrap() < before);
    assert_eq!(model.accuracy(&x, &y).unwrap(), 1.0);
}

#[test]
fn fit_epoch_rejects_zero_batch_size() {
    let (x, y) = two_blobs(5);
    let err = small_model().fit_epoch(&x, &y, 0).unwrap_err();
    assert!(matches!(err, NNError::ZeroBatchSize), "{err}");
}

#[test]
fn set_learning_rate_updates_optimizer() {
    let mut model = Sequential::new();
    assert_eq!(model.learning_rate(), 0.1);
    model.set_learning_rate(0.05);
    assert_eq!(model.learning_rate(), 0.05);
    model.set_optimizer(Optimizer::sgd(1.0));
    assert_eq!(model.optimizer().learning_rate(), 1.0);
}

#[test]
fn zero_learning_rate_leaves_model_unchanged() {
    let (x, y) = two_blobs(5);
    let mut model = small_model();
    model.set_learning_rate(0.0);
    let before = model.predict(&x).unwrap();
    model.fit(&x, &y).unwrap();
    assert_eq!(model.predict(&x).unwrap(), before);
}

// ---------------------------------------------------------------- errors

#[test]
fn empty_model_is_an_error() {
    let err = Sequential::new().predict(&array![[1.0]]).unwrap_err();
    assert!(matches!(err, NNError::EmptyModel), "{err}");
}

#[test]
fn wrong_input_width_is_an_error() {
    let err = small_model().predict(&random(3, 5, 0.0, 1.0)).unwrap_err();
    assert!(matches!(err, NNError::ShapeMismatch { .. }), "{err}");
}

#[test]
fn layers_that_do_not_chain_are_an_error() {
    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_dense(2, 4))
        .add_layer(Layer::new_dense(5, 2));
    let err = model.predict(&random(3, 2, 0.0, 1.0)).unwrap_err();
    assert!(matches!(err, NNError::ShapeMismatch { .. }), "{err}");
}

#[test]
fn non_finite_inputs_are_an_error() {
    let (mut x, y) = two_blobs(5);
    x[(0, 0)] = f64::NAN;
    let err = small_model().fit(&x, &y).unwrap_err();
    assert!(
        matches!(err, NNError::NonFinite { what: "inputs" }),
        "{err}"
    );
}

#[test]
fn label_shape_mismatch_is_an_error() {
    let (x, _) = two_blobs(5);
    let y = Array2::zeros((x.nrows(), 3));
    let err = small_model().fit(&x, &y).unwrap_err();
    assert!(matches!(err, NNError::ShapeMismatch { .. }), "{err}");
}

// ---------------------------------------------------------------- save/load

#[test]
fn save_load_preserves_predictions_and_learning_rate() {
    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_dense(3, 4))
        .add_layer(Layer::new_relu())
        .add_layer(Layer::new_dense(4, 2))
        .add_layer(Layer::new_softmax());
    model.set_learning_rate(0.05);

    let path = temp_path("save_load_preserves_predictions");
    model.save(&path).unwrap();
    let loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let x = random(5, 3, -1.0, 1.0);
    assert_eq!(loaded.predict(&x).unwrap(), model.predict(&x).unwrap());
    assert_eq!(loaded.learning_rate(), 0.05);
}

/// Regression: a loaded Dropout layer used to have an empty mask and panic.
#[test]
fn loaded_model_with_dropout_can_predict() {
    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_dense(3, 4))
        .add_layer(Layer::new_dropout(4, 1, 10))
        .add_layer(Layer::new_dense(4, 2));

    let path = temp_path("loaded_model_with_dropout_can_predict");
    model.save(&path).unwrap();
    let loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let x = random(5, 3, -1.0, 1.0);
    assert_eq!(loaded.predict(&x).unwrap().shape(), &[5, 2]);
}

/// Regression: a loaded model used to have learning rate 0.0, so `fit`
/// silently did nothing.
#[test]
fn loaded_model_keeps_learning() {
    let (x, y) = two_blobs(10);
    let mut model = Sequential::new();
    model.add_layer(Layer::new_dense(2, 2));
    model.set_loss_fn(Loss::new_scce());

    let path = temp_path("loaded_model_keeps_learning");
    model.save(&path).unwrap();
    let mut loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let before = loaded.predict(&x).unwrap();
    loaded.fit(&x, &y).unwrap();
    assert_ne!(loaded.predict(&x).unwrap(), before, "fit did not change it");
}

/// Files written before the optimizer and the loss-name fix still load.
#[test]
fn loads_model_file_in_old_format() {
    let old = r#"{
        "layers": [
            {"Dense": {"weights": {"v": 1, "dim": [2, 2], "data": [1.0, 0.0, 0.0, 1.0]},
                       "biases": {"v": 1, "dim": [2], "data": [0.0, 0.0]},
                       "learning_rate": 0.3}},
            {"ReLU": {}}
        ],
        "loss_fn": {"CategoricalCrossEntorpy": null}
    }"#;
    let path = temp_path("loads_model_file_in_old_format");
    std::fs::write(&path, old).unwrap();
    let loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    assert_eq!(loaded.learning_rate(), 0.1);
    let x = array![[1.0, -2.0]];
    assert_eq!(loaded.predict(&x).unwrap(), array![[1.0, 0.0]]);
}
