mod common;

use common::{random, temp_path};
use ndarray::{Array1, Array2};
use nn::conversions::one_hot_encode;
use nn::{Layer, Loss, Model, Sequential};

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
    (x, one_hot_encode(labels))
}

fn train(model: &mut Sequential, x: &Array2<f64>, y: &Array2<f64>) -> f64 {
    let before = model.loss(x, y);
    for _ in 0..200 {
        model.fit(x, y);
    }
    let after = model.loss(x, y);
    assert!(after < before, "loss went from {before} to {after}");
    after
}

#[test]
fn learns_two_blobs_with_combined_softmax_loss() {
    let (x, y) = two_blobs(50);
    let mut model = Sequential::new();
    model.add_layer(Layer::new_dense(2, 8, Some(0.1)));
    model.add_layer(Layer::new_relu());
    model.add_layer(Layer::new_dense(8, 2, Some(0.1)));
    model.set_loss_fn(Loss::new_scce());

    train(&mut model, &x, &y);
    assert_eq!(model.accuracy(&x, &y), 1.0);
}

/// The default loss (CCE) with an explicit Softmax layer is the setup
/// `Sequential::new()` steers you toward. It is affected by the Softmax
/// backward bug (see tests/layers.rs).
#[test]
fn learns_two_blobs_with_softmax_layer_and_default_loss() {
    let (x, y) = two_blobs(50);
    let mut model = Sequential::new();
    model.add_layer(Layer::new_dense(2, 8, Some(0.1)));
    model.add_layer(Layer::new_relu());
    model.add_layer(Layer::new_dense(8, 2, Some(0.1)));
    model.add_layer(Layer::new_softmax());

    train(&mut model, &x, &y);
    assert_eq!(model.accuracy(&x, &y), 1.0);
}

#[test]
fn save_load_preserves_predictions() {
    let mut model = Sequential::new();
    model.add_layer(Layer::new_dense(3, 4, None));
    model.add_layer(Layer::new_relu());
    model.add_layer(Layer::new_dense(4, 2, None));
    model.add_layer(Layer::new_softmax());

    let path = temp_path("save_load_preserves_predictions");
    model.save(&path).unwrap();
    let loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let x = random(5, 3, -1.0, 1.0);
    assert_eq!(loaded.predict(&x), model.predict(&x));
}

/// BUG: `Dropout::mask` is `skip_serializing` + `default`, so a loaded
/// Dropout layer has a zero-length mask and `inputs * &mask` panics on
/// broadcasting. `examples/mnist.rs` hits exactly this at the end of training.
#[test]
fn loaded_model_with_dropout_can_predict() {
    let mut model = Sequential::new();
    model.add_layer(Layer::new_dense(3, 4, None));
    model.add_layer(Layer::new_dropout(4, 1, 10));
    model.add_layer(Layer::new_dense(4, 2, None));

    let path = temp_path("loaded_model_with_dropout_can_predict");
    model.save(&path).unwrap();
    let loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let x = random(5, 3, -1.0, 1.0);
    assert_eq!(loaded.predict(&x).shape(), &[5, 2]);
}

/// BUG: `Dense::learning_rate` is `skip_serializing` + `default`, so a loaded
/// model has learning rate 0.0 and `fit` silently does nothing.
#[test]
fn loaded_model_keeps_learning() {
    let (x, y) = two_blobs(10);
    let mut model = Sequential::new();
    model.add_layer(Layer::new_dense(2, 2, Some(0.1)));
    model.set_loss_fn(Loss::new_scce());

    let path = temp_path("loaded_model_keeps_learning");
    model.save(&path).unwrap();
    let mut loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let before = loaded.predict(&x);
    loaded.fit(&x, &y);
    assert_ne!(loaded.predict(&x), before, "fit did not change the model");
}
