mod common;

use common::{assert_close, numeric_grad, random};
use ndarray::Array2;
use nn::Layer;

/// Checks `layer.backward` against finite differences of
/// `f(x) = sum(layer.predict(x) * upstream)`, whose gradient is exactly what
/// `backward(upstream)` should return.
#[track_caller]
fn check_input_gradient(mut layer: Layer, x: Array2<f64>, out_cols: usize) {
    let upstream = random(x.nrows(), out_cols, -1.0, 1.0);
    let numeric =
        numeric_grad(&x, |x| (layer.predict(x.clone()) * &upstream).sum());

    layer.forward(x);
    let analytic = layer.backward(&upstream);

    assert_close(&analytic, &numeric, 1e-6);
}

// ---------------------------------------------------------------- Dense

#[test]
fn dense_output_shape() {
    let layer = Layer::new_dense(3, 5, None);
    assert_eq!(layer.predict(random(7, 3, -1.0, 1.0)).shape(), &[7, 5]);
}

#[test]
fn dense_forward_equals_predict() {
    let mut layer = Layer::new_dense(3, 4, None);
    let x = random(5, 3, -1.0, 1.0);
    assert_eq!(layer.forward(x.clone()), layer.predict(x));
}

#[test]
fn dense_input_gradient_matches_numeric() {
    check_input_gradient(
        Layer::new_dense(3, 4, Some(0.1)),
        random(5, 3, -1.0, 1.0),
        4,
    );
}

#[test]
fn dense_backward_takes_a_descent_step() {
    // With upstream gradient = output, the loss 0.5*|y|^2 must go down.
    let mut layer = Layer::new_dense(3, 2, Some(0.01));
    let x = random(6, 3, -1.0, 1.0);
    let before = layer.forward(x.clone());
    layer.backward(&before);
    let after = layer.predict(x);
    assert!(after.mapv(|v| v * v).sum() < before.mapv(|v| v * v).sum());
}

// ---------------------------------------------------------------- ReLU

#[test]
fn relu_input_gradient_matches_numeric() {
    // Keep inputs away from the kink at 0, where the derivative is undefined.
    let x = random(4, 5, 0.1, 1.0)
        * Array2::from_shape_fn((4, 5), |(i, j)| {
            if (i + j) % 2 == 0 {
                1.0
            } else {
                -1.0
            }
        });
    check_input_gradient(Layer::new_relu(), x, 5);
}

// ---------------------------------------------------------------- Softmax

/// BUG: `Softmax::forward` stores its *inputs* (logits), but `softmax_grad`
/// expects the softmax *outputs* to build the Jacobian `diag(s) - s sᵀ`.
/// The resulting gradient is wrong, so `Sequential::new()`'s default
/// configuration (Softmax layer + categorical cross-entropy) trains with
/// incorrect gradients.
#[test]
fn softmax_input_gradient_matches_numeric() {
    check_input_gradient(Layer::new_sofmax(), random(4, 3, -2.0, 2.0), 3);
}

// ---------------------------------------------------------------- Dropout

/// BUG: `Dropout::forward` calls `self.update_mask()` but discards the
/// returned array, so `self.mask` stays all ones and nothing is ever dropped.
#[test]
fn dropout_forward_drops_some_units() {
    let mut layer = Layer::new_dropout(1000, 1, 2);
    let out = layer.forward(Array2::ones((4, 1000)));
    let zeros = out.iter().filter(|&&v| v == 0.0).count();
    assert!(zeros > 0, "a 50% dropout layer dropped nothing");
}

/// Inverted dropout keeps the expected activation unchanged by scaling the
/// survivors by `1 / (1 - p)`. Currently survivors are not scaled, so once the
/// mask bug is fixed the expected output would shrink by `(1 - p)`.
#[test]
fn dropout_forward_preserves_expected_value() {
    let mut layer = Layer::new_dropout(10_000, 1, 2);
    let out = layer.forward(Array2::ones((1, 10_000)));
    let mean = out.mean().unwrap();
    assert!((mean - 1.0).abs() < 0.05, "mean activation {mean}");
}

#[test]
fn dropout_backward_uses_same_mask_as_forward() {
    let mut layer = Layer::new_dropout(100, 1, 2);
    let out = layer.forward(Array2::ones((3, 100)));
    let grad = layer.backward(&Array2::ones((3, 100)));
    assert_eq!(out, grad);
}

/// At inference time dropout must be the identity.
#[test]
fn dropout_predict_is_identity() {
    let mut layer = Layer::new_dropout(50, 1, 2);
    let x = random(3, 50, -1.0, 1.0);
    layer.forward(x.clone()); // a training step must not leak into predict
    assert_eq!(layer.predict(x.clone()), x);
}
