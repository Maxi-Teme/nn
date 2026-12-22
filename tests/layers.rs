mod common;

use common::{TINY, assert_close, random};
use ndarray::Array2;
use nn::Float;
use nn::autograd::{
    AsMatrix, GRADIENT_TOLERANCE, Tensor, check_gradients, no_grad,
};
use nn::manual::{relu_grad, softmax, softmax_grad};
use nn::{Dense, Dropout, Layer, Optimizer, ReLU, Sigmoid, Softmax, Tanh};

/// Checks the gradients autograd derives for `layer` (with respect to its
/// input and its parameters) against finite differences of
/// `f(x) = sum(layer(x) * upstream)`.
#[track_caller]
fn check_layer_gradients(layer: &Layer, x: Array2<Float>, out_cols: usize) {
    let upstream = Tensor::new(random(x.nrows(), out_cols, -1.0, 1.0));
    let x = Tensor::param(x);
    let mut params = layer.params();
    params.push(x.clone());

    let error = check_gradients(&params, || {
        layer.forward(&x, false).mul(&upstream).sum()
    });
    assert!(
        error < GRADIENT_TOLERANCE,
        "relative gradient error {error}"
    );
}

/// Input gradient of `layer` for upstream gradient `upstream`.
fn input_grad(
    layer: &Layer,
    x: &Array2<Float>,
    upstream: &Array2<Float>,
) -> Array2<Float> {
    let x = Tensor::param(x.clone());
    layer
        .forward(&x, false)
        .mul(&Tensor::new(upstream.clone()))
        .sum()
        .backward();
    x.grad().expect("x has a gradient").matrix().to_owned()
}

// ---------------------------------------------------------------- Dense

#[test]
fn dense_output_shape() {
    let layer = Layer::from(Dense::new(3, 5));
    let y = layer.forward(&Tensor::new(random(7, 3, -1.0, 1.0)), false);
    assert_eq!(y.shape2(), (7, 5));
}

#[test]
fn dense_gradients_match_numeric() {
    check_layer_gradients(
        &Layer::from(Dense::new(3, 4)),
        random(5, 3, -1.0, 1.0),
        4,
    );
}

#[test]
fn dense_has_weights_and_biases() {
    let layer = Layer::from(Dense::new(3, 4));
    let shapes: Vec<_> = layer.params().iter().map(Tensor::shape2).collect();
    assert_eq!(shapes, [(3, 4), (1, 4)]);
}

#[test]
fn cloned_dense_layer_has_its_own_parameters() {
    let layer = Layer::from(Dense::new(2, 2));
    let copy = layer.clone();
    layer.params()[0].value_mut().fill(0.0);
    assert!(copy.params()[0].value().iter().any(|&v| v != 0.0));
}

#[test]
fn sgd_step_after_backward_descends() {
    let layer = Layer::from(Dense::new(3, 2));
    let x = Tensor::new(random(6, 3, -1.0, 1.0));
    let loss = || layer.forward(&x, true).powf(2.0).sum();

    let before = loss();
    before.backward();
    Optimizer::sgd(0.01).step(&layer.params());
    assert!(loss().item() < before.item());
}

// ---------------------------------------------------------------- ReLU

#[test]
fn relu_gradient_matches_hand_written_rule() {
    // Keep inputs away from the kink at 0, where the derivative is undefined.
    let x = random(4, 5, 0.1, 1.0)
        * Array2::from_shape_fn((4, 5), |(i, j)| {
            if (i + j) % 2 == 0 { 1.0 } else { -1.0 }
        });
    let upstream = random(4, 5, -1.0, 1.0);
    assert_close(
        &input_grad(&Layer::from(ReLU), &x, &upstream),
        &relu_grad(&x, &upstream),
        TINY,
    );
    check_layer_gradients(&Layer::from(ReLU), x, 5);
}

// ---------------------------------------------------------------- Softmax

#[test]
fn softmax_gradient_matches_hand_written_jacobian() {
    let x = random(4, 3, -2.0, 2.0);
    let upstream = random(4, 3, -1.0, 1.0);
    let s = softmax(&x);
    assert_close(
        &input_grad(&Layer::from(Softmax), &x, &upstream),
        &softmax_grad(&s, &upstream),
        TINY,
    );
    check_layer_gradients(&Layer::from(Softmax), x, 3);
}

// ---------------------------------------------------------------- Sigmoid, Tanh

#[test]
fn sigmoid_and_tanh_gradients_match_numeric() {
    for layer in [Layer::from(Sigmoid), Layer::from(Tanh)] {
        let y = layer.forward(&Tensor::new(random(4, 5, -3.0, 3.0)), false);
        assert!(y.value().iter().all(|v| v.abs() < 1.0));
        check_layer_gradients(&layer, random(4, 5, -2.0, 2.0), 5);
    }
}

// ---------------------------------------------------------------- Dropout

#[test]
fn dropout_forward_drops_some_units() {
    let layer = Layer::from(Dropout::new(0.5));
    let out = layer.forward(&Tensor::new(Array2::ones((4, 1000))), true);
    let zeros = out.value().iter().filter(|&&v| v == 0.0).count();
    assert!(zeros > 0, "a 50% dropout layer dropped nothing");
}

/// Inverted dropout keeps the expected activation unchanged by scaling the
/// survivors by `1 / (1 - p)`.
#[test]
fn dropout_forward_preserves_expected_value() {
    let layer = Layer::from(Dropout::new(0.5));
    let out = layer.forward(&Tensor::new(Array2::ones((1, 10_000))), true);
    let mean = out.value().mean().unwrap();
    assert!((mean - 1.0).abs() < 0.05, "mean activation {mean}");
}

/// The gradient flows only through the kept units, scaled like them.
#[test]
fn dropout_gradient_uses_same_mask_as_forward() {
    let layer = Layer::from(Dropout::new(0.5));
    let x = Tensor::param(Array2::ones((3, 100)));
    let out = layer.forward(&x, true);
    out.sum().backward();
    assert_eq!(*x.grad().unwrap(), *out.value());
}

#[test]
#[should_panic(expected = "below 1")]
fn dropout_rate_of_one_is_refused() {
    Dropout::new(1.0);
}

/// At inference time dropout must be the identity.
#[test]
fn dropout_is_identity_when_not_training() {
    let layer = Layer::from(Dropout::new(0.5));
    let x = random(3, 50, -1.0, 1.0);
    let out = no_grad(|| layer.forward(&Tensor::new(x.clone()), false));
    assert_eq!(out.value().matrix(), x);
}
