mod common;

use common::{TINY, assert_close, numeric_grad, random};
use ndarray::{Array2, Axis, array};
use nn::Float;
use nn::autograd::GRADIENT_TOLERANCE;
use nn::functions::{
    accuracy, argmax, cce_grad, cce_mean, clamp64, relu, relu_grad, softmax,
    softmax_and_cce_grad,
};

// ---------------------------------------------------------------- relu

#[test]
fn relu_zeroes_negatives() {
    let x = array![[-1.0, 0.0, 2.5], [3.0, -0.1, 0.0]];
    assert_eq!(relu(&x), array![[0.0, 0.0, 2.5], [3.0, 0.0, 0.0]]);
}

#[test]
fn relu_grad_masks_by_input_sign() {
    let x = array![[-1.0, 0.0, 2.5], [3.0, -0.1, 0.0]];
    let d = array![[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]];
    assert_eq!(
        relu_grad(&x, &d),
        array![[0.0, 0.0, 30.0], [40.0, 0.0, 0.0]]
    );
}

// ---------------------------------------------------------------- softmax

#[test]
fn softmax_rows_sum_to_one() {
    let s = softmax(&random(8, 5, -3.0, 3.0));
    for sum in s.sum_axis(Axis(1)) {
        assert!((sum - 1.0).abs() < TINY, "row sum {sum}");
    }
    assert!(s.iter().all(|&p| p > 0.0 && p < 1.0));
}

#[test]
fn softmax_known_values() {
    let s = softmax(&array![[0.0, 0.0], [0.0, (2.0 as Float).ln()]]);
    assert_close(&s, &array![[0.5, 0.5], [1.0 / 3.0, 2.0 / 3.0]], TINY);
}

#[test]
fn softmax_is_shift_invariant() {
    let x = random(4, 3, -2.0, 2.0);
    assert_close(&softmax(&(&x + 100.0)), &softmax(&x), TINY);
}

#[test]
fn softmax_handles_large_positive_logits() {
    let s = softmax(&array![[1000.0, 1001.0]]);
    assert!(s.iter().all(|p| p.is_finite()), "{s}");
}

/// Regression: the row max must start at `-inf`, or all-negative rows are not
/// shifted and `exp(-1000)` underflows to 0/0 = NaN.
#[test]
fn softmax_handles_large_negative_logits() {
    let s = softmax(&array![[-1000.0, -1001.0]]);
    assert!(s.iter().all(|p| p.is_finite()), "{s}");
    assert_close(&s, &softmax(&array![[0.0, -1.0]]), TINY);
}

// ---------------------------------------------------------------- loss

#[test]
fn cce_mean_known_value() {
    let pred = array![[0.7, 0.1, 0.2], [0.1, 0.5, 0.4], [0.02, 0.9, 0.08]];
    let targets = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    let expected =
        -((0.7 as Float).ln() + (0.5 as Float).ln() + (0.9 as Float).ln())
            / 3.0;
    assert!((cce_mean(&pred, &targets) - expected).abs() < TINY);
}

#[test]
fn cce_mean_is_finite_for_zero_probability() {
    let pred = array![[0.0, 1.0]];
    let targets = array![[1.0, 0.0]];
    assert!(cce_mean(&pred, &targets).is_finite());
}

#[test]
fn cce_grad_matches_numeric_gradient() {
    let pred = softmax(&random(4, 3, -1.0, 1.0));
    let targets = array![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0]
    ];
    let numeric = numeric_grad(&pred, |p| cce_mean(p, &targets));
    assert_close(&cce_grad(&pred, &targets), &numeric, GRADIENT_TOLERANCE);
}

/// Regression: `cce_grad` clips probabilities like `cce_mean` does, so a
/// probability that underflowed to 0 does not produce NaN.
#[test]
fn cce_grad_is_finite_for_zero_probability() {
    let pred = array![[0.0, 1.0], [1.0, 0.0]];
    let targets = array![[0.0, 1.0], [1.0, 0.0]];
    let grad = cce_grad(&pred, &targets);
    assert!(grad.iter().all(|g| g.is_finite()), "{grad}");
}

#[test]
fn softmax_and_cce_grad_matches_numeric_gradient_wrt_logits() {
    let logits = random(4, 3, -2.0, 2.0);
    let targets = array![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0]
    ];
    let numeric = numeric_grad(&logits, |z| cce_mean(&softmax(z), &targets));
    // Takes softmax outputs, not logits.
    let analytic = softmax_and_cce_grad(&softmax(&logits), &targets);
    assert_close(&analytic, &numeric, GRADIENT_TOLERANCE);
}

// ---------------------------------------------------------------- accuracy

#[test]
fn argmax_picks_largest_per_row() {
    let x = array![[0.1, 0.9, 0.0], [0.5, 0.2, 0.3], [0.0, 0.0, 1.0]];
    assert_eq!(argmax(&x).to_vec(), vec![1, 0, 2]);
}

#[test]
fn accuracy_counts_matches() {
    let pred = array![[0.1, 0.9], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]];
    let targets = array![[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]];
    assert_eq!(accuracy(&pred, &targets), 0.75);
}

// ---------------------------------------------------------------- clamp64

#[test]
fn clamp64_replaces_nan_with_zero() {
    let mut x = array![[Float::NAN, 1.0]];
    clamp64(&mut x);
    assert_eq!(x, array![[0.0, 1.0]]);
}

/// Regression: `-inf` used to be mapped to `Float::MAX`.
#[test]
fn clamp64_preserves_sign_of_infinity() {
    let mut x: Array2<Float> = array![[Float::INFINITY, Float::NEG_INFINITY]];
    clamp64(&mut x);
    assert_eq!(x, array![[Float::MAX, Float::MIN]]);
}
