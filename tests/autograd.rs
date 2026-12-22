//! Tests of the autograd engine: every op against finite differences, and
//! the graph mechanics (shared inputs, broadcasting, accumulation,
//! `no_grad`).

// Cloning a handle into a one-element slice reads clearer than from_ref.
#![allow(clippy::cloned_ref_to_slice_refs)]

mod common;

use common::{TINY, assert_close, random};
use ndarray::{Array2, array};
use nn::Float;
use nn::autograd::{
    AsMatrix, GRADIENT_TOLERANCE, Tensor, check_gradients, no_grad,
};
use nn::functions::softmax_and_cce_grad;

const TOL: Float = GRADIENT_TOLERANCE;

fn param(rows: usize, cols: usize) -> Tensor {
    Tensor::param(random(rows, cols, -1.0, 1.0))
}

/// Gradient check of a scalar function of one or two parameters.
#[track_caller]
fn check(params: &[Tensor], f: impl Fn() -> Tensor) {
    let error = check_gradients(params, f);
    assert!(error < TOL, "relative gradient error {error}");
}

// ---------------------------------------------------------------- ops

/// Weighted sums make every output entry matter differently, which catches
/// transposed or swapped gradients that a plain `sum` would hide.
fn weighted_sum(t: &Tensor) -> Tensor {
    let (rows, cols) = t.shape2();
    let weights = Array2::from_shape_fn((rows, cols), |(i, j)| {
        1.0 + i as Float + 0.5 * j as Float
    });
    t.mul(&Tensor::new(weights)).sum()
}

#[test]
fn add_sub_mul_div() {
    let (a, b) = (param(3, 4), param(3, 4));
    check(&[a.clone(), b.clone()], || weighted_sum(&a.add(&b)));
    check(&[a.clone(), b.clone()], || weighted_sum(&a.sub(&b)));
    check(&[a.clone(), b.clone()], || weighted_sum(&a.mul(&b)));

    let positive = Tensor::param(random(3, 4, 0.5, 2.0));
    check(&[a.clone(), positive.clone()], || {
        weighted_sum(&a.div(&positive))
    });
}

#[test]
fn broadcasting_row_column_and_scalar() {
    let a = param(3, 4);
    let row = param(1, 4);
    let col = param(3, 1);
    let scalar = param(1, 1);
    check(&[a.clone(), row.clone()], || weighted_sum(&a.add(&row)));
    check(&[a.clone(), col.clone()], || weighted_sum(&a.mul(&col)));
    check(&[a.clone(), scalar.clone()], || {
        weighted_sum(&a.sub(&scalar))
    });
    // Both sides broadcast: (3 x 1) + (1 x 4) -> (3 x 4).
    check(&[col.clone(), row.clone()], || weighted_sum(&col.add(&row)));
}

#[test]
fn broadcast_gradient_has_input_shape() {
    let a = param(5, 3);
    let bias = param(1, 3);
    a.add(&bias).sum().backward();
    assert_eq!(bias.grad().unwrap().shape(), [1, 3]);
    // Each bias entry was added to 5 rows.
    assert_eq!(
        *bias.grad().unwrap(),
        Array2::from_elem((1, 3), 5.0).into_dyn()
    );
}

#[test]
#[should_panic(expected = "cannot be broadcast")]
fn incompatible_shapes_panic() {
    param(3, 4).add(&param(2, 4));
}

#[test]
fn scale_and_powf() {
    let a = Tensor::param(random(3, 4, 0.5, 2.0));
    check(&[a.clone()], || weighted_sum(&a.scale(-2.5)));
    check(&[a.clone()], || weighted_sum(&a.powf(3.0)));
    check(&[a.clone()], || weighted_sum(&a.powf(-0.5)));
}

#[test]
fn matmul_and_transpose() {
    let (a, b) = (param(3, 4), param(4, 2));
    check(&[a.clone(), b.clone()], || weighted_sum(&a.matmul(&b)));
    check(&[a.clone()], || weighted_sum(&a.t()));
    check(&[a.clone()], || weighted_sum(&a.matmul(&a.t())));
}

#[test]
fn elementwise_functions() {
    let a = param(3, 4);
    check(&[a.clone()], || weighted_sum(&a.exp()));
    check(&[a.clone()], || weighted_sum(&a.sigmoid()));
    check(&[a.clone()], || weighted_sum(&a.tanh()));
    let positive = Tensor::param(random(3, 4, 0.5, 2.0));
    check(&[positive.clone()], || weighted_sum(&positive.ln()));
}

#[test]
fn relu_and_clamp_away_from_kinks() {
    // Entries at least 0.1 away from the kinks at 0, -0.5 and 0.5.
    let a = Tensor::param(array![[-0.9, -0.3, 0.2], [0.8, -0.1, 0.35]]);
    check(&[a.clone()], || weighted_sum(&a.relu()));
    check(&[a.clone()], || weighted_sum(&a.clamp(-0.5, 0.5)));
}

#[test]
fn reductions() {
    let a = param(3, 4);
    check(&[a.clone()], || a.sum());
    check(&[a.clone()], || a.mean());
    check(&[a.clone()], || weighted_sum(&a.sum_rows()));
    check(&[a.clone()], || weighted_sum(&a.mean_rows()));
    check(&[a.clone()], || weighted_sum(&a.sum_cols()));
}

#[test]
fn softmax_and_log_softmax() {
    let a = param(3, 4);
    check(&[a.clone()], || weighted_sum(&a.softmax()));
    check(&[a.clone()], || weighted_sum(&a.log_softmax()));
}

#[test]
fn log_softmax_is_stable_for_large_logits() {
    let a = Tensor::new(array![[1000.0, 0.0, -1000.0]]);
    let y = a.log_softmax();
    assert!(y.value().iter().all(|v| v.is_finite()));
    assert!(y.value()[[0, 0]].abs() < TINY);
}

/// Autograd through `log_softmax` reproduces the hand-derived shortcut
/// `(softmax - targets) / n` from `functions.rs`.
#[test]
fn cross_entropy_gradient_matches_hand_derived_formula() {
    let logits = param(4, 3);
    let targets = array![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0]
    ];
    let loss = logits
        .log_softmax()
        .mul(&Tensor::new(targets.clone()))
        .sum()
        .scale(-1.0 / 4.0);
    loss.backward();

    let expected = softmax_and_cce_grad(
        &nn::functions::softmax(&logits.value().matrix()),
        &targets,
    );
    assert_close(&logits.grad().unwrap(), &expected, TINY);
}

// ---------------------------------------------------------------- graph

/// `x` is used three times; its gradient is the sum of all three paths.
#[test]
fn tensor_used_several_times() {
    let x = Tensor::param(array![[3.0]]);
    // y = x * x + x  =>  dy/dx = 2x + 1 = 7
    x.mul(&x).add(&x).backward();
    assert_eq!(x.grad().unwrap()[[0, 0]], 7.0);
}

#[test]
fn small_network_end_to_end() {
    let x = Tensor::new(random(5, 3, -1.0, 1.0));
    let (w1, b1) = (param(3, 4), param(1, 4));
    let (w2, b2) = (param(4, 2), param(1, 2));
    let targets = Tensor::new(array![
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0]
    ]);
    check(&[w1.clone(), b1.clone(), w2.clone(), b2.clone()], || {
        let hidden = x.matmul(&w1).add(&b1).tanh();
        let logits = hidden.matmul(&w2).add(&b2);
        logits.log_softmax().mul(&targets).sum().neg()
    });
}

#[test]
fn leaf_gradients_accumulate_until_zeroed() {
    let x = Tensor::param(array![[2.0]]);
    x.scale(3.0).backward();
    x.scale(3.0).backward();
    assert_eq!(x.grad().unwrap()[[0, 0]], 6.0);
    x.zero_grad();
    assert!(x.grad().is_none());
}

#[test]
fn backward_twice_on_same_graph_does_not_double_count_intermediates() {
    let x = Tensor::param(array![[2.0]]);
    let y = x.mul(&x).scale(0.5);
    y.backward();
    x.zero_grad();
    y.backward();
    assert_eq!(x.grad().unwrap()[[0, 0]], 2.0);
}

#[test]
fn constants_get_no_gradient() {
    let c = Tensor::new(array![[1.0, 2.0]]);
    let p = Tensor::param(array![[3.0, 4.0]]);
    c.mul(&p).sum().backward();
    assert!(c.grad().is_none());
    assert_eq!(*p.grad().unwrap(), array![[1.0, 2.0]].into_dyn());
}

#[test]
fn no_grad_records_nothing() {
    let p = param(2, 2);
    let y = no_grad(|| p.matmul(&p).sum());
    assert!(!y.requires_grad());
    assert!(y.is_leaf());
    // Recording is back on afterwards.
    assert!(p.matmul(&p).requires_grad());
}

#[test]
#[should_panic(expected = "does not require a gradient")]
fn backward_without_parameters_panics() {
    Tensor::new(array![[1.0]]).scale(2.0).backward();
}

#[test]
fn deep_chain_does_not_overflow_the_stack() {
    let x = Tensor::param(array![[1.0]]);
    let mut y = x.clone();
    for _ in 0..20_000 {
        y = y.scale(1.0);
    }
    y.backward();
    assert_eq!(x.grad().unwrap()[[0, 0]], 1.0);
}

#[test]
fn serialized_tensor_loads_as_parameter() {
    let p = Tensor::new(array![[1.5, -2.0]]);
    let json = serde_json::to_string(&p).unwrap();
    let loaded: Tensor = serde_json::from_str(&json).unwrap();
    assert!(loaded.requires_grad());
    assert_eq!(*loaded.value(), *p.value());
}

#[test]
fn log_sigmoid_gradient_and_stability() {
    let a = param(3, 4);
    check(&[a.clone()], || weighted_sum(&a.log_sigmoid()));

    let extreme = Tensor::new(array![[-1000.0, 0.0, 1000.0]]);
    let y = extreme.log_sigmoid();
    let y = y.value();
    assert!((y[[0, 0]] + 1000.0).abs() < TINY);
    assert!((y[[0, 1]] - (0.5 as Float).ln()).abs() < TINY);
    assert!(y[[0, 2]].abs() < TINY);
}

#[test]
fn gather_rows_gradient_adds_repeated_lookups() {
    let table = param(4, 3);
    // Row 2 is looked up twice, row 3 never.
    let indices = [2, 0, 2, 1];
    check(&[table.clone()], || {
        weighted_sum(&table.gather_rows(&indices))
    });

    table.zero_grad();
    table.gather_rows(&indices).sum().backward();
    let grad = table.grad().unwrap();
    let grad = grad.matrix();
    assert_eq!(grad.row(2).to_vec(), [2.0, 2.0, 2.0]);
    assert_eq!(grad.row(3).to_vec(), [0.0, 0.0, 0.0]);
}

#[test]
#[should_panic(expected = "out of range")]
fn gather_rows_checks_indices() {
    param(2, 2).gather_rows(&[2]);
}

#[test]
fn slice_and_concat() {
    let a = param(4, 5);
    let b = param(4, 2);
    check(&[a.clone()], || weighted_sum(&a.slice(1..3, 2..5)));
    check(&[a.clone()], || weighted_sum(&a.slice_rows(0..2)));
    check(&[a.clone()], || weighted_sum(&a.slice_cols(3..4)));
    check(&[a.clone(), b.clone()], || {
        weighted_sum(&Tensor::concat_cols(&[a.clone(), b.clone(), a.clone()]))
    });
    check(&[a.clone()], || {
        weighted_sum(&Tensor::concat_rows(&[a.slice_rows(2..4), a.clone()]))
    });
}

#[test]
fn concat_undoes_slice() {
    let a = Tensor::new(random(3, 4, -1.0, 1.0));
    let joined = Tensor::concat_cols(&[a.slice_cols(0..1), a.slice_cols(1..4)]);
    assert_eq!(*joined.value(), *a.value());
}

#[test]
fn cross_entropy_matches_log_softmax_version() {
    let logits = param(4, 3);
    let targets = [0, 2, 1, 2];
    check(&[logits.clone()], || logits.cross_entropy(&targets));

    let one_hot = Array2::from_shape_fn((4, 3), |(i, j)| {
        Float::from(u8::from(targets[i] == j))
    });
    let composed = logits
        .log_softmax()
        .mul(&Tensor::new(one_hot))
        .sum()
        .scale(-0.25);
    assert!(
        (logits.cross_entropy(&targets).item() - composed.item()).abs() < TINY
    );
}

#[test]
fn cross_entropy_is_stable_for_large_logits() {
    let logits = Tensor::new(array![[1000.0, -1000.0]]);
    assert!(logits.cross_entropy(&[0]).item().abs() < TINY);
    assert!((logits.cross_entropy(&[1]).item() - 2000.0).abs() < TINY);
}

// ------------------------------------------------------------- losses

#[test]
fn regression_losses_match_their_formulas_and_gradients() {
    let predictions = Tensor::param(array![[0.3], [-0.5], [2.0], [-3.0]]);
    let targets = Tensor::new(Array2::zeros((4, 1)));

    // (0.09 + 0.25 + 4 + 9) / 4
    let mse = predictions.mse(&targets).item();
    assert!((mse - 3.335).abs() < TINY, "mse {mse}");
    // (0.045 + 0.125 + 1.5 + 2.5) / 4
    let huber = predictions.huber(&targets, 1.0).item();
    assert!((huber - 1.0425).abs() < TINY, "huber {huber}");

    check(&[predictions.clone()], || predictions.mse(&targets));
    check(&[predictions.clone()], || predictions.huber(&targets, 1.0));
}
