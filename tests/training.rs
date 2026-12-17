//! Optimizers, learning-rate schedules, gradient clipping and mini-batches.

mod common;

use common::{TINY, random};
use ndarray::{Array2, array};
use nn::Float;
use nn::autograd::Tensor;
use nn::data::{batches, select_rows};
use nn::optimizer::clip_grad_norm;
use nn::schedule::Schedule;
use nn::{Loss, Optimizer, Sequential};

/// `f(p) = sum((p - target)^2)`, minimised at `p = target`.
fn quadratic(p: &Tensor, target: &Tensor) -> Tensor {
    p.sub(target).powf(2.0).sum()
}

/// Runs `steps` optimizer steps on [`quadratic`] and returns the final
/// loss.
fn minimise(mut optimizer: Optimizer, steps: usize) -> Float {
    let target = Tensor::new(array![[1.0, -2.0, 3.0]]);
    let p = Tensor::param(Array2::zeros((1, 3)));
    for _ in 0..steps {
        p.zero_grad();
        quadratic(&p, &target).backward();
        optimizer.step(std::slice::from_ref(&p));
    }
    quadratic(&p, &target).item()
}

// ---------------------------------------------------------------- optimizers

#[test]
fn every_optimizer_minimises_a_quadratic() {
    assert!(minimise(Optimizer::sgd(0.1), 200) < 1e-8);
    assert!(minimise(Optimizer::sgd_momentum(0.05, 0.9), 300) < 1e-8);
    assert!(minimise(Optimizer::adam(0.05), 1000) < 1e-6);
}

/// Adam's first step is `lr * sign(g)` per entry (up to epsilon), however
/// large or small the gradient is.
#[test]
fn adam_first_step_has_learning_rate_size() {
    let p = Tensor::param(array![[0.0, 0.0]]);
    let scales = Tensor::new(array![[1000.0, -0.001]]);
    p.mul(&scales).sum().backward();

    Optimizer::adam(0.01).step(std::slice::from_ref(&p));
    let value = p.value();
    assert!((value[(0, 0)] + 0.01).abs() < TINY, "{value}");
    assert!((value[(0, 1)] - 0.01).abs() < 1e-6, "{value}");
}

#[test]
fn adam_w_shrinks_weights_without_gradient_signal() {
    let p = Tensor::param(array![[2.0]]);
    let mut optimizer = Optimizer::adam_w(0.1, 0.5);
    for _ in 0..10 {
        p.zero_grad();
        // Zero gradient: only weight decay acts.
        p.scale(0.0).sum().backward();
        optimizer.step(std::slice::from_ref(&p));
    }
    // Each step multiplies by (1 - 0.1 * 0.5).
    assert!((p.item() - 2.0 * (0.95 as Float).powi(10)).abs() < TINY);
}

#[test]
fn optimizer_skips_parameters_without_gradient() {
    let used = Tensor::param(array![[1.0]]);
    let unused = Tensor::param(array![[1.0]]);
    used.sum().backward();
    let params = [used.clone(), unused.clone()];
    Optimizer::adam(0.1).step(&params);
    Optimizer::sgd_momentum(0.1, 0.9).step(&params);
    assert_eq!(unused.item(), 1.0);
    assert!(used.item() < 1.0);
}

#[test]
fn set_learning_rate_keeps_optimizer_kind() {
    let mut optimizer = Optimizer::adam(0.1);
    optimizer.set_learning_rate(0.01);
    assert!(matches!(optimizer, Optimizer::Adam(_)));
    assert_eq!(optimizer.learning_rate(), 0.01);
}

// ---------------------------------------------------------------- clipping

#[test]
fn clip_grad_norm_caps_the_total_norm() {
    let a = Tensor::param(array![[0.0, 0.0]]);
    let b = Tensor::param(array![[0.0]]);
    // Gradients (3, 0) and (4): total norm 5.
    a.mul(&Tensor::new(array![[3.0, 0.0]]))
        .sum()
        .add(&b.scale(4.0).sum())
        .backward();

    let norm = clip_grad_norm(&[a.clone(), b.clone()], 1.0);
    assert!((norm - 5.0).abs() < TINY);
    assert!((a.grad().unwrap()[(0, 0)] - 0.6).abs() < TINY);
    assert!((b.grad().unwrap()[(0, 0)] - 0.8).abs() < TINY);
}

#[test]
fn clip_grad_norm_leaves_small_gradients_alone() {
    let a = Tensor::param(array![[0.0]]);
    a.scale(0.5).sum().backward();
    clip_grad_norm(std::slice::from_ref(&a), 1.0);
    assert_eq!(a.grad().unwrap()[(0, 0)], 0.5);
}

// ---------------------------------------------------------------- schedules

#[test]
fn constant_and_step_decay() {
    assert_eq!(Schedule::constant(0.1).at(1234), 0.1);
    let decay = Schedule::step_decay(1.0, 10, 0.5);
    assert_eq!(decay.at(0), 1.0);
    assert_eq!(decay.at(9), 1.0);
    assert_eq!(decay.at(10), 0.5);
    assert_eq!(decay.at(25), 0.25);
}

#[test]
fn warmup_cosine_shape() {
    let s = Schedule::warmup_cosine(1.0, 10, 110, 0.1);
    assert!((s.at(0) - 0.1).abs() < TINY, "warmup starts small");
    assert!((s.at(9) - 1.0).abs() < TINY, "warmup ends at the peak");
    assert!((s.at(60) - 0.55).abs() < TINY, "halfway down the cosine");
    assert!((s.at(110) - 0.1).abs() < TINY, "ends at min");
    assert_eq!(s.at(10_000), 0.1);
    // Monotonically decreasing after warmup.
    for step in 10..110 {
        assert!(s.at(step + 1) <= s.at(step));
    }
}

// ---------------------------------------------------------------- batches

#[test]
fn shuffled_batches_cover_every_index_once() {
    let mut seen: Vec<usize> = batches(103, 10, true).flatten().collect();
    assert_eq!(batches(103, 10, true).count(), 11);
    seen.sort_unstable();
    assert_eq!(seen, (0..103).collect::<Vec<_>>());
}

#[test]
fn select_rows_keeps_order() {
    let a = array![[0.0], [1.0], [2.0]];
    assert_eq!(select_rows(&a, &[2, 0]), array![[2.0], [0.0]]);
}

#[test]
#[should_panic(expected = "batch size")]
fn zero_batch_size_panics() {
    batches(10, 0, false);
}

// ---------------------------------------------------------------- end to end

#[test]
fn sequential_trains_with_adam_in_mini_batches() {
    let x = random(64, 2, -1.0, 1.0);
    // Class 1 if x0 + x1 > 0.
    let y = Array2::from_shape_fn((64, 2), |(i, j)| {
        let class = usize::from(x[(i, 0)] + x[(i, 1)] > 0.0);
        Float::from(u8::from(j == class))
    });

    let mut model = Sequential::new();
    model
        .add_layer(nn::Layer::new_dense(2, 16))
        .add_layer(nn::Layer::new_relu())
        .add_layer(nn::Layer::new_dense(16, 2));
    model
        .set_loss_fn(Loss::new_scce())
        .set_optimizer(Optimizer::adam(0.01));

    let before = model.loss(&x, &y).unwrap();
    for _ in 0..50 {
        model.fit_epoch(&x, &y, 16).unwrap();
    }
    assert!(model.loss(&x, &y).unwrap() < before / 4.0);
    assert!(model.accuracy(&x, &y).unwrap() > 0.95);
}
