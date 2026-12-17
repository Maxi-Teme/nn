//! A tour of the autograd engine.
//!
//! cargo run --example autograd_basics
//!
//! 1. Differentiate a tiny formula and compare with the derivative worked
//!    out by hand.
//! 2. Fit a line `y = w x + b` with gradient descent, where autograd
//!    supplies the gradients.
//! 3. Check the gradients of a small network against finite differences.

use ndarray::{Array2, array};
use nn::Float;
use nn::autograd::{Tensor, check_gradients};

fn main() {
    by_hand_vs_autograd();
    fit_a_line();
    gradient_check();
}

/// `f(x, y) = x² y + sigmoid(y)`, small enough to derive by hand.
fn by_hand_vs_autograd() {
    println!("1. A formula differentiated by hand and by autograd");

    let (x0, y0) = (3.0, -1.0);
    let x = Tensor::param(array![[x0]]);
    let y = Tensor::param(array![[y0]]);

    // Forward: every step records a node in the graph.
    let x_squared = x.mul(&x); // 9
    let product = x_squared.mul(&y); // -9
    let f = product.add(&y.sigmoid()); // -9 + 0.2689

    // Backward: walk the graph from f back to x and y.
    f.backward();

    // By hand: df/dx = 2 x y = -6, df/dy = x² + s(1 - s) with s = sigmoid(y).
    let s = 1.0 / (1.0 + (-y0).exp());
    println!("   f          = {:.6}", f.item());
    println!(
        "   df/dx      = {:.6} (by hand: {:.6})",
        x.grad().unwrap()[(0, 0)],
        2.0 * x0 * y0
    );
    println!(
        "   df/dy      = {:.6} (by hand: {:.6})\n",
        y.grad().unwrap()[(0, 0)],
        x0 * x0 + s * (1.0 - s)
    );
}

/// Linear regression with gradient descent. The training loop is the same
/// for every model in this library: forward, loss, zero_grad, backward,
/// update.
fn fit_a_line() {
    println!("2. Fitting y = 2x - 1 with gradient descent");

    let xs: Array2<Float> =
        Array2::from_shape_fn((20, 1), |(i, _)| i as Float / 10.0);
    let ys = xs.mapv(|x| 2.0 * x - 1.0);
    let (x, target) = (Tensor::new(xs), Tensor::new(ys));

    let w = Tensor::param(array![[0.0]]);
    let b = Tensor::param(array![[0.0]]);
    let learning_rate = 0.1;

    for step in 0..=300 {
        let prediction = x.matmul(&w).add(&b);
        let loss = prediction.sub(&target).powf(2.0).mean();

        w.zero_grad();
        b.zero_grad();
        loss.backward();

        for param in [&w, &b] {
            let grad = param.grad().unwrap().clone();
            param.value_mut().scaled_add(-learning_rate, &grad);
        }

        if step % 100 == 0 {
            println!(
                "   step {step:3}: loss {:.6}  w {:.4}  b {:.4}",
                loss.item(),
                w.item(),
                b.item()
            );
        }
    }
    println!();
}

/// The standard test for backward rules: compare with
/// `(f(x + eps) - f(x - eps)) / 2 eps` for every parameter entry.
fn gradient_check() {
    println!("3. Gradient check of a two-layer network");

    let x = Tensor::new(array![[0.5, -1.0], [1.5, 0.2], [-0.3, 0.8]]);
    let targets = Tensor::new(array![[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]);
    let w1 = Tensor::param(array![[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]]);
    let w2 = Tensor::param(array![[0.7, -0.8], [0.9, 0.1], [-0.2, 0.3]]);

    let error = check_gradients(&[w1.clone(), w2.clone()], || {
        let hidden = x.matmul(&w1).tanh();
        let logits = hidden.matmul(&w2);
        logits.log_softmax().mul(&targets).sum().neg()
    });
    println!("   largest relative error: {error:.2e} (below 1e-7 is correct)");
}
