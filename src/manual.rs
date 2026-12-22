//! Forward and backward formulas written by hand, the way the book
//! *Neural Networks from Scratch* builds a network before there is
//! autograd.
//!
//! The library itself does not use them: its layers get their gradients
//! from [autograd](crate::autograd). They are kept to show what autograd
//! computes. The `nnfs_manual` example trains a network with them, and the
//! tests check autograd against them.
//!
//! All functions take a batch with one sample per row. A `_grad` function
//! turns the gradient of the loss with respect to the function's output
//! (`dvalues`) into the gradient with respect to its input.

use crate::Float;
use ndarray::{Array1, Array2, Axis, Zip};

pub use crate::functions::softmax;

pub fn relu(inputs: &Array2<Float>) -> Array2<Float> {
    inputs.map(|i| i.max(0.0))
}

pub fn relu_grad(
    finputs: &Array2<Float>,
    dvalues: &Array2<Float>,
) -> Array2<Float> {
    dvalues * finputs.map(|i| if *i <= 0.0 { 0.0 } else { 1.0 })
}

/// Gradient of the softmax of every row, given its outputs
/// `foutputs = softmax(x)`: one Jacobian per row.
pub fn softmax_grad(
    foutputs: &Array2<Float>,
    dvalues: &Array2<Float>,
) -> Array2<Float> {
    let mut dinputs = Array2::<Float>::zeros(dvalues.raw_dim());

    Zip::from(foutputs.axis_iter(Axis(0)))
        .and(dvalues.axis_iter(Axis(0)))
        .and(dinputs.axis_iter_mut(Axis(0)))
        .for_each(|single_output, single_dvalues, mut dinputs_row| {
            let single_output_m = single_output.insert_axis(Axis(1));
            let jacobian_matrix = Array2::from_diag(&single_output)
                - single_output_m.dot(&single_output_m.t());

            dinputs_row.assign(&jacobian_matrix.dot(&single_dvalues));
        });

    dinputs
}

/// Gradient of `cce_mean(softmax(z), targets)` with respect to the logits
/// `z`, given the softmax outputs `softmax_outputs = softmax(z)`.
pub fn softmax_and_cce_grad(
    softmax_outputs: &Array2<Float>,
    targets: &Array2<Float>,
) -> Array2<Float> {
    (softmax_outputs - targets) / softmax_outputs.nrows() as Float
}

/// Keeps probabilities away from 0 and 1 so that `ln` and division stay
/// finite. Used by both the loss and its gradient so they agree.
fn clip_probability(p: Float) -> Float {
    p.clamp(Float::EPSILON, 1.0 - Float::EPSILON)
}

pub fn cce_mean(predictions: &Array2<Float>, targets: &Array2<Float>) -> Float {
    cce(predictions, targets).mean().unwrap()
}

fn cce(predictions: &Array2<Float>, targets: &Array2<Float>) -> Array1<Float> {
    -(predictions * targets)
        .sum_axis(Axis(1))
        .mapv(|p| clip_probability(p).ln())
}

pub fn cce_grad(
    dvalues: &Array2<Float>,
    targets: &Array2<Float>,
) -> Array2<Float> {
    let dinputs = -targets / dvalues.mapv(clip_probability);
    dinputs / targets.nrows() as Float
}

#[cfg(test)]
mod test {
    use ndarray::Array2;

    use crate::Float;

    use super::{cce_grad, softmax_and_cce_grad, softmax_grad};

    #[test]
    fn derive_cce_then_softmax() {
        let softmax_outputs = Array2::<Float>::from_shape_vec(
            (3, 3),
            vec![0.7, 0.1, 0.2, 0.1, 0.5, 0.4, 0.02, 0.9, 0.08],
        )
        .unwrap();

        let class_targets = Array2::<Float>::from_shape_vec(
            (3, 3),
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
        )
        .unwrap();

        let dvalues1 = softmax_and_cce_grad(&softmax_outputs, &class_targets);

        let dinputs2 = cce_grad(&softmax_outputs, &class_targets);
        let dvalues2 = softmax_grad(&softmax_outputs, &dinputs2);

        println!("{}", dvalues1);
        println!("{}", dvalues2);

        for (one, two) in dvalues1.into_iter().zip(dvalues2) {
            assert!((one - two).abs() < 1e-6, "|{} - {}| > 1e-6", one, two);
        }
    }
}
