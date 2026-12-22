use crate::Float;
use ndarray::{Array, Array1, Array2, Axis, Dimension, Zip};
use ndarray_stats::QuantileExt;

pub fn relu(inputs: &Array2<Float>) -> Array2<Float> {
    inputs.map(|i| i.max(0.0))
}

pub fn relu_grad(
    finputs: &Array2<Float>,
    dvalues: &Array2<Float>,
) -> Array2<Float> {
    dvalues * finputs.map(|i| if *i <= 0.0 { 0.0 } else { 1.0 })
}

/// Softmax of every row. Takes an owned matrix or a view.
pub fn softmax<S: ndarray::Data<Elem = Float>>(
    inputs: &ndarray::ArrayBase<S, ndarray::Ix2>,
) -> Array2<Float> {
    let mut result = inputs.to_owned();
    let row_softmax = |mut row: ndarray::ArrayViewMut1<Float>| {
        let max = row.fold(Float::NEG_INFINITY, |acc, &x| x.max(acc));
        row.mapv_inplace(|x| (x - max).exp());
        let sum = row.sum();
        row /= sum;
    };
    // Rows are independent: large inputs use all cores.
    if result.len() >= 1 << 15 {
        Zip::from(result.rows_mut()).par_for_each(row_softmax);
    } else {
        Zip::from(result.rows_mut()).for_each(row_softmax);
    }
    result
}

/// foutputs: by softmax activated values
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

//
// cost functions
//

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

// accuracy
//

/// Fraction of rows whose largest prediction is at the same index as the
/// largest target (the hot entry of a one-hot row).
pub fn accuracy(predictions: &Array2<Float>, targets: &Array2<Float>) -> Float {
    let correct = Zip::from(&argmax(predictions))
        .and(&argmax(targets))
        .fold(0usize, |acc, p, t| acc + usize::from(p == t));

    correct as Float / targets.nrows() as Float
}

pub fn argmax(predictions: &Array2<Float>) -> Array1<usize> {
    predictions.map_axis(Axis(1), |a| a.argmax_skipnan().unwrap())
}

/// Replaces NaN with 0 and infinities with the largest finite value of the
/// same sign.
pub fn clamp64<D: Dimension>(arr: &mut Array<Float, D>) {
    arr.mapv_inplace(|v| {
        if v.is_nan() {
            0.0
        } else {
            v.clamp(Float::MIN, Float::MAX)
        }
    });
}

#[cfg(test)]
mod test {
    use ndarray::{Array1, Array2};

    use crate::Float;

    use super::{
        accuracy, argmax, cce_grad, softmax_and_cce_grad, softmax_grad,
    };

    #[test]
    fn accuracy_test() {
        let predictions = Array2::<Float>::from_shape_vec(
            (4, 2),
            vec![0.1, 0.9, 0.2, 0.8, 0.51, 0.49, 0.7, 0.3],
        )
        .unwrap();

        let targets = Array2::<Float>::from_shape_vec(
            (4, 2),
            vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
        )
        .unwrap();
        let acc = accuracy(&predictions, &targets);
        assert_eq!(acc, 1.0);

        let targets = Array2::<Float>::from_shape_vec(
            (4, 2),
            vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        )
        .unwrap();
        let acc = accuracy(&predictions, &targets);
        assert_eq!(acc, 0.0);

        let targets = Array2::<Float>::from_shape_vec(
            (4, 2),
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let acc = accuracy(&predictions, &targets);
        assert_eq!(acc, 0.5);
    }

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

    #[test]
    fn argmax_test() {
        let predictions = Array2::<Float>::from_shape_vec(
            (4, 2),
            vec![0.1, 0.9, 0.2, 0.8, 0.51, 0.49, 0.7, 0.3],
        )
        .unwrap();

        let amax = argmax(&predictions);

        let expected = Array1::<usize>::from_vec(vec![1, 1, 0, 0]);

        assert_eq!(amax, expected);
    }
}
