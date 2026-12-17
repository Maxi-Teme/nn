use ndarray::{Array, Array1, Array2, Axis, Dimension, Zip};
use ndarray_stats::QuantileExt;

pub fn relu(inputs: &Array2<f64>) -> Array2<f64> {
    inputs.map(|i| i.max(0.0))
}

pub fn relu_grad(finputs: &Array2<f64>, dvalues: &Array2<f64>) -> Array2<f64> {
    dvalues * finputs.map(|i| if *i <= 0.0 { 0.0 } else { 1.0 })
}

pub fn softmax(inputs: &Array2<f64>) -> Array2<f64> {
    let mut result = Array2::<f64>::zeros(inputs.raw_dim());

    Zip::from(result.axis_iter_mut(Axis(0)))
        .and(inputs.axis_iter(Axis(0)))
        .for_each(|mut result, row| {
            let max = row.fold(f64::NEG_INFINITY, |acc, x| x.max(acc));
            let exps = row.map(|x| (x - max).exp());

            result.assign(&(&exps / exps.sum()));
        });

    result
}

/// foutputs: by softmax activated values
pub fn softmax_grad(
    foutputs: &Array2<f64>,
    dvalues: &Array2<f64>,
) -> Array2<f64> {
    let mut dinputs = Array2::<f64>::zeros(dvalues.raw_dim());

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
    softmax_outputs: &Array2<f64>,
    targets: &Array2<f64>,
) -> Array2<f64> {
    (softmax_outputs - targets) / softmax_outputs.nrows() as f64
}

//
// cost functions
//

/// Keeps probabilities away from 0 and 1 so that `ln` and division stay
/// finite. Used by both the loss and its gradient so they agree.
fn clip_probability(p: f64) -> f64 {
    p.clamp(f64::EPSILON, 1.0 - f64::EPSILON)
}

pub fn cce_mean(predictions: &Array2<f64>, targets: &Array2<f64>) -> f64 {
    cce(predictions, targets).mean().unwrap()
}

fn cce(predictions: &Array2<f64>, targets: &Array2<f64>) -> Array1<f64> {
    -(predictions * targets)
        .sum_axis(Axis(1))
        .mapv(|p| clip_probability(p).ln())
}

pub fn cce_grad(dvalues: &Array2<f64>, targets: &Array2<f64>) -> Array2<f64> {
    let dinputs = -targets / dvalues.mapv(clip_probability);
    dinputs / targets.nrows() as f64
}

// accuracy
//

/// Fraction of rows whose largest prediction is at the same index as the
/// largest target (the hot entry of a one-hot row).
pub fn accuracy(predictions: &Array2<f64>, targets: &Array2<f64>) -> f64 {
    let correct = Zip::from(&argmax(predictions))
        .and(&argmax(targets))
        .fold(0usize, |acc, p, t| acc + usize::from(p == t));

    correct as f64 / targets.nrows() as f64
}

pub fn argmax(predictions: &Array2<f64>) -> Array1<usize> {
    predictions.map_axis(Axis(1), |a| a.argmax_skipnan().unwrap())
}

/// Replaces NaN with 0 and infinities with the largest finite value of the
/// same sign.
pub fn clamp64<D: Dimension>(arr: &mut Array<f64, D>) {
    arr.mapv_inplace(|v| {
        if v.is_nan() {
            0.0
        } else {
            v.clamp(f64::MIN, f64::MAX)
        }
    });
}

#[cfg(test)]
mod test {
    use ndarray::{Array1, Array2};

    use super::{
        accuracy, argmax, cce_grad, softmax_and_cce_grad, softmax_grad,
    };

    #[test]
    fn accuracy_test() {
        let predictions = Array2::<f64>::from_shape_vec(
            (4, 2),
            vec![0.1, 0.9, 0.2, 0.8, 0.51, 0.49, 0.7, 0.3],
        )
        .unwrap();

        let targets = Array2::<f64>::from_shape_vec(
            (4, 2),
            vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
        )
        .unwrap();
        let acc = accuracy(&predictions, &targets);
        assert_eq!(acc, 1.0);

        let targets = Array2::<f64>::from_shape_vec(
            (4, 2),
            vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        )
        .unwrap();
        let acc = accuracy(&predictions, &targets);
        assert_eq!(acc, 0.0);

        let targets = Array2::<f64>::from_shape_vec(
            (4, 2),
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let acc = accuracy(&predictions, &targets);
        assert_eq!(acc, 0.5);
    }

    #[test]
    fn derive_cce_then_softmax() {
        let softmax_outputs = Array2::<f64>::from_shape_vec(
            (3, 3),
            vec![0.7, 0.1, 0.2, 0.1, 0.5, 0.4, 0.02, 0.9, 0.08],
        )
        .unwrap();

        let class_targets = Array2::<f64>::from_shape_vec(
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
            assert!((one - two).abs() < 10e-16, "|{} - {}| > 10e-16", one, two);
        }
    }

    #[test]
    fn argmax_test() {
        let predictions = Array2::<f64>::from_shape_vec(
            (4, 2),
            vec![0.1, 0.9, 0.2, 0.8, 0.51, 0.49, 0.7, 0.3],
        )
        .unwrap();

        let amax = argmax(&predictions);

        let expected = Array1::<usize>::from_vec(vec![1, 1, 0, 0]);

        assert_eq!(amax, expected);
    }
}
