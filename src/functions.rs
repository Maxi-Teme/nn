//! Plain array functions that the tensor operations and metrics share.

use crate::Float;
use ndarray::{Array1, Array2, Axis, Zip};
use ndarray_stats::QuantileExt;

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

/// Fraction of rows whose largest prediction is at the same index as the
/// largest target (the hot entry of a one-hot row).
pub fn accuracy(predictions: &Array2<Float>, targets: &Array2<Float>) -> Float {
    let correct = Zip::from(&argmax(predictions))
        .and(&argmax(targets))
        .fold(0usize, |acc, p, t| acc + usize::from(p == t));

    correct as Float / targets.nrows() as Float
}

/// The column of the largest entry of every row (NaN entries are
/// skipped): the predicted class, or the label of a one-hot row.
///
/// # Panics
///
/// Panics if a row is empty or all NaN.
pub fn argmax(predictions: &Array2<Float>) -> Array1<usize> {
    predictions.map_axis(Axis(1), |a| a.argmax_skipnan().unwrap())
}

#[cfg(test)]
mod test {
    use ndarray::{Array1, Array2};

    use crate::Float;

    use super::{accuracy, argmax};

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
