use crate::Float;
use ndarray::{Array1, Array2, Axis};

use crate::NNError;

/// One-hot encodes class labels `0, 1, 2, ...`.
///
/// The number of classes is the largest label plus one, so a split that
/// happens to miss the top class gets a narrower encoding.
///
/// # Errors
///
/// [`NNError::InvalidLabel`] if a label is negative, fractional or not
/// finite.
pub fn one_hot_encode(ys: Array1<Float>) -> Result<Array2<Float>, NNError> {
    if let Some((index, &value)) = ys
        .iter()
        .enumerate()
        .find(|(_, y)| !y.is_finite() || **y < 0.0 || y.fract() != 0.0)
    {
        return Err(NNError::InvalidLabel { index, value });
    }

    let n_classes = ys.fold(0.0, |acc, &y| y.max(acc)) as usize + 1;
    let mut one_hot_encoded = Array2::<Float>::zeros((ys.len(), n_classes));

    for (idx, y) in ys.into_iter().enumerate() {
        one_hot_encoded[(idx, y as usize)] = 1.0;
    }

    Ok(one_hot_encoded)
}

/// Returns the index of the first non-zero entry of every row.
///
/// # Errors
///
/// [`NNError::EmptyOneHotRow`] if a row is all zeros.
pub fn one_hot_decode(ys: &Array2<Float>) -> Result<Array1<usize>, NNError> {
    ys.axis_iter(Axis(0))
        .enumerate()
        .map(|(index, row)| {
            row.iter()
                .position(|v| *v != 0.0)
                .ok_or(NNError::EmptyOneHotRow { index })
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Array1::from)
}
