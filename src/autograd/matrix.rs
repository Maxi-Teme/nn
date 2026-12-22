//! Moving between n-dimensional values and matrices.
//!
//! Many operations are defined on rows: softmax, layer normalization, a
//! dense layer, cross-entropy. For a value with more than two axes they
//! act on the last axis, and every other axis just counts more rows. A
//! `(batch, time, features)` value is then a `(batch * time) x features`
//! matrix, which is how [`rows_of`] hands it to the matrix code.

use crate::Float;
use ndarray::{ArrayD, ArrayView2, ArrayViewMut2, CowArray, Ix2, IxDyn};

/// Views a tensor value as a matrix.
///
/// [`Tensor::value`](super::Tensor::value) returns an `ArrayD` (any number
/// of axes). Code that knows it has a matrix can call `.matrix()` on it to
/// get the 2-D methods back (`row`, `nrows`, `[(i, j)]`, `dot`):
///
/// ```
/// use ndarray::array;
/// use nn::autograd::{AsMatrix, Tensor};
///
/// let x = Tensor::new(array![[1.0, 2.0], [3.0, 4.0]]);
/// assert_eq!(x.value().matrix().row(1)[0], 3.0);
/// ```
pub trait AsMatrix {
    /// # Panics
    ///
    /// Panics if the value does not have exactly 2 axes.
    fn matrix(&self) -> ArrayView2<'_, Float>;

    /// # Panics
    ///
    /// Panics if the value does not have exactly 2 axes.
    fn matrix_mut(&mut self) -> ArrayViewMut2<'_, Float>;
}

impl AsMatrix for ArrayD<Float> {
    fn matrix(&self) -> ArrayView2<'_, Float> {
        let shape = self.shape().to_vec();
        self.view()
            .into_dimensionality::<Ix2>()
            .unwrap_or_else(|_| {
                panic!("expected a matrix, got shape {shape:?}")
            })
    }

    fn matrix_mut(&mut self) -> ArrayViewMut2<'_, Float> {
        let shape = self.shape().to_vec();
        self.view_mut()
            .into_dimensionality::<Ix2>()
            .unwrap_or_else(|_| {
                panic!("expected a matrix, got shape {shape:?}")
            })
    }
}

/// `a` as a matrix with its last axis as the columns and all other axes
/// merged into rows. A matrix is returned as a view, whatever its memory
/// order; other shapes are viewed without copying when they are stored in
/// row-major order, which is how every operation creates them.
///
/// A value with no axes is one row of one column.
pub(crate) fn rows_of(a: &ArrayD<Float>) -> CowArray<'_, Float, Ix2> {
    if a.ndim() == 2 {
        return CowArray::from(a.matrix());
    }
    let cols = a.shape().last().copied().unwrap_or(1);
    let rows = a.len().checked_div(cols).unwrap_or(0);
    if a.is_standard_layout() {
        CowArray::from(
            a.view()
                .into_shape_with_order((rows, cols))
                .expect("row-major data reshapes"),
        )
    } else {
        CowArray::from(
            a.as_standard_layout()
                .into_owned()
                .into_shape_with_order((rows, cols))
                .expect("row-major data reshapes"),
        )
    }
}

/// `shape` with its last axis replaced by `last` (for a value with no axes:
/// `[1, last]`).
pub(crate) fn with_last(shape: &[usize], last: usize) -> Vec<usize> {
    let mut out = shape.to_vec();
    match out.last_mut() {
        Some(l) => *l = last,
        None => out = vec![1, last],
    }
    out
}

/// Gives the rows-and-columns result of a row-wise operation the shape of
/// its n-dimensional input again: every axis but the last from `shape`,
/// the columns of `rows` as the last.
pub(crate) fn unflatten(
    rows: ndarray::Array2<Float>,
    shape: &[usize],
) -> ArrayD<Float> {
    let target = with_last(shape, rows.ncols());
    if shape.len() == 2 {
        return rows.into_dyn();
    }
    let rows = if rows.is_standard_layout() {
        rows
    } else {
        rows.as_standard_layout().into_owned()
    };
    rows.into_shape_with_order(IxDyn(&target))
        .expect("same number of entries")
}
