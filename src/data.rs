//! Preparing data: mini-batches, one-hot labels, and a toy dataset.
//!
//! # Mini-batches
//!
//! Computing the gradient on the whole dataset for every step is exact but
//! slow, and for large datasets impossible. Instead, every step uses a small
//! random subset, a *mini-batch*. Its gradient is a noisy estimate of the
//! full gradient, but many cheap noisy steps beat few expensive exact ones,
//! and the noise even helps to escape poor regions.
//!
//! One pass over all samples is an *epoch*. Shuffling before every epoch
//! makes every batch a fresh random mix.

use ndarray::{Array2, Axis};
use ndarray_rand::rand::seq::SliceRandom;
use ndarray_rand::rand_distr::{Distribution, Normal};

use crate::{Error, Float};

/// Iterator over the row indices of one epoch, `batch_size` at a time. The
/// last batch is smaller if `n_samples` is not a multiple of `batch_size`.
///
/// ```
/// use nn::data::batches;
///
/// let all: Vec<Vec<usize>> = batches(5, 2, false).collect();
/// assert_eq!(all, [vec![0, 1], vec![2, 3], vec![4]]);
/// ```
#[derive(Debug, Clone)]
pub struct Batches {
    indices: Vec<usize>,
    batch_size: usize,
    position: usize,
}

/// Batches of the indices `0..n_samples`, in random order if `shuffle`
/// (drawn from [`crate::random`], so [`set_seed`](crate::random::set_seed)
/// fixes the order).
///
/// # Panics
///
/// Panics if `batch_size` is 0.
pub fn batches(n_samples: usize, batch_size: usize, shuffle: bool) -> Batches {
    assert!(batch_size > 0, "batch size must be at least 1");
    let mut indices: Vec<usize> = (0..n_samples).collect();
    if shuffle {
        crate::random::with_rng(|rng| indices.shuffle(rng));
    }
    Batches {
        indices,
        batch_size,
        position: 0,
    }
}

impl Iterator for Batches {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Vec<usize>> {
        if self.position >= self.indices.len() {
            return None;
        }
        let end = (self.position + self.batch_size).min(self.indices.len());
        let batch = self.indices[self.position..end].to_vec();
        self.position = end;
        Some(batch)
    }
}

/// The given rows of `array`, in the given order.
pub fn select_rows(array: &Array2<Float>, rows: &[usize]) -> Array2<Float> {
    array.select(Axis(0), rows)
}

/// One row per label with a 1 in column `label` and 0 elsewhere, the
/// target format of the cross-entropy losses.
///
/// `classes` is given rather than taken from the largest label, so that a
/// split that happens to miss the top class still gets the full width.
/// [`argmax`](crate::functions::argmax) turns rows back into labels.
///
/// ```
/// use ndarray::array;
/// use nn::data::one_hot;
///
/// let y = one_hot(&[2, 0], 3).unwrap();
/// assert_eq!(y, array![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]);
/// ```
///
/// # Errors
///
/// [`Error::LabelOutOfRange`] if a label is `classes` or more.
pub fn one_hot(
    labels: &[usize],
    classes: usize,
) -> Result<Array2<Float>, Error> {
    let mut rows = Array2::zeros((labels.len(), classes));
    for (index, &label) in labels.iter().enumerate() {
        if label >= classes {
            return Err(Error::LabelOutOfRange {
                index,
                label,
                classes,
            });
        }
        rows[(index, label)] = 1.0;
    }
    Ok(rows)
}

/// The spiral dataset of the book *Neural Networks from Scratch*: `classes`
/// arms of `points` 2-D points each, winding around the origin, with a
/// little noise. Returns the points (one per row) and their arm as the
/// class label. A small problem that a straight line cannot separate.
///
/// The noise comes from [`crate::random`], so
/// [`set_seed`](crate::random::set_seed) makes it repeatable.
pub fn spiral(points: usize, classes: usize) -> (Array2<Float>, Vec<usize>) {
    let noise = Normal::new(0.0, 0.2).expect("valid deviation");
    let mut x = Array2::zeros((points * classes, 2));
    let mut labels = Vec::with_capacity(points * classes);
    // Steps between consecutive points; 0 for a single point.
    let step = 1.0 / (points.max(2) - 1) as Float;
    crate::random::with_rng(|rng| {
        for class in 0..classes {
            for i in 0..points {
                let radius = i as Float * step;
                let angle = ((class * 4) as Float
                    + 4.0 * i as Float * step
                    + noise.sample(rng))
                    * 2.5;
                let row = class * points + i;
                x[(row, 0)] = radius * angle.sin();
                x[(row, 1)] = radius * angle.cos();
                labels.push(class);
            }
        }
    });
    (x, labels)
}
