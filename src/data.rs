//! Mini-batches.
//!
//! Computing the gradient on the whole dataset for every step is exact but
//! slow, and for large datasets impossible. Instead, every step uses a small
//! random subset, a *mini-batch*. Its gradient is a noisy estimate of the
//! full gradient, but many cheap noisy steps beat few expensive exact ones,
//! and the noise even helps to escape poor regions.
//!
//! One pass over all samples is an *epoch*. Shuffling before every epoch
//! makes every batch a fresh random mix.

use crate::Float;
use ndarray::{Array2, Axis};
use ndarray_rand::rand::seq::SliceRandom;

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
