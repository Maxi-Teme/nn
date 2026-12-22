use crate::Float;
use ndarray::Array2;
use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::Normal;
use serde::{Deserialize, Serialize};

use crate::autograd::Tensor;

/// A lookup table with one learned vector per token.
///
/// Token ids are just names; an embedding gives every id a vector of
/// `dim` numbers that training is free to arrange. Looking up a token is
/// the same as multiplying its one-hot vector by the table, but much
/// cheaper.
#[derive(Debug, Serialize, Deserialize)]
pub struct Embedding {
    /// `vocab_size x dim`; row `i` is the vector of token `i`.
    pub table: Tensor,
}

impl Embedding {
    /// Entries drawn from a normal distribution with standard deviation
    /// `std`.
    pub fn new(vocab_size: usize, dim: usize, std: Float) -> Self {
        let table = crate::random::with_rng(|rng| {
            Array2::random_using(
                (vocab_size, dim),
                Normal::new(0.0, std).expect("finite std"),
                rng,
            )
        });
        Self {
            table: Tensor::param(table),
        }
    }

    /// Row `r` of the result is the vector of `ids[r]`.
    pub fn forward(&self, ids: &[usize]) -> Tensor {
        self.table.gather_rows(ids)
    }

    pub fn params(&self) -> Vec<Tensor> {
        vec![self.table.clone()]
    }

    pub fn vocab_size(&self) -> usize {
        self.table.shape2().0
    }

    pub fn dim(&self) -> usize {
        self.table.shape2().1
    }
}

/// A copy with its own table (cloning a [`Tensor`] would share it).
impl Clone for Embedding {
    fn clone(&self) -> Self {
        Self {
            table: self.table.deep_copy(),
        }
    }
}
