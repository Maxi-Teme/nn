use crate::Float;
use ndarray::{Array2, ArrayView1};
use serde::{Deserialize, Serialize};

/// Exact nearest-neighbour search over unit vectors.
///
/// Scores the query against every stored vector (one matrix-vector
/// product) and keeps the best. For tens of thousands of passages this
/// takes milliseconds. Millions would call for an approximate index
/// (clustering, graphs); the interface would stay the same.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorIndex {
    /// One row per item, normally of unit length.
    pub vectors: Array2<Float>,
}

impl VectorIndex {
    pub fn new(vectors: Array2<Float>) -> Self {
        Self { vectors }
    }

    pub fn len(&self) -> usize {
        self.vectors.nrows()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The `k` items with the largest dot product with `query`, best
    /// first: `(row, score)`.
    pub fn search(
        &self,
        query: ArrayView1<Float>,
        k: usize,
    ) -> Vec<(usize, Float)> {
        let scores = self.vectors.dot(&query);
        top_k(scores.iter().copied(), k)
    }
}

/// Indices and values of the `k` largest values, largest first.
pub(super) fn top_k(
    scores: impl Iterator<Item = Float>,
    k: usize,
) -> Vec<(usize, Float)> {
    let mut ranked: Vec<(usize, Float)> = scores.enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(k);
    ranked
}
