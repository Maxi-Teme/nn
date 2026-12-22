use crate::Float;
use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::Dense;
use crate::autograd::Tensor;

/// Multi-head self-attention (Vaswani et al., 2017).
///
/// # What it does
///
/// Every position in a sequence looks at the other positions and takes in
/// information from the ones that are relevant to it. Each position emits
/// three vectors, computed from its own input by learned matrices:
///
/// - a **query**: what am I looking for?
/// - a **key**: what do I contain?
/// - a **value**: what do I pass on if someone attends to me?
///
/// The relevance of position `j` to position `i` is the dot product
/// `q_i · k_j`, scaled by `1/sqrt(d)` so the scores do not grow with the
/// vector length. A softmax over `j` turns the scores into weights that
/// sum to 1, and the output for `i` is the weighted sum of the values:
///
/// ```text
/// Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d) + mask) V
/// ```
///
/// With a **causal** mask, position `i` may only look at positions
/// `j <= i`: the mask is `-inf` above the diagonal, which the softmax turns
/// into weight 0. A model predicting the next token must not peek at it.
///
/// **Multiple heads** split the vectors into `n_heads` slices and run
/// attention on each slice independently, so different heads can track
/// different relations (the previous word, the subject of the sentence,
/// a matching bracket). Their outputs are concatenated and mixed by a final
/// linear layer.
///
/// # Shapes
///
/// The input holds several sequences as stacked rows, one row per
/// position: `(total positions) x dim`. `lengths` says how many rows
/// belong to each sequence, so sequences may differ in length and need no
/// padding. Attention runs per sequence, so no sequence ever sees another.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiHeadAttention {
    pub n_heads: usize,
    pub query: Dense,
    pub key: Dense,
    pub value: Dense,
    pub output: Dense,
}

impl MultiHeadAttention {
    /// # Panics
    ///
    /// Panics unless `dim` is a multiple of `n_heads`.
    pub fn new(dim: usize, n_heads: usize) -> Self {
        assert!(
            n_heads > 0 && dim % n_heads == 0,
            "dim {dim} must be a multiple of n_heads {n_heads}"
        );
        Self {
            n_heads,
            query: Dense::new(dim, dim),
            key: Dense::new(dim, dim),
            value: Dense::new(dim, dim),
            output: Dense::new(dim, dim),
        }
    }

    /// `x` holds the sequences as stacked rows, `lengths[i]` rows for
    /// sequence `i`. Returns the same shape.
    ///
    /// The attention itself is one fused operation,
    /// [`Tensor::attention`], which runs the (sequence, head) pairs on all
    /// cores; [`forward_unfused`](Self::forward_unfused) spells out the
    /// same computation step by step.
    ///
    /// # Panics
    ///
    /// Panics if `lengths` does not add up to the number of rows or holds a
    /// zero.
    pub fn forward(
        &self,
        x: &Tensor,
        lengths: &[usize],
        causal: bool,
    ) -> Tensor {
        let q = self.query.forward(x);
        let k = self.key.forward(x);
        let v = self.value.forward(x);
        let heads =
            Tensor::attention(&q, &k, &v, lengths, self.n_heads, causal);
        self.output.forward(&heads)
    }

    /// The same as [`forward`](Self::forward), built from basic autograd
    /// operations: one slice, matrix product and softmax per sequence and
    /// head. It is the readable version of the computation, and the tests
    /// check the fused [`Tensor::attention`] against it. About 3x slower.
    pub fn forward_unfused(
        &self,
        x: &Tensor,
        lengths: &[usize],
        causal: bool,
    ) -> Tensor {
        let (rows, dim) = x.shape2();
        assert_eq!(
            lengths.iter().sum::<usize>(),
            rows,
            "sequence lengths must add up to the {rows} rows"
        );
        assert!(lengths.iter().all(|&n| n > 0), "empty sequence");
        let head_dim = dim / self.n_heads;
        let scale = 1.0 / (head_dim as Float).sqrt();

        // All queries, keys and values at once: one matrix product each.
        let q = self.query.forward(x);
        let k = self.key.forward(x);
        let v = self.value.forward(x);

        let mut sequences = Vec::with_capacity(lengths.len());
        let mut start = 0;
        for &seq_len in lengths {
            let positions = start..start + seq_len;
            start += seq_len;
            let mask = Tensor::new(attention_mask(seq_len, causal));
            let mut heads = Vec::with_capacity(self.n_heads);
            for head in 0..self.n_heads {
                let cols = head * head_dim..(head + 1) * head_dim;
                let q = q.narrow(0, positions.clone()).narrow(1, cols.clone());
                let k = k.narrow(0, positions.clone()).narrow(1, cols.clone());
                let v = v.narrow(0, positions.clone()).narrow(1, cols);

                // seq_len x seq_len: row i holds how much i attends to j.
                let weights =
                    q.matmul(&k.t()).scale(scale).add(&mask).softmax();
                heads.push(weights.matmul(&v)); // seq_len x head_dim
            }
            sequences.push(Tensor::concat(&heads, 1));
        }

        self.output.forward(&Tensor::concat(&sequences, 0))
    }

    pub fn params(&self) -> Vec<Tensor> {
        [&self.query, &self.key, &self.value, &self.output]
            .iter()
            .flat_map(|dense| dense.params())
            .collect()
    }
}

/// `seq_len x seq_len` matrix added to the attention scores: 0 where
/// attention is allowed, `-inf` where it is not (above the diagonal, if
/// `causal`).
pub fn attention_mask(seq_len: usize, causal: bool) -> Array2<Float> {
    Array2::from_shape_fn((seq_len, seq_len), |(i, j)| {
        if causal && j > i {
            Float::NEG_INFINITY
        } else {
            0.0
        }
    })
}
