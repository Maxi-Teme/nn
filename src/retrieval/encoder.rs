use crate::Float;
use std::ops::Range;

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::autograd::{Tensor, no_grad};
use crate::modules::{Embedding, LayerNorm, TransformerBlock};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextEncoderConfig {
    pub vocab_size: usize,
    /// Longest input in tokens; longer texts are cut.
    pub max_len: usize,
    /// Length of the output vectors.
    pub dim: usize,
    pub n_heads: usize,
    pub n_layers: usize,
}

/// Turns a token sequence into one unit-length vector.
///
/// The same transformer blocks as the language model of step 4, with two
/// differences:
///
/// - **No causal mask.** The encoder sees the whole text at once; every
///   token may attend to every other one, before and after it.
/// - **Mean pooling.** The blocks give one vector per token; their average
///   is the vector of the whole text. It is then scaled to length 1, so the
///   dot product of two outputs is their cosine similarity, between -1
///   and 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextEncoder {
    pub config: TextEncoderConfig,
    pub token_embedding: Embedding,
    pub position_embedding: Embedding,
    pub blocks: Vec<TransformerBlock>,
    pub final_norm: LayerNorm,
}

impl TextEncoder {
    pub fn new(config: TextEncoderConfig) -> Self {
        let dim = config.dim;
        Self {
            token_embedding: Embedding::new(config.vocab_size, dim, 0.02),
            position_embedding: Embedding::new(config.max_len, dim, 0.02),
            blocks: (0..config.n_layers)
                .map(|_| TransformerBlock::new(dim, config.n_heads))
                .collect(),
            final_norm: LayerNorm::new(dim),
            config,
        }
    }

    pub fn params(&self) -> Vec<Tensor> {
        let mut params = self.token_embedding.params();
        params.extend(self.position_embedding.params());
        for block in &self.blocks {
            params.extend(block.params());
        }
        params.extend(self.final_norm.params());
        params
    }

    pub fn n_params(&self) -> usize {
        self.params()
            .iter()
            .map(|p| p.shape().0 * p.shape().1)
            .sum()
    }

    /// One vector per token: the sequences' tokens as stacked rows,
    /// `(sum of lengths) x dim`, each sequence cut to `max_len` tokens.
    /// Returns the rows and the length of every sequence.
    ///
    /// This is the encoder without pooling; the reader (step 6) scores
    /// every token from these.
    ///
    /// # Panics
    ///
    /// Panics if a sequence is empty.
    pub fn token_states(
        &self,
        sequences: &[Vec<usize>],
    ) -> (Tensor, Vec<usize>) {
        let max_len = self.config.max_len;
        let lengths: Vec<usize> =
            sequences.iter().map(|s| s.len().min(max_len)).collect();
        assert!(
            lengths.iter().all(|&n| n > 0),
            "cannot encode an empty sequence"
        );

        let ids: Vec<usize> = sequences
            .iter()
            .flat_map(|s| s[..s.len().min(max_len)].iter().copied())
            .collect();
        let positions: Vec<usize> =
            lengths.iter().flat_map(|&n| 0..n).collect();

        let mut x = self
            .token_embedding
            .forward(&ids)
            .add(&self.position_embedding.forward(&positions));
        for block in &self.blocks {
            x = block.forward(&x, &lengths, false);
        }
        (self.final_norm.forward(&x), lengths)
    }

    /// One unit-length row per sequence: `sequences.len() x dim`.
    /// Sequences may differ in length; each is cut to `max_len` tokens.
    ///
    /// # Panics
    ///
    /// Panics if a sequence is empty.
    pub fn forward(&self, sequences: &[Vec<usize>]) -> Tensor {
        let (x, lengths) = self.token_states(sequences);

        // Mean pooling: average the rows of every sequence.
        let mut pooled = Vec::with_capacity(lengths.len());
        for range in ranges(&lengths) {
            let n = range.len() as Float;
            pooled.push(x.slice_rows(range).sum_cols().scale(1.0 / n));
        }
        normalize_rows(&Tensor::concat_rows(&pooled))
    }

    /// Encodes many token sequences without recording a graph, `batch` at
    /// a time. Empty sequences get a zero vector.
    pub fn encode(
        &self,
        sequences: &[Vec<usize>],
        batch: usize,
    ) -> Array2<Float> {
        let mut out = Array2::zeros((sequences.len(), self.config.dim));
        let non_empty: Vec<usize> = (0..sequences.len())
            .filter(|&i| !sequences[i].is_empty())
            .collect();
        no_grad(|| {
            for chunk in non_empty.chunks(batch.max(1)) {
                let batch: Vec<Vec<usize>> =
                    chunk.iter().map(|&i| sequences[i].clone()).collect();
                let vectors = self.forward(&batch);
                for (row, &i) in vectors.value().rows().into_iter().zip(chunk) {
                    out.row_mut(i).assign(&row);
                }
            }
        });
        out
    }
}

/// Consecutive row ranges for the given lengths.
pub(crate) fn ranges(lengths: &[usize]) -> Vec<Range<usize>> {
    let mut start = 0;
    lengths
        .iter()
        .map(|&n| {
            start += n;
            start - n..start
        })
        .collect()
}

/// Scales every row to length 1: `x / sqrt(sum(x^2))`.
fn normalize_rows(x: &Tensor) -> Tensor {
    let inv_norm = x.powf(2.0).sum_rows().add_scalar(1e-12).powf(-0.5);
    x.mul(&inv_norm)
}
