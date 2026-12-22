//! A small decoder-only transformer language model (the GPT architecture).
//!
//! # The task
//!
//! Given the tokens so far, predict the next one. Training needs nothing
//! but raw text: every position of every sequence is a training example,
//! with the following token as its label. Trained long enough on enough
//! text, a model gets good at this only by picking up spelling, grammar,
//! style and, eventually, facts.
//!
//! # The architecture
//!
//! ```text
//! token ids ──> token embedding + position embedding
//!           ──> N x TransformerBlock (causal self-attention + feed-forward)
//!           ──> LayerNorm ──> Dense to vocab_size ──> logits
//! ```
//!
//! Attention on its own has no notion of order (it is a weighted sum), so
//! every position also gets a learned position vector. The causal mask
//! makes the prediction at position `t` depend only on tokens `0..=t`, so
//! one forward pass over a sequence of length `T` trains `T` predictions at
//! once.

use crate::Float;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use ndarray::Array1;
use ndarray_rand::rand::Rng;
use serde::{Deserialize, Serialize};

use crate::autograd::{AsMatrix, Tensor, no_grad};
use crate::modules::{Embedding, LayerNorm, TransformerBlock};
use crate::{Dense, NNError};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerLmConfig {
    pub vocab_size: usize,
    /// Longest sequence the model can look at (the number of position
    /// vectors).
    pub context_len: usize,
    /// Width of every token vector.
    pub dim: usize,
    pub n_heads: usize,
    pub n_layers: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerLm {
    pub config: TransformerLmConfig,
    pub token_embedding: Embedding,
    pub position_embedding: Embedding,
    pub blocks: Vec<TransformerBlock>,
    pub final_norm: LayerNorm,
    pub head: Dense,
}

impl TransformerLm {
    pub fn new(config: TransformerLmConfig) -> Self {
        let dim = config.dim;
        Self {
            token_embedding: Embedding::new(config.vocab_size, dim, 0.02),
            position_embedding: Embedding::new(config.context_len, dim, 0.02),
            blocks: (0..config.n_layers)
                .map(|_| TransformerBlock::new(dim, config.n_heads))
                .collect(),
            final_norm: LayerNorm::new(dim),
            head: Dense::new(dim, config.vocab_size),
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
        params.extend(self.head.params());
        params
    }

    /// Total number of learned numbers.
    pub fn n_params(&self) -> usize {
        self.params().iter().map(|p| p.len()).sum()
    }

    /// Logits for every position of every sequence: row `b * T + t` scores
    /// the token that follows `sequences[b][t]`. Shape
    /// `(batch * T) x vocab_size`.
    ///
    /// # Panics
    ///
    /// Panics if the sequences are empty, differ in length, or are longer
    /// than `context_len`.
    pub fn forward(&self, sequences: &[Vec<usize>]) -> Tensor {
        let seq_len = sequences.first().map_or(0, Vec::len);
        assert!(seq_len > 0, "need at least one non-empty sequence");
        assert!(
            sequences.iter().all(|s| s.len() == seq_len),
            "all sequences must have the same length"
        );
        assert!(
            seq_len <= self.config.context_len,
            "sequence length {seq_len} exceeds the context of {}",
            self.config.context_len
        );

        let ids: Vec<usize> = sequences.iter().flatten().copied().collect();
        let positions: Vec<usize> =
            (0..sequences.len()).flat_map(|_| 0..seq_len).collect();

        let mut x = self
            .token_embedding
            .forward(&ids)
            .add(&self.position_embedding.forward(&positions));
        let lengths = vec![seq_len; sequences.len()];
        for block in &self.blocks {
            x = block.forward(&x, &lengths, true);
        }
        self.head.forward(&self.final_norm.forward(&x))
    }

    /// Mean cross-entropy of predicting `targets[b][t]` from
    /// `inputs[b][..=t]`.
    pub fn loss(
        &self,
        inputs: &[Vec<usize>],
        targets: &[Vec<usize>],
    ) -> Tensor {
        let targets: Vec<usize> = targets.iter().flatten().copied().collect();
        self.forward(inputs).cross_entropy(&targets)
    }

    /// Continues `prompt` by `n_tokens` tokens, sampling each from the
    /// predicted distribution. `temperature` below 1 makes the choice more
    /// conservative, above 1 more adventurous; near 0 it always picks the
    /// most likely token.
    pub fn generate(
        &self,
        prompt: &[usize],
        n_tokens: usize,
        temperature: Float,
        rng: &mut impl Rng,
    ) -> Vec<usize> {
        let mut tokens = prompt.to_vec();
        no_grad(|| {
            for _ in 0..n_tokens {
                // Only the last context_len tokens fit.
                let start =
                    tokens.len().saturating_sub(self.config.context_len);
                let context = tokens[start..].to_vec();
                let logits = self.forward(&[context]);
                let last = logits
                    .value()
                    .matrix()
                    .row(logits.shape2().0 - 1)
                    .to_owned();
                tokens.push(sample(&last, temperature, rng));
            }
        });
        tokens
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), NNError> {
        let writer = BufWriter::new(File::create(path)?);
        Ok(serde_json::to_writer(writer, self)?)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, NNError> {
        let reader = BufReader::new(File::open(path)?);
        Ok(serde_json::from_reader(reader)?)
    }
}

/// Draws an index from `softmax(logits / temperature)`.
fn sample(
    logits: &Array1<Float>,
    temperature: Float,
    rng: &mut impl Rng,
) -> usize {
    let temperature = temperature.max(1e-6);
    let max = logits.fold(Float::NEG_INFINITY, |acc, &v| acc.max(v));
    let weights = logits.mapv(|v| ((v - max) / temperature).exp());
    let mut target = rng.random::<Float>() * weights.sum();
    for (i, &w) in weights.iter().enumerate() {
        target -= w;
        if target <= 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

/// `batch_size` random windows of `seq_len + 1` tokens from `tokens`,
/// split into inputs (the first `seq_len`) and targets (the same window
/// shifted by one: the token that follows each input).
///
/// `tokens` can be ids in memory (`&[usize]`) or a memory-mapped
/// [`TokenFile`](crate::text::TokenFile) (`&[u16]`).
///
/// # Panics
///
/// Panics if `tokens` is not longer than `seq_len`.
pub fn sample_batch<T: Copy + Into<usize>>(
    tokens: &[T],
    batch_size: usize,
    seq_len: usize,
    rng: &mut impl Rng,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    assert!(tokens.len() > seq_len, "corpus shorter than one sequence");
    let starts: Vec<usize> = (0..batch_size)
        .map(|_| rng.random_range(0..tokens.len() - seq_len))
        .collect();
    windows_at(tokens, &starts, seq_len)
}

/// Inputs and targets of the windows of `seq_len + 1` tokens starting at
/// `starts`, as in [`sample_batch`]. Fixed starts give the same batch every
/// time, which makes validation losses comparable between runs.
///
/// # Panics
///
/// Panics if a window runs past the end of `tokens`.
pub fn windows_at<T: Copy + Into<usize>>(
    tokens: &[T],
    starts: &[usize],
    seq_len: usize,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    starts
        .iter()
        .map(|&start| {
            let window: Vec<usize> = tokens[start..start + seq_len + 1]
                .iter()
                .map(|&t| t.into())
                .collect();
            (window[..seq_len].to_vec(), window[1..].to_vec())
        })
        .unzip()
}
