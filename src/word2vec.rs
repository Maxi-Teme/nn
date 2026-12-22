//! word2vec: learning what tokens mean from the company they keep.
//!
//! # The idea
//!
//! "You shall know a word by the company it keeps" (Firth, 1957). Words
//! that appear in similar contexts tend to mean similar things: "triangle"
//! and "circle" both show up near "angle", "side", "draw". word2vec turns
//! that into a training task that needs no labels at all, only raw text:
//!
//! > Given a token, predict which tokens appear near it.
//!
//! Every token gets two vectors: a *center* vector (used when it is the
//! token in the middle) and a *context* vector (used when it is a
//! neighbour). The score for "`c` appears near `o`" is the dot product of
//! their vectors. Training pushes the score up for pairs that really occur
//! within a few tokens of each other, and down for random pairs. To
//! satisfy both, tokens with similar neighbours must end up with similar
//! center vectors. Those are the embeddings.
//!
//! # Skip-gram with negative sampling (Mikolov et al., 2013)
//!
//! For a real pair `(c, o)` and `k` random "negative" tokens `n_1..n_k`:
//!
//! ```text
//! loss = -ln sigmoid(c · o) - sum_i ln sigmoid(-c · n_i)
//! ```
//!
//! The first term wants `c · o` large, the others want `c · n_i` small.
//! Negatives are drawn with probability proportional to `count^0.75`, which
//! samples rare tokens a bit more often than their frequency.
//!
//! Very frequent tokens ("the", ",") carry little information and dominate
//! the pairs, so each occurrence is dropped with a probability that grows
//! with the token's frequency ("subsampling").
//!
//! The model is trained with autograd and Adam like everything else here;
//! only the data preparation is specific to word2vec.

use crate::Float;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use ndarray::{Array1, ArrayView1};
use ndarray_rand::rand::Rng;
use ndarray_rand::rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};

use crate::autograd::{AsMatrix, Tensor};
use crate::modules::Embedding;
use crate::{NNError, Optimizer};

/// Training settings. The defaults suit a corpus of a few MB.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Word2VecConfig {
    /// Length of every embedding vector.
    pub dim: usize,
    /// Neighbours up to this many tokens away on each side count as
    /// context. Each center uses a random window between 1 and this, so
    /// close neighbours count more often.
    pub window: usize,
    /// Random negative tokens per real pair.
    pub negatives: usize,
    /// Subsampling threshold: tokens more frequent than this fraction of
    /// the corpus are dropped more and more often. 0 disables it.
    pub subsample: Float,
    pub epochs: usize,
    /// Real pairs per training step.
    pub batch_size: usize,
    /// Adam learning rate.
    pub learning_rate: Float,
}

impl Default for Word2VecConfig {
    fn default() -> Self {
        Self {
            dim: 64,
            window: 4,
            negatives: 5,
            subsample: 1e-4,
            epochs: 5,
            batch_size: 1024,
            learning_rate: 0.003,
        }
    }
}

/// Skip-gram embeddings: a center and a context vector per token.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Word2Vec {
    /// The embeddings you keep.
    pub center: Embedding,
    /// Only needed for training.
    pub context: Embedding,
}

impl Word2Vec {
    /// Small random center vectors, zero context vectors (as in the
    /// original implementation).
    pub fn new(vocab_size: usize, dim: usize) -> Self {
        let center = Embedding::new(vocab_size, dim, 0.5 / dim as Float);
        let context = Embedding::new(vocab_size, dim, 0.0);
        Self { center, context }
    }

    pub fn params(&self) -> Vec<Tensor> {
        vec![self.center.table.clone(), self.context.table.clone()]
    }

    /// Mean skip-gram loss of a batch. `negatives` holds
    /// `centers.len() * k` tokens: `k` for every pair, in order.
    pub fn loss(
        &self,
        centers: &[usize],
        contexts: &[usize],
        negatives: &[usize],
    ) -> Tensor {
        let k = negatives.len() / centers.len();
        // Every center once per negative, aligned with `negatives`.
        let repeated: Vec<usize> = centers
            .iter()
            .flat_map(|&c| std::iter::repeat_n(c, k))
            .collect();

        // Row-wise dot products: (B x d) * (B x d), summed per row -> B x 1.
        let positive = self
            .center
            .forward(centers)
            .mul(&self.context.forward(contexts))
            .sum_rows();
        let negative = self
            .center
            .forward(&repeated)
            .mul(&self.context.forward(negatives))
            .sum_rows();

        let log_likelihood = positive
            .log_sigmoid()
            .sum()
            .add(&negative.neg().log_sigmoid().sum());
        log_likelihood.scale(-1.0 / centers.len() as Float)
    }

    /// Trains embeddings for a token sequence whose ids are below
    /// `vocab_size`. Calls `on_epoch(epoch, mean_loss)` after every epoch.
    pub fn train(
        tokens: &[usize],
        vocab_size: usize,
        config: &Word2VecConfig,
        mut on_epoch: impl FnMut(usize, Float),
    ) -> Self {
        let model = Self::new(vocab_size, config.dim);
        let params = model.params();
        let mut optimizer = Optimizer::adam(config.learning_rate);
        let mut rng = ndarray_rand::rand::rng();

        let mut counts = vec![0usize; vocab_size];
        for &token in tokens {
            counts[token] += 1;
        }
        let sampler = NegativeSampler::new(&counts);

        for epoch in 1..=config.epochs {
            let kept = subsample(tokens, &counts, config.subsample, &mut rng);
            let mut pairs = skip_gram_pairs(&kept, config.window, &mut rng);
            pairs.shuffle(&mut rng);

            let mut total_loss = 0.0;
            let mut n_batches = 0;
            for batch in pairs.chunks(config.batch_size) {
                let centers: Vec<usize> = batch.iter().map(|p| p.0).collect();
                let contexts: Vec<usize> = batch.iter().map(|p| p.1).collect();
                let negatives: Vec<usize> = (0..batch.len() * config.negatives)
                    .map(|_| sampler.sample(&mut rng))
                    .collect();

                let loss = model.loss(&centers, &contexts, &negatives);
                for param in &params {
                    param.zero_grad();
                }
                loss.backward();
                optimizer.step(&params);

                total_loss += loss.item();
                n_batches += 1;
            }
            on_epoch(epoch, total_loss / n_batches.max(1) as Float);
        }

        model
    }

    pub fn vocab_size(&self) -> usize {
        self.center.vocab_size()
    }

    /// The embedding of token `id`.
    pub fn vector(&self, id: usize) -> Array1<Float> {
        self.center.table.value().matrix().row(id).to_owned()
    }

    /// The `k` tokens whose embeddings point most nearly in the same
    /// direction as `id`'s (highest cosine similarity), best first, without
    /// `id` itself.
    pub fn most_similar(&self, id: usize, k: usize) -> Vec<(usize, Float)> {
        let query = self.vector(id);
        let mut similar = self.nearest(query.view(), k + 1);
        similar.retain(|&(other, _)| other != id);
        similar.truncate(k);
        similar
    }

    /// The `k` tokens with the highest cosine similarity to `vector`.
    pub fn nearest(
        &self,
        vector: ArrayView1<Float>,
        k: usize,
    ) -> Vec<(usize, Float)> {
        let table = self.center.table.value();
        let mut scores: Vec<(usize, Float)> = table
            .rows()
            .into_iter()
            .enumerate()
            .map(|(id, row)| (id, cosine_similarity(vector, row)))
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.truncate(k);
        scores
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

/// `a · b / (|a| |b|)`: 1 for the same direction, 0 for unrelated
/// (orthogonal), -1 for opposite. Ignores length, which mostly reflects
/// how often a token occurs.
pub fn cosine_similarity(a: ArrayView1<Float>, b: ArrayView1<Float>) -> Float {
    let norms = a.dot(&a).sqrt() * b.dot(&b).sqrt();
    if norms == 0.0 { 0.0 } else { a.dot(&b) / norms }
}

/// Drops frequent tokens at random. A token that makes up fraction `f` of
/// the corpus is kept with probability `(sqrt(f / t) + 1) * t / f`, the
/// formula of the original word2vec code. Rare tokens are always kept.
fn subsample(
    tokens: &[usize],
    counts: &[usize],
    threshold: Float,
    rng: &mut impl Rng,
) -> Vec<usize> {
    if threshold <= 0.0 {
        return tokens.to_vec();
    }
    let total = tokens.len() as Float;
    tokens
        .iter()
        .copied()
        .filter(|&token| {
            let ratio = counts[token] as Float / total / threshold;
            let keep = ((ratio).sqrt() + 1.0) / ratio;
            rng.random::<Float>() < keep
        })
        .collect()
}

/// `(center, context)` for every token and every neighbour within a random
/// window of 1 to `max_window` tokens on each side.
fn skip_gram_pairs(
    tokens: &[usize],
    max_window: usize,
    rng: &mut impl Rng,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for (i, &center) in tokens.iter().enumerate() {
        let window = rng.random_range(1..=max_window);
        let start = i.saturating_sub(window);
        let end = (i + window + 1).min(tokens.len());
        for (j, &context) in tokens.iter().enumerate().take(end).skip(start) {
            if j != i {
                pairs.push((center, context));
            }
        }
    }
    pairs
}

/// Draws tokens with probability proportional to `count^0.75`.
struct NegativeSampler {
    /// Running sums of the weights; sampling is a binary search in it.
    cumulative: Vec<Float>,
}

impl NegativeSampler {
    fn new(counts: &[usize]) -> Self {
        let mut total = 0.0;
        let cumulative = counts
            .iter()
            .map(|&count| {
                total += (count as Float).powf(0.75);
                total
            })
            .collect();
        Self { cumulative }
    }

    fn sample(&self, rng: &mut impl Rng) -> usize {
        let total = *self.cumulative.last().expect("non-empty vocabulary");
        let target = rng.random::<Float>() * total;
        // First index whose running sum exceeds the target.
        self.cumulative
            .partition_point(|&sum| sum <= target)
            .min(self.cumulative.len() - 1)
    }
}
