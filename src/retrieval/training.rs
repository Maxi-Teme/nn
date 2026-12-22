use crate::Float;
use ndarray::Array2;
use ndarray_rand::rand::Rng;
use ndarray_rand::rand::seq::index::sample;

use crate::autograd::Tensor;

/// Builds one batch of the inverse cloze task.
///
/// `passages[p]` holds the token ids of every sentence of passage `p`; only
/// passages with at least two sentences can be used. For `batch_size`
/// different passages, one sentence is taken out as the query and the
/// other sentences, in order, form the context. With probability
/// `keep_query`, the sentence is left in the context too: otherwise the
/// encoder would learn that the answer never repeats the question's
/// words, which is false for real questions.
///
/// Queries are cut to `max_query` tokens. A context longer than
/// `max_context` tokens is cut to a window around where the sentence was.
///
/// Returns `(queries, contexts)`; `contexts[i]` is the answer to
/// `queries[i]`.
///
/// # Panics
///
/// Panics if fewer than `batch_size` passages are given.
pub fn ict_batch(
    passages: &[Vec<Vec<usize>>],
    batch_size: usize,
    max_query: usize,
    max_context: usize,
    keep_query: Float,
    rng: &mut impl Rng,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    assert!(
        passages.len() >= batch_size,
        "need at least {batch_size} passages"
    );
    // Distinct passages: two pairs from the same passage would make a
    // correct answer count as a wrong one.
    let chosen = sample(rng, passages.len(), batch_size);

    chosen
        .into_iter()
        .map(|p| {
            let sentences = &passages[p];
            let taken = rng.random_range(0..sentences.len());
            let keep = rng.random::<Float>() < keep_query;

            let query: Vec<usize> =
                sentences[taken].iter().copied().take(max_query).collect();

            let mut context = Vec::new();
            let mut gap = 0; // position of the taken sentence in the context
            for (i, sentence) in sentences.iter().enumerate() {
                if i == taken {
                    gap = context.len();
                    if !keep {
                        continue;
                    }
                }
                context.extend_from_slice(sentence);
            }
            if context.len() > max_context {
                let start = gap
                    .saturating_sub(max_context / 2)
                    .min(context.len() - max_context);
                context = context[start..start + max_context].to_vec();
            }
            (query, context)
        })
        .unzip()
}

/// InfoNCE loss with in-batch negatives (as in CLIP and DPR).
///
/// `queries` and `passages` are `B x d` with unit rows; row `i` of each
/// belong together. The scores `Q Pᵀ / temperature` form a `B x B` matrix
/// whose diagonal holds the true pairs. Cross-entropy over each row asks
/// every query to pick its own passage among all `B`; cross-entropy over
/// each column asks every passage to pick its own query. The loss is the
/// mean of both.
///
/// Cosine similarities lie in `[-1, 1]`, too narrow for a softmax to be
/// confident; dividing by a small `temperature` (typically 0.05) stretches
/// them.
pub fn contrastive_loss(
    queries: &Tensor,
    passages: &Tensor,
    temperature: Float,
) -> Tensor {
    let n = queries.shape2().0;
    assert_eq!(passages.shape2().0, n, "one passage per query");
    let targets: Vec<usize> = (0..n).collect();
    let scores = queries.matmul(&passages.t()).scale(1.0 / temperature);
    scores
        .cross_entropy(&targets)
        .add(&scores.t().cross_entropy(&targets))
        .scale(0.5)
}

/// Fraction of queries whose own passage (same row) is among the `k`
/// highest-scoring passages: row `i` of `queries` belongs to row `i` of
/// `passages`.
pub fn recall_at_k(
    queries: &Array2<Float>,
    passages: &Array2<Float>,
    k: usize,
) -> Float {
    let scores = queries.dot(&passages.t());
    let hits = scores
        .rows()
        .into_iter()
        .enumerate()
        .filter(|(i, row)| {
            let own = row[*i];
            // Rank = how many passages score strictly higher.
            row.iter().filter(|&&s| s > own).count() < k
        })
        .count();
    hits as Float / queries.nrows().max(1) as Float
}
