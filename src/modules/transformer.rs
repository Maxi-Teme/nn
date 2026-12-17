use serde::{Deserialize, Serialize};

use super::{LayerNorm, MultiHeadAttention};
use crate::Dense;
use crate::autograd::Tensor;

/// The position-wise feed-forward network of a transformer block:
/// `Dense(dim -> hidden)`, ReLU, `Dense(hidden -> dim)`, applied to every
/// row (position) independently. Attention mixes information between
/// positions; this is where each position then computes with it.
///
/// `hidden` is usually `4 * dim`. (GPT-2 uses GELU instead of ReLU, a
/// smooth variant; ReLU keeps this simpler and works nearly as well at
/// this size.)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedForward {
    pub expand: Dense,
    pub contract: Dense,
}

impl FeedForward {
    pub fn new(dim: usize, hidden: usize) -> Self {
        Self {
            expand: Dense::new(dim, hidden),
            contract: Dense::new(hidden, dim),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        self.contract.forward(&self.expand.forward(x).relu())
    }

    pub fn params(&self) -> Vec<Tensor> {
        let mut params = self.expand.params();
        params.extend(self.contract.params());
        params
    }
}

/// One transformer block, in the "pre-norm" arrangement of GPT-2:
///
/// ```text
/// x = x + attention(layer_norm_1(x))
/// x = x + feed_forward(layer_norm_2(x))
/// ```
///
/// The `x + ...` are **residual connections**: each sub-layer only adds a
/// correction to its input instead of replacing it. The gradient can flow
/// straight through the additions to early layers, which is what makes
/// deep stacks of blocks trainable.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerBlock {
    pub norm_1: LayerNorm,
    pub attention: MultiHeadAttention,
    pub norm_2: LayerNorm,
    pub feed_forward: FeedForward,
}

impl TransformerBlock {
    pub fn new(dim: usize, n_heads: usize) -> Self {
        Self {
            norm_1: LayerNorm::new(dim),
            attention: MultiHeadAttention::new(dim, n_heads),
            norm_2: LayerNorm::new(dim),
            feed_forward: FeedForward::new(dim, 4 * dim),
        }
    }

    /// `x` holds the sequences as stacked rows, `lengths[i]` rows for
    /// sequence `i` (see [`MultiHeadAttention`]). Returns the same shape.
    pub fn forward(
        &self,
        x: &Tensor,
        lengths: &[usize],
        causal: bool,
    ) -> Tensor {
        let attended =
            self.attention
                .forward(&self.norm_1.forward(x), lengths, causal);
        let x = x.add(&attended);
        let computed = self.feed_forward.forward(&self.norm_2.forward(&x));
        x.add(&computed)
    }

    pub fn params(&self) -> Vec<Tensor> {
        let mut params = self.norm_1.params();
        params.extend(self.attention.params());
        params.extend(self.norm_2.params());
        params.extend(self.feed_forward.params());
        params
    }
}
