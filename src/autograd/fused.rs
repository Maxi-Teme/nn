//! Fused operations: a whole layer computed as one node of the graph.
//!
//! Everything here could be (and in earlier versions of nn was) built
//! from the basic operations in `ops.rs`, and autograd would derive the
//! gradients. That is the clearest way to write a layer, but slow: layer
//! normalization took eight graph nodes and as many temporary matrices,
//! and attention took about ten per head and sequence. A fused operation
//! computes the layer in one pass and has a hand-written backward rule,
//! which is how real frameworks do it (PyTorch's `layer_norm` and
//! `scaled_dot_product_attention`).
//!
//! The tests compare every fused op with the composed version it replaces
//! and check its gradients numerically.
//!
//! Attention also runs on all CPU cores: every (sequence, head) pair is
//! independent, so [rayon](https://docs.rs/rayon) hands them out to a
//! thread pool.

use ndarray::{Array1, Array2, ArrayD, ArrayView2, Axis, s};
use rayon::prelude::*;

use super::Tensor;
use super::matrix::{AsMatrix, rows_of, unflatten};
use super::ops::{InputGrad, Op};
use crate::Float;

impl Tensor {
    /// `self · weights + bias`: a dense layer, `(n x k) · (k x m) + (1 x
    /// m)`. With more axes, every row along the last axis goes through
    /// the layer: `(..., k) -> (..., m)`.
    pub fn linear(&self, weights: &Tensor, bias: &Tensor) -> Tensor {
        let value = {
            let (xv, wv, bv) = (self.value(), weights.value(), bias.value());
            let (x, w, b) = (rows_of(&xv), wv.matrix(), bv.matrix());
            assert_eq!(
                x.ncols(),
                w.nrows(),
                "linear: input {:?} does not fit weights {:?}",
                xv.shape(),
                w.dim()
            );
            assert_eq!(b.dim(), (1, w.ncols()), "linear: bias shape");
            let mut y = x.dot(&w);
            y += &b;
            unflatten(y, xv.shape())
        };
        Tensor::from_op(
            value,
            Op::Linear {
                x: self.clone(),
                w: weights.clone(),
                b: bias.clone(),
            },
        )
    }

    /// Layer normalization of every row: `(x - mean) / sqrt(var + eps) *
    /// gamma + beta`, with `gamma` and `beta` of shape `1 x m`. With more
    /// axes, along the last one. See
    /// [`LayerNorm`](crate::modules::LayerNorm).
    pub fn layer_norm(
        &self,
        gamma: &Tensor,
        beta: &Tensor,
        eps: Float,
    ) -> Tensor {
        let xv = self.value();
        let shape = xv.shape().to_vec();
        let x = rows_of(&xv);
        let cols = x.ncols() as Float;
        let mut normalized = x.to_owned();
        let mut inv_std = Array1::zeros(x.nrows());
        for (mut row, inv) in
            normalized.rows_mut().into_iter().zip(&mut inv_std)
        {
            let mean = row.sum() / cols;
            row -= mean;
            let var = row.iter().map(|v| v * v).sum::<Float>() / cols;
            *inv = 1.0 / (var + eps).sqrt();
            row *= *inv;
        }
        drop(x);
        drop(xv);
        let value = unflatten(
            &normalized * &gamma.value().matrix() + beta.value().matrix(),
            &shape,
        );
        Tensor::from_op(
            value,
            Op::LayerNorm {
                x: self.clone(),
                gamma: gamma.clone(),
                beta: beta.clone(),
                normalized,
                inv_std,
            },
        )
    }

    /// Multi-head scaled dot-product attention over ragged sequences.
    ///
    /// `q`, `k` and `v` hold the queries, keys and values of all
    /// sequences stacked, `(sum of lengths) x dim`; `lengths` splits the
    /// rows into sequences. Each head works on its own `dim / n_heads`
    /// columns. For every sequence and head:
    ///
    /// ```text
    /// weights = softmax(q kᵀ / sqrt(head_dim))   (masked if causal)
    /// out     = weights v
    /// ```
    ///
    /// See [`MultiHeadAttention`](crate::modules::MultiHeadAttention).
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ, `dim` is not a multiple of `n_heads`,
    /// or `lengths` does not add up to the rows.
    pub fn attention(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        lengths: &[usize],
        n_heads: usize,
        causal: bool,
    ) -> Tensor {
        let (qg, kg, vg) = (q.value(), k.value(), v.value());
        let (qv, kv, vv) = (qg.matrix(), kg.matrix(), vg.matrix());
        let (rows, dim) = qv.dim();
        assert!(kv.dim() == (rows, dim) && vv.dim() == (rows, dim));
        assert!(n_heads > 0 && dim % n_heads == 0, "dim % n_heads != 0");
        assert_eq!(lengths.iter().sum::<usize>(), rows, "lengths vs rows");
        assert!(lengths.iter().all(|&n| n > 0), "empty sequence");
        let blocks = Blocks::new(lengths, dim, n_heads);
        // Plain views: the `Ref` guards cannot cross threads.
        let (qa, ka, va) = (&qv, &kv, &vv);

        // Every (sequence, head) pair on its own core.
        let results: Vec<(Array2<Float>, Array2<Float>)> = blocks
            .list
            .par_iter()
            .map(|block| {
                let (q, k, v) = (block.of(qa), block.of(ka), block.of(va));
                let mut scores = q.dot(&k.t()) * blocks.scale;
                if causal {
                    for ((i, j), s) in scores.indexed_iter_mut() {
                        if j > i {
                            *s = Float::NEG_INFINITY;
                        }
                    }
                }
                let weights = crate::functions::softmax(&scores);
                let out = weights.dot(&v);
                (weights, out)
            })
            .collect();

        let mut value = Array2::zeros((rows, dim));
        let mut weights = Vec::with_capacity(results.len());
        for (block, (w, out)) in blocks.list.iter().zip(results) {
            value.slice_mut(block.slice()).assign(&out);
            weights.push(w);
        }
        drop((qg, kg, vg));

        Tensor::from_op(
            value,
            Op::Attention {
                q: q.clone(),
                k: k.clone(),
                v: v.clone(),
                lengths: lengths.to_vec(),
                n_heads,
                weights,
            },
        )
    }
}

/// The (sequence, head) blocks of an attention input.
struct Blocks {
    list: Vec<Block>,
    /// `1 / sqrt(head_dim)`.
    scale: Float,
}

/// Rows of one sequence, columns of one head.
struct Block {
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
}

impl Block {
    fn slice(
        &self,
    ) -> ndarray::SliceInfo<
        [ndarray::SliceInfoElem; 2],
        ndarray::Ix2,
        ndarray::Ix2,
    > {
        s![self.rows.clone(), self.cols.clone()]
    }

    fn of<'a>(&self, a: &ArrayView2<'a, Float>) -> ArrayView2<'a, Float> {
        (*a).slice_move(self.slice())
    }
}

impl Blocks {
    fn new(lengths: &[usize], dim: usize, n_heads: usize) -> Self {
        let head_dim = dim / n_heads;
        let mut list = Vec::with_capacity(lengths.len() * n_heads);
        let mut start = 0;
        for &len in lengths {
            for head in 0..n_heads {
                list.push(Block {
                    rows: start..start + len,
                    cols: head * head_dim..(head + 1) * head_dim,
                });
            }
            start += len;
        }
        Self {
            list,
            scale: 1.0 / (head_dim as Float).sqrt(),
        }
    }
}

/// `y = x W + b`: `dx = g Wᵀ`, `dW = xᵀ g`, `db` = column sums of `g`.
pub(super) fn linear_backward(
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    grad: &ArrayD<Float>,
) -> Vec<InputGrad> {
    let mut out = Vec::new();
    let g = rows_of(grad);
    if x.requires_grad() {
        let dx = g.dot(&w.value().matrix().t());
        out.push(InputGrad::full(x, unflatten(dx, &x.shape())));
    }
    if w.requires_grad() {
        let xv = x.value();
        let dw = rows_of(&xv).t().dot(&g);
        out.push(InputGrad::full(w, dw.into_dyn()));
    }
    if b.requires_grad() {
        out.push(InputGrad::full(
            b,
            g.sum_axis(Axis(0)).insert_axis(Axis(0)).into_dyn(),
        ));
    }
    out
}

/// Layer norm, with `x̂` the normalized rows and `s` = 1/std per row:
/// `dgamma` = column sums of `g x̂`, `dbeta` = column sums of `g`, and
/// with `d = g gamma`:
/// `dx = s (d - mean(d) - x̂ mean(d x̂))` per row.
pub(super) fn layer_norm_backward(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    normalized: &Array2<Float>,
    inv_std: &Array1<Float>,
    grad: &ArrayD<Float>,
) -> Vec<InputGrad> {
    let mut out = Vec::new();
    let grad = rows_of(grad);
    if gamma.requires_grad() {
        let g = (&grad * normalized).sum_axis(Axis(0)).insert_axis(Axis(0));
        out.push(InputGrad::full(gamma, g.into_dyn()));
    }
    if beta.requires_grad() {
        out.push(InputGrad::full(
            beta,
            grad.sum_axis(Axis(0)).insert_axis(Axis(0)).into_dyn(),
        ));
    }
    if x.requires_grad() {
        let mut dx = &grad * &gamma.value().matrix();
        let cols = dx.ncols() as Float;
        for ((mut d, xhat), &s) in dx
            .rows_mut()
            .into_iter()
            .zip(normalized.rows())
            .zip(inv_std)
        {
            let mean_d = d.sum() / cols;
            let mean_dx = d.dot(&xhat) / cols;
            d.zip_mut_with(&xhat, |d, &xh| {
                *d = s * (*d - mean_d - xh * mean_dx)
            });
        }
        out.push(InputGrad::full(x, unflatten(dx, &x.shape())));
    }
    out
}

/// Attention, per (sequence, head) block with `P` the weights and `G`
/// the incoming gradient of the block's output:
///
/// ```text
/// dV = Pᵀ G
/// dP = G Vᵀ
/// dS = P * (dP - rowsum(dP * P)) * scale     (the softmax rule)
/// dQ = dS K
/// dK = dSᵀ Q
/// ```
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_backward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    lengths: &[usize],
    n_heads: usize,
    weights: &[Array2<Float>],
    grad: &ArrayView2<'_, Float>,
) -> Vec<InputGrad> {
    let (qg, kg, vg) = (q.value(), k.value(), v.value());
    let (qv, kv, vv) = (qg.matrix(), kg.matrix(), vg.matrix());
    let blocks = Blocks::new(lengths, qv.ncols(), n_heads);
    let (qa, ka, va) = (&qv, &kv, &vv);

    let parts: Vec<[Array2<Float>; 3]> = blocks
        .list
        .par_iter()
        .zip(weights)
        .map(|(block, p)| {
            let g = block.of(grad);
            let (q, k, v) = (block.of(qa), block.of(ka), block.of(va));
            let dv = p.t().dot(&g);
            let dp = g.dot(&v.t());
            let row_dot = (&dp * p).sum_axis(Axis(1)).insert_axis(Axis(1));
            let ds = p * &(dp - &row_dot) * blocks.scale;
            [ds.dot(&k), ds.t().dot(&q), dv]
        })
        .collect();

    let shape = qv.dim();
    drop((qg, kg, vg));
    let mut full = [
        Array2::zeros(shape),
        Array2::zeros(shape),
        Array2::zeros(shape),
    ];
    for (block, part) in blocks.list.iter().zip(parts) {
        for (f, p) in full.iter_mut().zip(part) {
            f.slice_mut(block.slice()).assign(&p);
        }
    }
    let [dq, dk, dv] = full;
    [(q, dq), (k, dk), (v, dv)]
        .into_iter()
        .filter(|(t, _)| t.requires_grad())
        .map(|(t, g)| InputGrad::full(t, g.into_dyn()))
        .collect()
}
