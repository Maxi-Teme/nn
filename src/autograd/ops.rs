//! Every differentiable operation: its forward computation (a method on
//! [`Tensor`]) and its backward rule (a branch of [`Op::backward`]).
//!
//! # How to read a backward rule
//!
//! Say an op computes `y = f(a, b)` and the loss is `L`. The backward pass
//! hands the op `grad = dL/dy` (same shape as `y`). The op must return
//! `dL/da` and `dL/db`. By the chain rule, `dL/da = dL/dy * dy/da`, so each
//! rule is "the incoming gradient times the local derivative", written
//! with matrix operations so that it works for a whole batch at once.
//!
//! # Adding an operation
//!
//! 1. Add a variant to [`Op`] holding the inputs (and anything the
//!    backward rule needs that it cannot recompute from the output).
//! 2. Add a method on [`Tensor`] that computes the value and calls
//!    [`Tensor::from_op`].
//! 3. Add its backward rule to [`Op::backward`] and its inputs to
//!    [`Op::inputs`].
//! 4. Test it with [`check_gradients`](super::check_gradients).

use crate::Float;
use std::ops::Range;

use ndarray::{
    Array3, ArrayD, ArrayViewD, Axis, IxDyn, Slice, Zip, concatenate,
};
use rayon::prelude::*;

use super::matrix::{AsMatrix, rows_of, unflatten};
use super::{Tensor, conv, fused};

/// How a tensor was computed. Holds handles to the inputs, which keeps
/// them alive as long as the result is.
pub(crate) enum Op {
    /// A parameter or constant: nothing to differentiate further.
    Leaf,

    // Element-wise arithmetic with broadcasting.
    Add(Tensor, Tensor),
    Sub(Tensor, Tensor),
    Mul(Tensor, Tensor),
    Div(Tensor, Tensor),
    Scale(Tensor, Float),
    Powf(Tensor, Float),

    // Linear algebra.
    MatMul(Tensor, Tensor),
    /// Swaps the last two axes.
    Transpose(Tensor),

    // Moving entries around.
    Permute {
        x: Tensor,
        axes: Vec<usize>,
    },
    Reshape(Tensor),

    // Element-wise functions.
    Exp(Tensor),
    Ln(Tensor),
    Relu(Tensor),
    Sigmoid(Tensor),
    LogSigmoid(Tensor),
    Tanh(Tensor),
    Clamp(Tensor, Float, Float),

    // Reductions.
    Sum(Tensor),
    /// Sum along one axis, which is kept with length 1.
    SumAxis(Tensor),

    // Normalizations along the last axis.
    Softmax(Tensor),
    LogSoftmax(Tensor),

    // Indexing.
    GatherRows {
        table: Tensor,
        indices: Vec<usize>,
    },
    Slice {
        input: Tensor,
        /// One range per axis.
        ranges: Vec<Range<usize>>,
    },
    Concat {
        parts: Vec<Tensor>,
        axis: usize,
    },

    // Losses.
    CrossEntropy {
        logits: Tensor,
        targets: Vec<usize>,
    },

    // Fused layers, see `fused.rs`.
    Linear {
        x: Tensor,
        w: Tensor,
        b: Tensor,
    },
    LayerNorm {
        x: Tensor,
        gamma: Tensor,
        beta: Tensor,
        /// The input as rows (all axes but the last merged) after
        /// normalization, before `gamma` and `beta`.
        normalized: ndarray::Array2<Float>,
        /// `1 / sqrt(var + eps)` of every row.
        inv_std: ndarray::Array1<Float>,
    },
    Attention {
        q: Tensor,
        k: Tensor,
        v: Tensor,
        lengths: Vec<usize>,
        n_heads: usize,
        /// The softmax weights of every (sequence, head) block.
        weights: Vec<ndarray::Array2<Float>>,
    },

    // Images, see `conv.rs`.
    Conv2d {
        x: Tensor,
        w: Tensor,
        b: Tensor,
        win: conv::Window,
        /// The input patches (`im2col`), if the weights need a gradient.
        cols: Option<ndarray::Array2<Float>>,
    },
    MaxPool2d {
        x: Tensor,
        /// Position of every output's winner within its input plane.
        argmax: Vec<u32>,
    },
}

impl Op {
    /// Short name for `Debug` output.
    pub(super) fn name(&self) -> &'static str {
        match self {
            Self::Leaf => "leaf",
            Self::Add(..) => "add",
            Self::Sub(..) => "sub",
            Self::Mul(..) => "mul",
            Self::Div(..) => "div",
            Self::Scale(..) => "scale",
            Self::Powf(..) => "powf",
            Self::MatMul(..) => "matmul",
            Self::Transpose(..) => "transpose",
            Self::Permute { .. } => "permute",
            Self::Reshape(..) => "reshape",
            Self::Exp(..) => "exp",
            Self::Ln(..) => "ln",
            Self::Relu(..) => "relu",
            Self::Sigmoid(..) => "sigmoid",
            Self::LogSigmoid(..) => "log_sigmoid",
            Self::Tanh(..) => "tanh",
            Self::Clamp(..) => "clamp",
            Self::Sum(..) => "sum",
            Self::SumAxis(..) => "sum_axis",
            Self::Softmax(..) => "softmax",
            Self::LogSoftmax(..) => "log_softmax",
            Self::GatherRows { .. } => "gather_rows",
            Self::Slice { .. } => "slice",
            Self::Concat { .. } => "concat",
            Self::CrossEntropy { .. } => "cross_entropy",
            Self::Linear { .. } => "linear",
            Self::LayerNorm { .. } => "layer_norm",
            Self::Attention { .. } => "attention",
            Self::Conv2d { .. } => "conv2d",
            Self::MaxPool2d { .. } => "max_pool2d",
        }
    }

    /// The tensors this op read.
    pub(super) fn inputs(&self) -> Vec<&Tensor> {
        match self {
            Self::Leaf => vec![],
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::MatMul(a, b) => vec![a, b],
            Self::Scale(x, _)
            | Self::Powf(x, _)
            | Self::Transpose(x)
            | Self::Permute { x, .. }
            | Self::Reshape(x)
            | Self::Exp(x)
            | Self::Ln(x)
            | Self::Relu(x)
            | Self::Sigmoid(x)
            | Self::LogSigmoid(x)
            | Self::Tanh(x)
            | Self::Clamp(x, ..)
            | Self::Sum(x)
            | Self::SumAxis(x)
            | Self::Softmax(x)
            | Self::LogSoftmax(x) => vec![x],
            Self::GatherRows { table, .. } => vec![table],
            Self::Slice { input, .. } => vec![input],
            Self::Concat { parts, .. } => parts.iter().collect(),
            Self::CrossEntropy { logits, .. } => vec![logits],
            Self::Linear { x, w, b } => vec![x, w, b],
            Self::LayerNorm { x, gamma, beta, .. } => vec![x, gamma, beta],
            Self::Attention { q, k, v, .. } => vec![q, k, v],
            Self::Conv2d { x, w, b, .. } => vec![x, w, b],
            Self::MaxPool2d { x, .. } => vec![x],
        }
    }

    /// The inputs, by value. Used to free a graph without recursion.
    pub(super) fn into_inputs(self) -> Vec<Tensor> {
        self.inputs().into_iter().cloned().collect()
    }

    /// The chain rule for this op: given `grad = dL/dy` and the output
    /// `y`, returns `dL/dx` for every input `x` that requires a gradient.
    pub(super) fn backward(
        &self,
        grad: &ArrayD<Float>,
        y: &ArrayD<Float>,
    ) -> Vec<InputGrad> {
        // A slice passes its gradient back to the region it came from; the
        // rest of the input did not affect the output. Instead of building
        // a mostly-zero array the size of the input (expensive when
        // attention slices every head out of a large matrix), it returns
        // only the region, which is added in place.
        if let Self::Slice { input, ranges } = self {
            if !input.requires_grad() {
                return Vec::new();
            }
            return vec![InputGrad {
                input: input.clone(),
                grad: grad.clone(),
                region: Some(ranges.clone()),
            }];
        }

        // Fused layers have their rules in `fused.rs`.
        match self {
            Self::Linear { x, w, b } => {
                return fused::linear_backward(x, w, b, grad);
            }
            Self::LayerNorm {
                x,
                gamma,
                beta,
                normalized,
                inv_std,
            } => {
                return fused::layer_norm_backward(
                    x, gamma, beta, normalized, inv_std, grad,
                );
            }
            Self::Attention {
                q,
                k,
                v,
                lengths,
                n_heads,
                weights,
            } => {
                return fused::attention_backward(
                    q,
                    k,
                    v,
                    lengths,
                    *n_heads,
                    weights,
                    &grad.matrix(),
                );
            }
            Self::Conv2d { x, w, b, win, cols } => {
                return conv::conv2d_backward(
                    x,
                    w,
                    b,
                    win,
                    cols.as_ref(),
                    grad,
                );
            }
            Self::MaxPool2d { x, argmax } => {
                return conv::max_pool2d_backward(x, argmax, grad);
            }
            _ => {}
        }

        let mut grads = Vec::new();
        // Only spend work on inputs that need a gradient.
        let mut push = |x: &'_ Tensor, g: &dyn Fn() -> ArrayD<Float>| {
            if x.requires_grad() {
                grads.push(InputGrad {
                    input: x.clone(),
                    grad: g(),
                    region: None,
                });
            }
        };

        match self {
            Self::Leaf => {}

            // y = a + b: dy/da = 1, dy/db = 1. If an input was broadcast
            // (e.g. a bias row added to every sample), its gradient is the
            // sum over the copies.
            Self::Add(a, b) => {
                push(a, &|| unbroadcast(grad.clone(), &a.shape()));
                push(b, &|| unbroadcast(grad.clone(), &b.shape()));
            }
            // y = a - b: dy/da = 1, dy/db = -1.
            Self::Sub(a, b) => {
                push(a, &|| unbroadcast(grad.clone(), &a.shape()));
                push(b, &|| unbroadcast(-grad, &b.shape()));
            }
            // y = a * b: dy/da = b, dy/db = a.
            Self::Mul(a, b) => {
                push(a, &|| unbroadcast(grad * &*b.value(), &a.shape()));
                push(b, &|| unbroadcast(grad * &*a.value(), &b.shape()));
            }
            // y = a / b: dy/da = 1/b, dy/db = -a/b^2 = -y/b.
            Self::Div(a, b) => {
                push(a, &|| unbroadcast(grad / &*b.value(), &a.shape()));
                push(b, &|| unbroadcast(-(grad * y) / &*b.value(), &b.shape()));
            }
            // y = c * x: dy/dx = c.
            Self::Scale(x, c) => push(x, &|| grad * *c),
            // y = x^p: dy/dx = p * x^(p-1).
            Self::Powf(x, p) => {
                push(x, &|| grad * &x.value().mapv(|v| p * pow(v, p - 1.0)))
            }

            // Y = A B, with A (n x k), B (k x m), Y (n x m).
            // Y_ij = sum_l A_il B_lj, so dL/dA_il = sum_j dL/dY_ij B_lj,
            // which is the matrix product G Bᵀ. Likewise dL/dB = Aᵀ G.
            // With batch axes the same holds for every matrix of the
            // batch, and an input that was broadcast over the batch gets
            // the sum over the batch.
            Self::MatMul(a, b) => {
                let (av, bv) = (a.value(), b.value());
                match (av.ndim(), bv.ndim()) {
                    (2, 2) => {
                        let (am, bm, g) =
                            (av.matrix(), bv.matrix(), grad.matrix());
                        push(a, &|| g.dot(&bm.t()).into_dyn());
                        push(b, &|| am.t().dot(&g).into_dyn());
                    }
                    // Shared weights: every row of every batch entry is
                    // multiplied by the same matrix.
                    (_, 2) => {
                        let (ar, bm, g) =
                            (rows_of(&av), bv.matrix(), rows_of(grad));
                        push(a, &|| unflatten(g.dot(&bm.t()), av.shape()));
                        push(b, &|| ar.t().dot(&g).into_dyn());
                    }
                    _ => {
                        push(a, &|| {
                            let bt = swap_last(bv.view());
                            unbroadcast(
                                batched_matmul(grad.view(), bt),
                                av.shape(),
                            )
                        });
                        push(b, &|| {
                            let at = swap_last(av.view());
                            unbroadcast(
                                batched_matmul(at, grad.view()),
                                bv.shape(),
                            )
                        });
                    }
                }
            }
            // Transposing just moves entries around; move the gradient back.
            Self::Transpose(x) => push(x, &|| swap_last_owned(grad.view())),
            // Undo the permutation: axis `axes[i]` of x became axis `i`.
            Self::Permute { x, axes } => push(x, &|| {
                let mut inverse = vec![0; axes.len()];
                for (i, &axis) in axes.iter().enumerate() {
                    inverse[axis] = i;
                }
                grad.view()
                    .permuted_axes(inverse)
                    .as_standard_layout()
                    .into_owned()
            }),
            // The same entries in the same order: reshape back.
            Self::Reshape(x) => push(x, &|| {
                grad.to_shape(IxDyn(&x.shape()))
                    .expect("same number of entries")
                    .into_owned()
            }),

            // y = e^x: dy/dx = e^x = y.
            Self::Exp(x) => push(x, &|| grad * y),
            // y = ln x: dy/dx = 1/x.
            Self::Ln(x) => push(x, &|| grad / &*x.value()),
            // y = max(x, 0): dy/dx = 1 where x > 0, else 0.
            Self::Relu(x) => push(x, &|| {
                let x = x.value();
                let keep =
                    |&g: &Float, &x: &Float| if x > 0.0 { g } else { 0.0 };
                if grad.len() >= PARALLEL_MIN {
                    Zip::from(grad).and(&*x).par_map_collect(keep)
                } else {
                    Zip::from(grad).and(&*x).map_collect(keep)
                }
            }),
            // y = 1 / (1 + e^-x): dy/dx = y (1 - y).
            Self::Sigmoid(x) => push(x, &|| grad * &y.mapv(|y| y * (1.0 - y))),
            // y = ln(sigmoid(x)): dy/dx = 1 - sigmoid(x) = sigmoid(-x).
            Self::LogSigmoid(x) => {
                push(x, &|| grad * &x.value().mapv(|x| 1.0 / (1.0 + x.exp())))
            }
            // y = tanh x: dy/dx = 1 - y^2.
            Self::Tanh(x) => push(x, &|| grad * &y.mapv(|y| 1.0 - y * y)),
            // y = clamp(x, lo, hi): dy/dx = 1 inside the range, 0 where the
            // value was cut off (moving x there does not move y).
            Self::Clamp(x, lo, hi) => push(x, &|| {
                let mut g = grad.clone();
                Zip::from(&mut g).and(&*x.value()).for_each(|g, &x| {
                    if x < *lo || x > *hi {
                        *g = 0.0;
                    }
                });
                g
            }),

            // y = sum of all entries: every entry contributes with slope 1.
            Self::Sum(x) => {
                push(x, &|| ArrayD::from_elem(x.shape(), first(grad)))
            }
            // y = sum along one axis: every entry that went into a sum
            // gets that sum's gradient.
            Self::SumAxis(x) => push(x, &|| {
                grad.broadcast(IxDyn(&x.shape()))
                    .expect("kept axis has length 1")
                    .to_owned()
            }),

            // Per row, y = softmax(x) has Jacobian dy_i/dx_j = y_i (δ_ij -
            // y_j). Multiplying the incoming gradient g by it gives
            // dL/dx = y * (g - sum(g * y)), without building the matrix.
            Self::Softmax(x) => push(x, &|| {
                let dot = sum_last((grad * y).view());
                y * &(grad - &dot)
            }),
            // Per row, y = x - ln(sum e^x) has dy_i/dx_j = δ_ij - softmax_j,
            // so dL/dx = g - softmax(x) * sum(g).
            Self::LogSoftmax(x) => push(x, &|| {
                let softmax = y.mapv(Float::exp);
                let total = sum_last(grad.view());
                grad - &(softmax * &total)
            }),

            // Entry r of y (along the first axis) is entry indices[r] of
            // the table. Every lookup passes its gradient back to the entry
            // it came from; an entry looked up twice gets both added.
            Self::GatherRows { table, indices } => push(table, &|| {
                let mut g = ArrayD::zeros(table.shape());
                for (row, &index) in grad.outer_iter().zip(indices) {
                    let mut target = g.index_axis_mut(Axis(0), index);
                    target += &row;
                }
                g
            }),

            // Handled before the match.
            Self::Slice { .. }
            | Self::Linear { .. }
            | Self::LayerNorm { .. }
            | Self::Attention { .. }
            | Self::Conv2d { .. }
            | Self::MaxPool2d { .. } => unreachable!(),
            // Concatenation is the reverse: cut the gradient into the pieces
            // that came from each part.
            Self::Concat { parts, axis } => {
                let mut start = 0;
                for part in parts {
                    let end = start + part.shape()[*axis];
                    push(part, &|| {
                        grad.slice_axis(Axis(*axis), Slice::from(start..end))
                            .to_owned()
                    });
                    start = end;
                }
            }

            // loss = mean over rows of -log_softmax(logits)[target]. The
            // famous result: d loss / d logits = (softmax - one_hot) / n.
            // The probabilities are recomputed from the logits.
            Self::CrossEntropy { logits, targets } => push(logits, &|| {
                let n = targets.len() as Float;
                let logits = logits.value();
                let mut g = crate::functions::softmax(&rows_of(&logits));
                for (mut row, &target) in g.rows_mut().into_iter().zip(targets)
                {
                    row[target] -= 1.0;
                }
                unflatten(g * (first(grad) / n), logits.shape())
            }),
        }

        grads
    }
}

/// The gradient for one input of an op.
pub(crate) struct InputGrad {
    pub input: Tensor,
    pub grad: ArrayD<Float>,
    /// `None`: `grad` has the input's shape. `Some(ranges)`: `grad` covers
    /// only the block that the ranges (one per axis) cut out of the input;
    /// the rest is zero.
    pub region: Option<Vec<Range<usize>>>,
}

impl InputGrad {
    /// A gradient for the whole of `input`.
    pub(super) fn full(input: &Tensor, grad: ArrayD<Float>) -> Self {
        Self {
            input: input.clone(),
            grad,
            region: None,
        }
    }
}

/// The first entry: the value of a tensor with one entry.
fn first(a: &ArrayD<Float>) -> Float {
    *a.iter().next().expect("a non-empty gradient")
}

/// Sums `grad` down to `shape`, undoing a broadcast.
///
/// If a `1 x m` bias was added to an `n x m` batch, the forward pass used
/// the same bias for every row. Each copy passes its gradient back, so the
/// bias gets the sum over the rows. Axes that broadcasting added in front
/// are summed away the same way.
fn unbroadcast(mut grad: ArrayD<Float>, shape: &[usize]) -> ArrayD<Float> {
    while grad.ndim() > shape.len() {
        grad = grad.sum_axis(Axis(0));
    }
    for (axis, &len) in shape.iter().enumerate() {
        if len == 1 && grad.shape()[axis] != 1 {
            grad = grad.sum_axis(Axis(axis)).insert_axis(Axis(axis));
        }
    }
    grad
}

/// Sum along the last axis, kept with length 1.
fn sum_last(a: ArrayViewD<'_, Float>) -> ArrayD<Float> {
    let last = Axis(a.ndim().saturating_sub(1));
    a.sum_axis(last).insert_axis(last)
}

/// A view with the last two axes swapped (the transpose of every matrix
/// in a batch).
fn swap_last(mut a: ArrayViewD<'_, Float>) -> ArrayViewD<'_, Float> {
    let n = a.ndim();
    assert!(n >= 2, "transpose needs at least 2 axes, got {}", a.ndim());
    a.swap_axes(n - 2, n - 1);
    a
}

/// [`swap_last`], copied. A matrix keeps the transposed memory order
/// (a plain copy); more axes are stored row-major again.
fn swap_last_owned(a: ArrayViewD<'_, Float>) -> ArrayD<Float> {
    let swapped = swap_last(a);
    if swapped.ndim() == 2 {
        swapped.to_owned()
    } else {
        swapped.as_standard_layout().into_owned()
    }
}

/// `v^p`, with the common exponents computed without the (slow) general
/// `powf`.
fn pow(v: Float, p: Float) -> Float {
    match p {
        1.0 => v,
        2.0 => v * v,
        0.5 => v.sqrt(),
        -0.5 => 1.0 / v.sqrt(),
        -1.5 => 1.0 / (v * v.sqrt()),
        _ => v.powf(p),
    }
}

/// Arrays with at least this many entries are processed on all cores.
/// Below it, handing work to threads costs more than it saves.
pub(crate) const PARALLEL_MIN: usize = 1 << 15;

/// `f` applied to every entry, in parallel for large arrays.
fn map(
    x: &ArrayD<Float>,
    f: impl Fn(Float) -> Float + Sync + Send,
) -> ArrayD<Float> {
    if x.len() >= PARALLEL_MIN {
        Zip::from(x).par_map_collect(|&v| f(v))
    } else {
        x.mapv(f)
    }
}

/// Shape of `a op b` under broadcasting, as in NumPy: the shapes are
/// lined up at their last axis, a missing leading axis counts as length 1,
/// and each pair of lengths must match or contain a 1.
fn broadcast_shape(op: &str, a: &[usize], b: &[usize]) -> Vec<usize> {
    let n = a.len().max(b.len());
    let at = |shape: &[usize], i: usize| {
        let offset = n - shape.len();
        if i < offset { 1 } else { shape[i - offset] }
    };
    (0..n)
        .map(|i| match (at(a, i), at(b, i)) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => panic!("{op}: shapes {a:?} and {b:?} cannot be broadcast"),
        })
        .collect()
}

/// Applies an element-wise binary function with broadcasting.
fn zip_broadcast(
    op: &str,
    a: &ArrayD<Float>,
    b: &ArrayD<Float>,
    f: impl Fn(Float, Float) -> Float,
) -> ArrayD<Float> {
    if a.shape() == b.shape() {
        return Zip::from(a).and(b).map_collect(|&a, &b| f(a, b));
    }
    let shape = IxDyn(&broadcast_shape(op, a.shape(), b.shape()));
    let a = a.broadcast(shape.clone()).expect("checked");
    let b = b.broadcast(shape).expect("checked");
    Zip::from(&a).and(&b).map_collect(|&a, &b| f(a, b))
}

/// Matrix product of every matrix in a batch: `a` is `(batch..., n, k)`,
/// `b` is `(batch..., k, m)`, the result `(batch..., n, m)`. The batch
/// axes broadcast like element-wise operations, so one matrix can be
/// multiplied with a whole batch.
fn batched_matmul(
    a: ArrayViewD<'_, Float>,
    b: ArrayViewD<'_, Float>,
) -> ArrayD<Float> {
    let (an, bn) = (a.ndim(), b.ndim());
    assert!(
        an >= 2 && bn >= 2,
        "matmul needs at least 2 axes on both sides, got shapes {:?} and \
         {:?} (write a vector as a 1 x n row)",
        a.shape(),
        b.shape()
    );
    let (n, k) = (a.shape()[an - 2], a.shape()[an - 1]);
    let (k2, m) = (b.shape()[bn - 2], b.shape()[bn - 1]);
    assert_eq!(
        k,
        k2,
        "matmul: shapes {:?} and {:?} do not chain",
        a.shape(),
        b.shape()
    );
    let batch =
        broadcast_shape("matmul", &a.shape()[..an - 2], &b.shape()[..bn - 2]);
    let count: usize = batch.iter().product();
    let full = |tail: [usize; 2]| IxDyn(&[&batch[..], &tail[..]].concat());
    let a = a.broadcast(full([n, k])).expect("checked");
    let b = b.broadcast(full([k, m])).expect("checked");
    let a = a.to_shape((count, n, k)).expect("reshapes");
    let b = b.to_shape((count, k, m)).expect("reshapes");

    let mut out = Array3::zeros((count, n, m));
    let product = |mut out: ndarray::ArrayViewMut2<'_, Float>,
                   a: ndarray::ArrayView2<'_, Float>,
                   b: ndarray::ArrayView2<'_, Float>| {
        ndarray::linalg::general_mat_mul(1.0, &a, &b, 0.0, &mut out);
    };
    let zip = Zip::from(out.outer_iter_mut())
        .and(a.outer_iter())
        .and(b.outer_iter());
    // Many small matrices (attention heads) go to all cores; large ones
    // already use all cores inside the matrix product.
    if count > 1 && n * k * m < 1 << 18 {
        zip.par_for_each(product);
    } else {
        zip.for_each(product);
    }
    out.into_shape_with_order(full([n, m]))
        .expect("same entries")
}

/// Forward computations. Each builds the output value and records the op.
impl Tensor {
    /// Element-wise `self + other`. Shapes broadcast as in NumPy: a
    /// `1 x m` row is added to every row, an `n x 1` column to every
    /// column, a `1 x 1` to everything, and an `m`-long last axis to every
    /// position of a `(batch, time, m)` tensor.
    pub fn add(&self, other: &Tensor) -> Tensor {
        let value =
            zip_broadcast("add", &self.value(), &other.value(), |a, b| a + b);
        Tensor::from_op(value, Op::Add(self.clone(), other.clone()))
    }

    /// Element-wise `self - other`, with broadcasting.
    pub fn sub(&self, other: &Tensor) -> Tensor {
        let value =
            zip_broadcast("sub", &self.value(), &other.value(), |a, b| a - b);
        Tensor::from_op(value, Op::Sub(self.clone(), other.clone()))
    }

    /// Element-wise `self * other`, with broadcasting.
    pub fn mul(&self, other: &Tensor) -> Tensor {
        let value =
            zip_broadcast("mul", &self.value(), &other.value(), |a, b| a * b);
        Tensor::from_op(value, Op::Mul(self.clone(), other.clone()))
    }

    /// Element-wise `self / other`, with broadcasting.
    pub fn div(&self, other: &Tensor) -> Tensor {
        let value =
            zip_broadcast("div", &self.value(), &other.value(), |a, b| a / b);
        Tensor::from_op(value, Op::Div(self.clone(), other.clone()))
    }

    /// `c * self`.
    pub fn scale(&self, c: Float) -> Tensor {
        let value = &*self.value() * c;
        Tensor::from_op(value, Op::Scale(self.clone(), c))
    }

    /// `-self`.
    pub fn neg(&self) -> Tensor {
        self.scale(-1.0)
    }

    /// `self + c` for a constant `c`.
    pub fn add_scalar(&self, c: Float) -> Tensor {
        self.add(&Tensor::scalar(c))
    }

    /// Element-wise `self^p`.
    pub fn powf(&self, p: Float) -> Tensor {
        let value = self.value().mapv(|v| pow(v, p));
        Tensor::from_op(value, Op::Powf(self.clone(), p))
    }

    /// Matrix product.
    ///
    /// - Two matrices: `(n x k) . (k x m) -> (n x m)`.
    /// - More axes on the left, a matrix on the right: `(..., k) . (k x m)
    ///   -> (..., m)`. Every row of every batch entry is multiplied by the
    ///   same matrix, as in a dense layer applied to `(batch, time,
    ///   features)`.
    /// - Otherwise a batch of matrix products over the last two axes:
    ///   `(..., n, k) . (..., k, m) -> (..., n, m)`. The leading (batch)
    ///   axes broadcast, as in [`add`](Self::add).
    ///
    /// # Panics
    ///
    /// Panics if a side has fewer than 2 axes or the shapes do not chain.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let (a, b) = (self.value(), other.value());
        let value = match (a.ndim(), b.ndim()) {
            (2, 2) => {
                let (a, b) = (a.matrix(), b.matrix());
                assert_eq!(
                    a.ncols(),
                    b.nrows(),
                    "matmul: shapes {:?} and {:?} do not chain",
                    a.dim(),
                    b.dim()
                );
                a.dot(&b).into_dyn()
            }
            (n, 2) if n > 2 => {
                let (rows, b2) = (rows_of(&a), b.matrix());
                assert_eq!(
                    rows.ncols(),
                    b2.nrows(),
                    "matmul: shapes {:?} and {:?} do not chain",
                    a.shape(),
                    b.shape()
                );
                unflatten(rows.dot(&b2), a.shape())
            }
            _ => batched_matmul(a.view(), b.view()),
        };
        drop((a, b));
        Tensor::from_op(value, Op::MatMul(self.clone(), other.clone()))
    }

    /// Transpose of a matrix: `(n x m) -> (m x n)`. With more axes, the
    /// last two are swapped (every matrix of a batch is transposed).
    ///
    /// # Panics
    ///
    /// Panics if `self` has fewer than 2 axes.
    pub fn t(&self) -> Tensor {
        let value = swap_last_owned(self.value().view());
        Tensor::from_op(value, Op::Transpose(self.clone()))
    }

    /// Reorders the axes: axis `i` of the result is axis `axes[i]` of
    /// `self`. For example `permute(&[0, 2, 1, 3])` turns `(batch, time,
    /// heads, head_dim)` into `(batch, heads, time, head_dim)`.
    ///
    /// # Panics
    ///
    /// Panics unless `axes` holds every axis of `self` exactly once.
    pub fn permute(&self, axes: &[usize]) -> Tensor {
        let ndim = self.ndim();
        let mut seen = vec![false; ndim];
        assert!(
            axes.len() == ndim
                && axes.iter().all(
                    |&a| a < ndim && !std::mem::replace(&mut seen[a], true)
                ),
            "permute: {axes:?} is not an order of the {ndim} axes"
        );
        let value = self
            .value()
            .view()
            .permuted_axes(axes.to_vec())
            .as_standard_layout()
            .into_owned();
        Tensor::from_op(
            value,
            Op::Permute {
                x: self.clone(),
                axes: axes.to_vec(),
            },
        )
    }

    /// The same entries in the same (row-major) order, with another shape:
    /// `(batch * time) x dim` can become `(batch, time, dim)` and back.
    ///
    /// # Panics
    ///
    /// Panics if `shape` does not have as many entries as `self`.
    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        let value = {
            let x = self.value();
            assert_eq!(
                shape.iter().product::<usize>(),
                x.len(),
                "reshape: {:?} into {shape:?} changes the number of entries",
                x.shape()
            );
            x.to_shape(IxDyn(shape)).expect("checked").into_owned()
        };
        Tensor::from_op(value, Op::Reshape(self.clone()))
    }

    /// Element-wise `e^self`.
    pub fn exp(&self) -> Tensor {
        let value = map(&self.value(), Float::exp);
        Tensor::from_op(value, Op::Exp(self.clone()))
    }

    /// Element-wise natural logarithm.
    pub fn ln(&self) -> Tensor {
        let value = map(&self.value(), Float::ln);
        Tensor::from_op(value, Op::Ln(self.clone()))
    }

    /// Element-wise `max(self, 0)`.
    pub fn relu(&self) -> Tensor {
        let value = map(&self.value(), |v| v.max(0.0));
        Tensor::from_op(value, Op::Relu(self.clone()))
    }

    /// Element-wise logistic function `1 / (1 + e^-x)`.
    pub fn sigmoid(&self) -> Tensor {
        let value = map(&self.value(), |v| 1.0 / (1.0 + (-v).exp()));
        Tensor::from_op(value, Op::Sigmoid(self.clone()))
    }

    /// Element-wise `ln(sigmoid(x))`, computed as
    /// `min(x, 0) - ln(1 + e^-|x|)` so it stays finite for very negative
    /// `x`, where `sigmoid(x)` rounds to 0.
    pub fn log_sigmoid(&self) -> Tensor {
        let value =
            self.value().mapv(|v| v.min(0.0) - (-v.abs()).exp().ln_1p());
        Tensor::from_op(value, Op::LogSigmoid(self.clone()))
    }

    /// Element-wise hyperbolic tangent.
    pub fn tanh(&self) -> Tensor {
        let value = map(&self.value(), Float::tanh);
        Tensor::from_op(value, Op::Tanh(self.clone()))
    }

    /// Element-wise clamp into `[lo, hi]`. The gradient is zero where a
    /// value was cut off.
    pub fn clamp(&self, lo: Float, hi: Float) -> Tensor {
        let value = self.value().mapv(|v| v.clamp(lo, hi));
        Tensor::from_op(value, Op::Clamp(self.clone(), lo, hi))
    }

    /// Sum of all entries, as a 1x1 tensor.
    pub fn sum(&self) -> Tensor {
        let value = ndarray::Array2::from_elem((1, 1), self.value().sum());
        Tensor::from_op(value, Op::Sum(self.clone()))
    }

    /// Mean of all entries, as a 1x1 tensor.
    pub fn mean(&self) -> Tensor {
        let len = self.len();
        self.sum().scale(1.0 / len as Float)
    }

    /// Sum along `axis`, which stays with length 1: `(b, t, d)` summed
    /// along axis 1 is `(b, 1, d)`, and broadcasts against the input.
    ///
    /// # Panics
    ///
    /// Panics if `axis` is out of range.
    pub fn sum_axis(&self, axis: usize) -> Tensor {
        let value = {
            let x = self.value();
            assert!(
                axis < x.ndim(),
                "sum_axis: no axis {axis} in {:?}",
                x.shape()
            );
            x.sum_axis(Axis(axis)).insert_axis(Axis(axis))
        };
        Tensor::from_op(value, Op::SumAxis(self.clone()))
    }

    /// Mean along `axis`, which stays with length 1 (see
    /// [`sum_axis`](Self::sum_axis)).
    pub fn mean_axis(&self, axis: usize) -> Tensor {
        let len = self.shape()[axis];
        self.sum_axis(axis).scale(1.0 / len as Float)
    }

    /// Sum of every row: `(n x m) -> (n x 1)`. With more axes, the sum
    /// along the last one.
    pub fn sum_rows(&self) -> Tensor {
        self.sum_axis(self.ndim() - 1)
    }

    /// Mean of every row: `(n x m) -> (n x 1)`. With more axes, the mean
    /// along the last one.
    pub fn mean_rows(&self) -> Tensor {
        self.mean_axis(self.ndim() - 1)
    }

    /// Sum of every column: `(n x m) -> (1 x m)`. With more axes, the sum
    /// along the first one.
    pub fn sum_cols(&self) -> Tensor {
        self.sum_axis(0)
    }

    /// Softmax of every row: `e^x_i / sum_j e^x_j`. Rows become
    /// probability distributions. With more axes, along the last one.
    pub fn softmax(&self) -> Tensor {
        let value = {
            let x = self.value();
            unflatten(crate::functions::softmax(&rows_of(&x)), x.shape())
        };
        Tensor::from_op(value, Op::Softmax(self.clone()))
    }

    /// Logarithm of the softmax of every row (with more axes, along the
    /// last one), computed without overflow as
    /// `x_i - max - ln(sum_j e^(x_j - max))`. Use it for cross-entropy
    /// instead of `softmax().ln()`, which underflows for confident
    /// predictions.
    pub fn log_softmax(&self) -> Tensor {
        let value = {
            let x = self.value();
            let mut rows = rows_of(&x).into_owned();
            for mut row in rows.rows_mut() {
                let max = row.fold(Float::NEG_INFINITY, |acc, &v| acc.max(v));
                let log_sum = row.mapv(|v| (v - max).exp()).sum().ln();
                row.mapv_inplace(|v| v - max - log_sum);
            }
            unflatten(rows, x.shape())
        };
        Tensor::from_op(value, Op::LogSoftmax(self.clone()))
    }

    /// Looks up rows: row `r` of the result is row `indices[r]` of `self`.
    /// This is an embedding lookup: `self` is a table with one learned
    /// vector per token, and only the rows that were looked up get a
    /// gradient. With more axes, it picks entries along the first axis.
    ///
    /// # Panics
    ///
    /// Panics if an index is out of range.
    pub fn gather_rows(&self, indices: &[usize]) -> Tensor {
        let table = self.value();
        let rows = table.shape().first().copied().unwrap_or(0);
        if let Some(&bad) = indices.iter().find(|&&i| i >= rows) {
            panic!("gather_rows: index {bad} out of range for {rows} rows");
        }
        let value = table.select(Axis(0), indices);
        drop(table);
        Tensor::from_op(
            value,
            Op::GatherRows {
                table: self.clone(),
                indices: indices.to_vec(),
            },
        )
    }

    /// The block `rows x cols` of a matrix.
    ///
    /// # Panics
    ///
    /// Panics if `self` is not a matrix or a range is out of bounds.
    pub fn slice(&self, rows: Range<usize>, cols: Range<usize>) -> Tensor {
        assert_eq!(self.ndim(), 2, "slice: use narrow() for other shapes");
        self.slice_ranges(vec![rows, cols])
    }

    /// The entries `range` along `axis`, everything along the other axes.
    ///
    /// # Panics
    ///
    /// Panics if `axis` or `range` is out of bounds.
    pub fn narrow(&self, axis: usize, range: Range<usize>) -> Tensor {
        let shape = self.shape();
        assert!(axis < shape.len(), "narrow: no axis {axis} in {shape:?}");
        let ranges = shape
            .iter()
            .enumerate()
            .map(|(i, &len)| if i == axis { range.clone() } else { 0..len })
            .collect();
        self.slice_ranges(ranges)
    }

    /// The block cut out by one range per axis.
    fn slice_ranges(&self, ranges: Vec<Range<usize>>) -> Tensor {
        let value = {
            let x = self.value();
            for (axis, (range, &len)) in
                ranges.iter().zip(x.shape()).enumerate()
            {
                assert!(
                    range.start <= range.end && range.end <= len,
                    "slice: {range:?} out of bounds for axis {axis} of \
                     length {len}"
                );
            }
            x.slice_each_axis(|axis| {
                Slice::from(ranges[axis.axis.index()].clone())
            })
            .to_owned()
        };
        Tensor::from_op(
            value,
            Op::Slice {
                input: self.clone(),
                ranges,
            },
        )
    }

    /// Rows `rows` of `self`, all columns. With more axes, entries `rows`
    /// along the first one.
    pub fn slice_rows(&self, rows: Range<usize>) -> Tensor {
        self.narrow(0, rows)
    }

    /// Columns `cols` of a matrix, all rows.
    pub fn slice_cols(&self, cols: Range<usize>) -> Tensor {
        assert_eq!(self.ndim(), 2, "slice_cols: use narrow() for other shapes");
        self.narrow(1, cols)
    }

    /// Joins tensors along `axis`. All other axes must have the same
    /// lengths.
    ///
    /// # Panics
    ///
    /// Panics if `parts` is empty or the shapes do not fit.
    pub fn concat(parts: &[Tensor], axis: usize) -> Tensor {
        let values: Vec<_> = parts.iter().map(|p| p.value()).collect();
        let views: Vec<_> = values.iter().map(|v| v.view()).collect();
        let value = concatenate(Axis(axis), &views).unwrap_or_else(|_| {
            let shapes: Vec<_> = views.iter().map(|v| v.shape()).collect();
            panic!("concat along axis {axis}: shapes {shapes:?} do not fit")
        });
        drop(views);
        drop(values);
        Tensor::from_op(
            value,
            Op::Concat {
                parts: parts.to_vec(),
                axis,
            },
        )
    }

    /// Stacks tensors with the same number of columns on top of each other
    /// ([`concat`](Self::concat) along axis 0).
    ///
    /// # Panics
    ///
    /// Panics if `parts` is empty or the column counts differ.
    pub fn concat_rows(parts: &[Tensor]) -> Tensor {
        Self::concat(parts, 0)
    }

    /// Puts tensors with the same number of rows side by side
    /// ([`concat`](Self::concat) along axis 1).
    ///
    /// # Panics
    ///
    /// Panics if `parts` is empty or the row counts differ.
    pub fn concat_cols(parts: &[Tensor]) -> Tensor {
        Self::concat(parts, 1)
    }

    /// Mean cross-entropy of `self` as logits (one row per sample) against
    /// class indices: `mean_i -ln softmax(row_i)[targets[i]]`. A 1x1
    /// tensor. With more axes, the classes are the last axis and every
    /// other axis counts more samples, in row-major order: logits of shape
    /// `(batch, time, vocab)` take `batch * time` targets.
    ///
    /// The same as `log_softmax`, picking the target entries and averaging,
    /// but in one step with the simple gradient `(softmax - one_hot) / n`.
    ///
    /// # Panics
    ///
    /// Panics if there is not one target per row or a target is out of
    /// range.
    pub fn cross_entropy(&self, targets: &[usize]) -> Tensor {
        let guard = self.value();
        let logits = rows_of(&guard);
        assert_eq!(targets.len(), logits.nrows(), "one target per row");
        let cols = logits.ncols();
        assert!(
            targets.iter().all(|&t| t < cols),
            "target out of range for {cols} classes"
        );
        // -ln softmax(row)[target] = ln(sum e^row) - row[target], with the
        // maximum subtracted first so `exp` cannot overflow. Rows run on
        // all cores.
        let row_loss = |i: usize| {
            let row = logits.row(i);
            let max = row.fold(Float::NEG_INFINITY, |acc, &v| acc.max(v));
            let sum: Float = row.iter().map(|&v| (v - max).exp()).sum();
            sum.ln() + max - row[targets[i]]
        };
        let total: Float = if logits.len() >= PARALLEL_MIN {
            (0..targets.len()).into_par_iter().map(row_loss).sum()
        } else {
            (0..targets.len()).map(row_loss).sum()
        };
        let value =
            ndarray::Array2::from_elem((1, 1), total / targets.len() as Float);
        drop(logits);
        drop(guard);
        Tensor::from_op(
            value,
            Op::CrossEntropy {
                logits: self.clone(),
                targets: targets.to_vec(),
            },
        )
    }
}
