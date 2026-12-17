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

use ndarray::{Array2, Axis, Zip, concatenate, s};
use rayon::prelude::*;

use super::{Tensor, fused};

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
    Transpose(Tensor),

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
    SumRows(Tensor),
    SumCols(Tensor),

    // Row-wise normalizations.
    Softmax(Tensor),
    LogSoftmax(Tensor),

    // Indexing.
    GatherRows {
        table: Tensor,
        indices: Vec<usize>,
    },
    Slice {
        input: Tensor,
        rows: Range<usize>,
        cols: Range<usize>,
    },
    ConcatRows(Vec<Tensor>),
    ConcatCols(Vec<Tensor>),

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
        /// The rows after normalization, before `gamma` and `beta`.
        normalized: Array2<Float>,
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
        weights: Vec<Array2<Float>>,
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
            Self::Exp(..) => "exp",
            Self::Ln(..) => "ln",
            Self::Relu(..) => "relu",
            Self::Sigmoid(..) => "sigmoid",
            Self::LogSigmoid(..) => "log_sigmoid",
            Self::Tanh(..) => "tanh",
            Self::Clamp(..) => "clamp",
            Self::Sum(..) => "sum",
            Self::SumRows(..) => "sum_rows",
            Self::SumCols(..) => "sum_cols",
            Self::Softmax(..) => "softmax",
            Self::LogSoftmax(..) => "log_softmax",
            Self::GatherRows { .. } => "gather_rows",
            Self::Slice { .. } => "slice",
            Self::ConcatRows(..) => "concat_rows",
            Self::ConcatCols(..) => "concat_cols",
            Self::CrossEntropy { .. } => "cross_entropy",
            Self::Linear { .. } => "linear",
            Self::LayerNorm { .. } => "layer_norm",
            Self::Attention { .. } => "attention",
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
            | Self::Exp(x)
            | Self::Ln(x)
            | Self::Relu(x)
            | Self::Sigmoid(x)
            | Self::LogSigmoid(x)
            | Self::Tanh(x)
            | Self::Clamp(x, ..)
            | Self::Sum(x)
            | Self::SumRows(x)
            | Self::SumCols(x)
            | Self::Softmax(x)
            | Self::LogSoftmax(x) => vec![x],
            Self::GatherRows { table, .. } => vec![table],
            Self::Slice { input, .. } => vec![input],
            Self::ConcatRows(parts) | Self::ConcatCols(parts) => {
                parts.iter().collect()
            }
            Self::CrossEntropy { logits, .. } => vec![logits],
            Self::Linear { x, w, b } => vec![x, w, b],
            Self::LayerNorm { x, gamma, beta, .. } => vec![x, gamma, beta],
            Self::Attention { q, k, v, .. } => vec![q, k, v],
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
        grad: &Array2<Float>,
        y: &Array2<Float>,
    ) -> Vec<InputGrad> {
        // A slice passes its gradient back to the region it came from; the
        // rest of the input did not affect the output. Instead of building
        // a mostly-zero array the size of the input (expensive when
        // attention slices every head out of a large matrix), it returns
        // only the region, which is added in place.
        if let Self::Slice { input, rows, cols } = self {
            if !input.requires_grad() {
                return Vec::new();
            }
            return vec![InputGrad {
                input: input.clone(),
                grad: grad.clone(),
                region: Some((rows.clone(), cols.clone())),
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
                    q, k, v, lengths, *n_heads, weights, grad,
                );
            }
            _ => {}
        }

        let mut grads = Vec::new();
        // Only spend work on inputs that need a gradient.
        let mut push = |x: &'_ Tensor, g: &dyn Fn() -> Array2<Float>| {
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
                push(a, &|| unbroadcast(grad.clone(), a.shape()));
                push(b, &|| unbroadcast(grad.clone(), b.shape()));
            }
            // y = a - b: dy/da = 1, dy/db = -1.
            Self::Sub(a, b) => {
                push(a, &|| unbroadcast(grad.clone(), a.shape()));
                push(b, &|| unbroadcast(-grad, b.shape()));
            }
            // y = a * b: dy/da = b, dy/db = a.
            Self::Mul(a, b) => {
                push(a, &|| unbroadcast(grad * &*b.value(), a.shape()));
                push(b, &|| unbroadcast(grad * &*a.value(), b.shape()));
            }
            // y = a / b: dy/da = 1/b, dy/db = -a/b^2 = -y/b.
            Self::Div(a, b) => {
                push(a, &|| unbroadcast(grad / &*b.value(), a.shape()));
                push(b, &|| unbroadcast(-(grad * y) / &*b.value(), b.shape()));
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
            Self::MatMul(a, b) => {
                push(a, &|| grad.dot(&b.value().t()));
                push(b, &|| a.value().t().dot(grad));
            }
            // Transposing just moves entries around; move the gradient back.
            Self::Transpose(x) => push(x, &|| grad.t().to_owned()),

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

            // y = sum of all x_ij: every entry contributes with slope 1.
            Self::Sum(x) => {
                push(x, &|| Array2::from_elem(x.shape(), grad[(0, 0)]))
            }
            // y_i = sum_j x_ij: every entry of row i gets grad_i.
            Self::SumRows(x) => push(x, &|| {
                grad.broadcast(x.shape()).expect("column").to_owned()
            }),
            // y_j = sum_i x_ij: every entry of column j gets grad_j.
            Self::SumCols(x) => {
                push(x, &|| grad.broadcast(x.shape()).expect("row").to_owned())
            }

            // Per row, y = softmax(x) has Jacobian dy_i/dx_j = y_i (δ_ij -
            // y_j). Multiplying the incoming gradient g by it gives
            // dL/dx = y * (g - sum(g * y)), without building the matrix.
            Self::Softmax(x) => push(x, &|| {
                let dot = (grad * y).sum_axis(Axis(1)).insert_axis(Axis(1));
                y * &(grad - &dot)
            }),
            // Per row, y = x - ln(sum e^x) has dy_i/dx_j = δ_ij - softmax_j,
            // so dL/dx = g - softmax(x) * sum(g).
            Self::LogSoftmax(x) => push(x, &|| {
                let softmax = y.mapv(Float::exp);
                let total = grad.sum_axis(Axis(1)).insert_axis(Axis(1));
                grad - &(softmax * &total)
            }),

            // Row r of y is row indices[r] of the table. Every lookup passes
            // its gradient row back to the row it came from; a table row
            // looked up twice gets both added.
            Self::GatherRows { table, indices } => push(table, &|| {
                let mut g = Array2::zeros(table.shape());
                for (row, &index) in grad.rows().into_iter().zip(indices) {
                    let mut target = g.row_mut(index);
                    target += &row;
                }
                g
            }),

            // Handled before the match.
            Self::Slice { .. }
            | Self::Linear { .. }
            | Self::LayerNorm { .. }
            | Self::Attention { .. } => unreachable!(),
            // Concatenation is the reverse: cut the gradient into the pieces
            // that came from each part.
            Self::ConcatRows(parts) => {
                let mut start = 0;
                for part in parts {
                    let rows = part.shape().0;
                    let end = start + rows;
                    push(part, &|| grad.slice(s![start..end, ..]).to_owned());
                    start = end;
                }
            }
            Self::ConcatCols(parts) => {
                let mut start = 0;
                for part in parts {
                    let cols = part.shape().1;
                    let end = start + cols;
                    push(part, &|| grad.slice(s![.., start..end]).to_owned());
                    start = end;
                }
            }

            // loss = mean over rows of -log_softmax(logits)[target]. The
            // famous result: d loss / d logits = (softmax - one_hot) / n.
            // The probabilities are recomputed from the logits.
            Self::CrossEntropy { logits, targets } => push(logits, &|| {
                let n = targets.len() as Float;
                let mut g = crate::functions::softmax(&logits.value());
                for (mut row, &target) in g.rows_mut().into_iter().zip(targets)
                {
                    row[target] -= 1.0;
                }
                g * (grad[(0, 0)] / n)
            }),
        }

        grads
    }
}

/// The gradient for one input of an op.
pub(crate) struct InputGrad {
    pub input: Tensor,
    pub grad: Array2<Float>,
    /// `None`: `grad` has the input's shape. `Some((rows, cols))`: `grad`
    /// covers only that block of the input, the rest is zero.
    pub region: Option<(Range<usize>, Range<usize>)>,
}

impl InputGrad {
    /// A gradient for the whole of `input`.
    pub(super) fn full(input: &Tensor, grad: Array2<Float>) -> Self {
        Self {
            input: input.clone(),
            grad,
            region: None,
        }
    }
}

/// Sums `grad` down to `shape`, undoing a broadcast.
///
/// If a `1 x m` bias was added to an `n x m` batch, the forward pass used
/// the same bias for every row. Each copy passes its gradient back, so the
/// bias gets the sum over the rows.
fn unbroadcast(
    mut grad: Array2<Float>,
    shape: (usize, usize),
) -> Array2<Float> {
    if shape.0 == 1 && grad.nrows() != 1 {
        grad = grad.sum_axis(Axis(0)).insert_axis(Axis(0));
    }
    if shape.1 == 1 && grad.ncols() != 1 {
        grad = grad.sum_axis(Axis(1)).insert_axis(Axis(1));
    }
    grad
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
    x: &Array2<Float>,
    f: impl Fn(Float) -> Float + Sync + Send,
) -> Array2<Float> {
    if x.len() >= PARALLEL_MIN {
        Zip::from(x).par_map_collect(|&v| f(v))
    } else {
        x.mapv(f)
    }
}

/// Shape of `a op b` under broadcasting: each dimension must match or be 1
/// in one of the two.
fn broadcast_shape(
    op: &str,
    a: (usize, usize),
    b: (usize, usize),
) -> (usize, usize) {
    let dim = |x: usize, y: usize| match (x, y) {
        _ if x == y => x,
        (1, y) => y,
        (x, 1) => x,
        _ => panic!("{op}: shapes {a:?} and {b:?} cannot be broadcast"),
    };
    (dim(a.0, b.0), dim(a.1, b.1))
}

/// Applies an element-wise binary function with broadcasting.
fn zip_broadcast(
    op: &str,
    a: &Array2<Float>,
    b: &Array2<Float>,
    f: impl Fn(Float, Float) -> Float,
) -> Array2<Float> {
    let shape = broadcast_shape(op, a.dim(), b.dim());
    let a = a.broadcast(shape).expect("checked");
    let b = b.broadcast(shape).expect("checked");
    Zip::from(&a).and(&b).map_collect(|&a, &b| f(a, b))
}

/// Forward computations. Each builds the output value and records the op.
impl Tensor {
    /// Element-wise `self + other`. Shapes broadcast: a `1 x m` row is
    /// added to every row, an `n x 1` column to every column, a `1 x 1` to
    /// everything.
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

    /// Matrix product: `(n x k) . (k x m) -> (n x m)`.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let (a, b) = (self.value(), other.value());
        assert_eq!(
            a.ncols(),
            b.nrows(),
            "matmul: shapes {:?} and {:?} do not chain",
            a.dim(),
            b.dim()
        );
        let value = a.dot(&*b);
        drop((a, b));
        Tensor::from_op(value, Op::MatMul(self.clone(), other.clone()))
    }

    /// Transpose: `(n x m) -> (m x n)`.
    pub fn t(&self) -> Tensor {
        let value = self.value().t().to_owned();
        Tensor::from_op(value, Op::Transpose(self.clone()))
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
        let value = Array2::from_elem((1, 1), self.value().sum());
        Tensor::from_op(value, Op::Sum(self.clone()))
    }

    /// Mean of all entries, as a 1x1 tensor.
    pub fn mean(&self) -> Tensor {
        let (rows, cols) = self.shape();
        self.sum().scale(1.0 / (rows * cols) as Float)
    }

    /// Sum of every row: `(n x m) -> (n x 1)`.
    pub fn sum_rows(&self) -> Tensor {
        let value = self.value().sum_axis(Axis(1)).insert_axis(Axis(1));
        Tensor::from_op(value, Op::SumRows(self.clone()))
    }

    /// Mean of every row: `(n x m) -> (n x 1)`.
    pub fn mean_rows(&self) -> Tensor {
        self.sum_rows().scale(1.0 / self.shape().1 as Float)
    }

    /// Sum of every column: `(n x m) -> (1 x m)`.
    pub fn sum_cols(&self) -> Tensor {
        let value = self.value().sum_axis(Axis(0)).insert_axis(Axis(0));
        Tensor::from_op(value, Op::SumCols(self.clone()))
    }

    /// Softmax of every row: `e^x_i / sum_j e^x_j`. Rows become
    /// probability distributions.
    pub fn softmax(&self) -> Tensor {
        let value = crate::functions::softmax(&self.value());
        Tensor::from_op(value, Op::Softmax(self.clone()))
    }

    /// Logarithm of the softmax of every row, computed without overflow as
    /// `x_i - max - ln(sum_j e^(x_j - max))`. Use it for cross-entropy
    /// instead of `softmax().ln()`, which underflows for confident
    /// predictions.
    pub fn log_softmax(&self) -> Tensor {
        let mut value = self.value().clone();
        for mut row in value.rows_mut() {
            let max = row.fold(Float::NEG_INFINITY, |acc, &v| acc.max(v));
            let log_sum = row.mapv(|v| (v - max).exp()).sum().ln();
            row.mapv_inplace(|v| v - max - log_sum);
        }
        Tensor::from_op(value, Op::LogSoftmax(self.clone()))
    }

    /// Looks up rows: row `r` of the result is row `indices[r]` of `self`.
    /// This is an embedding lookup: `self` is a table with one learned
    /// vector per token, and only the rows that were looked up get a
    /// gradient.
    ///
    /// # Panics
    ///
    /// Panics if an index is out of range.
    pub fn gather_rows(&self, indices: &[usize]) -> Tensor {
        let table = self.value();
        let rows = table.nrows();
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

    /// The block `rows x cols` of `self`.
    ///
    /// # Panics
    ///
    /// Panics if a range is out of bounds.
    pub fn slice(&self, rows: Range<usize>, cols: Range<usize>) -> Tensor {
        let value = self
            .value()
            .slice(s![rows.clone(), cols.clone()])
            .to_owned();
        Tensor::from_op(
            value,
            Op::Slice {
                input: self.clone(),
                rows,
                cols,
            },
        )
    }

    /// Rows `rows` of `self`, all columns.
    pub fn slice_rows(&self, rows: Range<usize>) -> Tensor {
        self.slice(rows, 0..self.shape().1)
    }

    /// Columns `cols` of `self`, all rows.
    pub fn slice_cols(&self, cols: Range<usize>) -> Tensor {
        self.slice(0..self.shape().0, cols)
    }

    /// Stacks tensors with the same number of columns on top of each other.
    ///
    /// # Panics
    ///
    /// Panics if `parts` is empty or the column counts differ.
    pub fn concat_rows(parts: &[Tensor]) -> Tensor {
        let values: Vec<_> = parts.iter().map(|p| p.value()).collect();
        let views: Vec<_> = values.iter().map(|v| v.view()).collect();
        let value = concatenate(Axis(0), &views)
            .expect("concat_rows: parts need the same number of columns");
        drop(views);
        drop(values);
        Tensor::from_op(value, Op::ConcatRows(parts.to_vec()))
    }

    /// Puts tensors with the same number of rows side by side.
    ///
    /// # Panics
    ///
    /// Panics if `parts` is empty or the row counts differ.
    pub fn concat_cols(parts: &[Tensor]) -> Tensor {
        let values: Vec<_> = parts.iter().map(|p| p.value()).collect();
        let views: Vec<_> = values.iter().map(|v| v.view()).collect();
        let value = concatenate(Axis(1), &views)
            .expect("concat_cols: parts need the same number of rows");
        drop(views);
        drop(values);
        Tensor::from_op(value, Op::ConcatCols(parts.to_vec()))
    }

    /// Mean cross-entropy of `self` as logits (one row per sample) against
    /// class indices: `mean_i -ln softmax(row_i)[targets[i]]`. A 1x1
    /// tensor.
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
        let logits: &Array2<Float> = &guard;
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
        let value = Array2::from_elem((1, 1), total / targets.len() as Float);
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
