//! Convolution and max pooling on images and sequences, as single graph
//! nodes with hand-written backward rules (like the fused layers in
//! `fused.rs`).
//!
//! Images are 4-D tensors in the layout `(batch, height, width, channels)`
//! ("NHWC", as in TensorFlow): the last axis holds the features, as for
//! every other operation in nn. Sequences are 3-D, `(batch, length,
//! channels)`, and run through the same code as images of height 1.
//! Kernels are `(kernel_h, kernel_w, in_channels, out_channels)`: like
//! the weights of a dense layer, inputs first, outputs last.
//!
//! # Convolution as one matrix product ("im2col")
//!
//! A convolution slides a small kernel over the image and takes a dot
//! product at every position. Written out directly that is six nested
//! loops. The standard trick is to copy the image patch under every
//! output position into a row of a matrix, `cols`: one row per (sample,
//! output row, output column), one column per (kernel row, kernel column,
//! input channel). The whole convolution is then one matrix product,
//!
//! ```text
//! out = cols · W + b      W: (kh * kw * in_channels) x out_channels
//! ```
//!
//! which runs on the fast matrix code (and Apple Accelerate with the
//! `accelerate` feature). Its rows are the output positions in order and
//! its columns the output channels, so it already is the
//! `(batch, out_h, out_w, out_channels)` result. The backward rules are
//! those of a dense layer: `dW = colsᵀ · dout`, `db = column sums of
//! dout`, `dcols = dout · Wᵀ`, and `dcols` is added back into the image
//! positions each patch came from ("col2im"). Patches overlap, so one
//! pixel receives gradient from every patch that contained it.

use ndarray::{Array2, ArrayD, Axis, IxDyn};
use rayon::prelude::*;

use super::Tensor;
use super::ops::{InputGrad, Op};
use crate::Float;

/// Geometry of a convolution or pooling window, shared by forward and
/// backward. Pairs are `(vertical, horizontal)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Window {
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    /// `(height, width, channels)` of one input image.
    pub input: (usize, usize, usize),
    /// `(height, width)` of one output map.
    pub output: (usize, usize),
}

impl Window {
    fn new(
        input: (usize, usize, usize),
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> Self {
        assert!(stride.0 > 0 && stride.1 > 0, "stride must be at least 1");
        let (h, w, _) = input;
        let (kh, kw) = kernel;
        let (ph, pw) = padding;
        assert!(
            kh > 0 && kw > 0 && h + 2 * ph >= kh && w + 2 * pw >= kw,
            "kernel {kernel:?} does not fit the padded input {h}x{w} \
             (padding {padding:?})"
        );
        let output = (
            (h + 2 * ph - kh) / stride.0 + 1,
            (w + 2 * pw - kw) / stride.1 + 1,
        );
        Self {
            kernel,
            stride,
            padding,
            input,
            output,
        }
    }

    /// The input pixel `(iy, ix)` under kernel offset `(ky, kx)` at output
    /// position `(oy, ox)`, or `None` in the zero padding.
    fn source(
        &self,
        (oy, ox): (usize, usize),
        (ky, kx): (usize, usize),
    ) -> Option<(usize, usize)> {
        let iy = (oy * self.stride.0 + ky).checked_sub(self.padding.0)?;
        let ix = (ox * self.stride.1 + kx).checked_sub(self.padding.1)?;
        (iy < self.input.0 && ix < self.input.1).then_some((iy, ix))
    }

    /// Entries of one patch: `kh * kw * channels`.
    fn patch_len(&self) -> usize {
        self.kernel.0 * self.kernel.1 * self.input.2
    }
}

/// `(batch, height, width, channels)` of a 4-D shape.
fn dims4(op: &str, shape: &[usize]) -> (usize, usize, usize, usize) {
    match *shape {
        [n, h, w, c] => (n, h, w, c),
        _ => panic!(
            "{op} needs a (batch, height, width, channels) tensor, got \
             shape {shape:?}"
        ),
    }
}

/// `(batch, length, channels)` of a 3-D shape.
fn dims3(op: &str, shape: &[usize]) -> (usize, usize, usize) {
    match *shape {
        [n, len, c] => (n, len, c),
        _ => panic!(
            "{op} needs a (batch, length, channels) tensor, got shape \
             {shape:?}"
        ),
    }
}

/// Copies the patch under every output position of `x` into a row: the
/// result has one row per (sample, output row, output column) and one
/// column per (kernel row, kernel column, channel). Padding is zero.
fn im2col(x: &[Float], n: usize, win: &Window) -> Array2<Float> {
    let (h, w, c) = win.input;
    let (kh, kw) = win.kernel;
    let (oh, ow) = win.output;
    let patch = win.patch_len();
    let mut cols = Array2::zeros((n * oh * ow, patch));

    // Every sample fills its own block of rows.
    cols.as_slice_mut()
        .expect("new arrays are contiguous")
        .par_chunks_mut(oh * ow * patch)
        .enumerate()
        .for_each(|(b, rows)| {
            let image = &x[b * h * w * c..][..h * w * c];
            for (position, row) in rows.chunks_mut(patch).enumerate() {
                let out = (position / ow, position % ow);
                for ky in 0..kh {
                    for kx in 0..kw {
                        if let Some((iy, ix)) = win.source(out, (ky, kx)) {
                            row[(ky * kw + kx) * c..][..c].copy_from_slice(
                                &image[(iy * w + ix) * c..][..c],
                            );
                        }
                    }
                }
            }
        });
    cols
}

/// The reverse of [`im2col`]: adds every entry of `cols` back to the input
/// position it was copied from. Returns `(n, height, width, channels)`.
fn col2im(cols: &Array2<Float>, n: usize, win: &Window) -> ArrayD<Float> {
    let (h, w, c) = win.input;
    let (kh, kw) = win.kernel;
    let (oh, ow) = win.output;
    let patch = win.patch_len();
    let cols = cols.as_standard_layout();
    let cols = cols.as_slice().expect("standard layout");
    let mut dx = ArrayD::zeros(IxDyn(&[n, h, w, c]));

    // Every sample only receives from its own rows, so samples are
    // filled in parallel without conflicts.
    dx.as_slice_mut()
        .expect("new arrays are contiguous")
        .par_chunks_mut(h * w * c)
        .zip(cols.par_chunks(oh * ow * patch))
        .for_each(|(image, rows)| {
            for (position, row) in rows.chunks(patch).enumerate() {
                let out = (position / ow, position % ow);
                for ky in 0..kh {
                    for kx in 0..kw {
                        if let Some((iy, ix)) = win.source(out, (ky, kx)) {
                            let target = &mut image[(iy * w + ix) * c..][..c];
                            let source = &row[(ky * kw + kx) * c..][..c];
                            for (t, &s) in target.iter_mut().zip(source) {
                                *t += s;
                            }
                        }
                    }
                }
            }
        });
    dx
}

impl Tensor {
    /// 2-D convolution (strictly, cross-correlation, as in every deep
    /// learning library).
    ///
    /// - `self`: `(batch, height, width, in_channels)`
    /// - `weights`: `(kernel_h, kernel_w, in_channels, out_channels)`
    /// - `bias`: `(out_channels)`
    /// - result: `(batch, out_h, out_w, out_channels)` with
    ///   `out_h = (height + 2 * padding - kernel_h) / stride + 1`, and the
    ///   same for the width.
    ///
    /// The input is surrounded by `padding` rows and columns of zeros, so
    /// a 5x5 kernel with padding 2 and stride 1 keeps the image size.
    ///
    /// # Panics
    ///
    /// Panics if the shapes do not fit together.
    pub fn conv2d(
        &self,
        weights: &Tensor,
        bias: &Tensor,
        stride: usize,
        padding: usize,
    ) -> Tensor {
        self.convolve(weights, bias, (stride, stride), (padding, padding))
    }

    /// 1-D convolution along a sequence: the kernel slides over time
    /// instead of over an image.
    ///
    /// - `self`: `(batch, length, in_channels)`
    /// - `weights`: `(kernel, in_channels, out_channels)`
    /// - `bias`: `(out_channels)`
    /// - result: `(batch, out_length, out_channels)` with
    ///   `out_length = (length + 2 * padding - kernel) / stride + 1`.
    ///
    /// It is a 2-D convolution on images of height 1 with kernels of
    /// height 1, and runs as one: the reshapes around it cost a copy each
    /// and pass the gradient straight through.
    ///
    /// # Panics
    ///
    /// Panics if the shapes do not fit together.
    pub fn conv1d(
        &self,
        weights: &Tensor,
        bias: &Tensor,
        stride: usize,
        padding: usize,
    ) -> Tensor {
        let (n, len, c) = dims3("conv1d", &self.shape());
        let (k, c_in, c_out) = dims3("conv1d weights", &weights.shape());
        let y = self.reshape(&[n, 1, len, c]).convolve(
            &weights.reshape(&[1, k, c_in, c_out]),
            bias,
            (1, stride),
            (0, padding),
        );
        let out_len = y.shape()[2];
        y.reshape(&[n, out_len, c_out])
    }

    /// The convolution behind [`Self::conv2d`] and [`Self::conv1d`], with
    /// `(vertical, horizontal)` stride and padding.
    fn convolve(
        &self,
        weights: &Tensor,
        bias: &Tensor,
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> Tensor {
        let (xv, wv, bv) = (self.value(), weights.value(), bias.value());
        let (n, h, w, c) = dims4("conv2d", xv.shape());
        let (kh, kw, c_in, c_out) = dims4("conv2d weights", wv.shape());
        assert_eq!(
            c, c_in,
            "convolution: input has {c} channels, weights expect {c_in}"
        );
        assert_eq!(
            bv.shape(),
            [c_out],
            "convolution: bias must be (out_channels)"
        );
        let win = Window::new((h, w, c), (kh, kw), stride, padding);
        let (oh, ow) = win.output;

        let x = xv.as_standard_layout();
        let cols = im2col(x.as_slice().expect("standard layout"), n, &win);
        drop(x);
        let w2 = wv.to_shape((win.patch_len(), c_out)).expect("reshape");
        // One matrix product for the whole batch: (n * positions, c_out),
        // already in the output layout.
        let mut product = cols.dot(&w2);
        let bias_row = bv.to_shape(c_out).expect("bias is a vector");
        product += &bias_row;
        drop((xv, wv, bv));
        let value = product
            .into_shape_with_order(IxDyn(&[n, oh, ow, c_out]))
            .expect("same entries");

        Tensor::from_op(
            value,
            Op::Conv2d {
                x: self.clone(),
                w: weights.clone(),
                b: bias.clone(),
                win,
                // Only the weight gradient needs the patches.
                cols: weights.requires_grad().then_some(cols),
            },
        )
    }

    /// Max pooling: every `size x size` window (moved by `size`, so windows
    /// do not overlap) is replaced by its largest entry, per channel.
    /// Halves height and width for `size = 2`; leftover rows or columns at
    /// the edge are dropped.
    ///
    /// `self` and the result are `(batch, height, width, channels)`.
    ///
    /// # Panics
    ///
    /// Panics if `self` does not have 4 axes or is smaller than the window.
    pub fn max_pool2d(&self, size: usize) -> Tensor {
        self.max_pool((size, size))
    }

    /// Max pooling along a sequence: every `size` consecutive steps (not
    /// overlapping) become their largest entry, per channel. A leftover
    /// at the end is dropped.
    ///
    /// `self` and the result are `(batch, length, channels)`.
    ///
    /// # Panics
    ///
    /// Panics if `self` does not have 3 axes or is shorter than `size`.
    pub fn max_pool1d(&self, size: usize) -> Tensor {
        let (n, len, c) = dims3("max_pool1d", &self.shape());
        let y = self.reshape(&[n, 1, len, c]).max_pool((1, size));
        let out_len = y.shape()[2];
        y.reshape(&[n, out_len, c])
    }

    /// Max pooling with a `(height, width)` window that moves by its own
    /// size.
    fn max_pool(&self, (sh, sw): (usize, usize)) -> Tensor {
        let xv = self.value();
        let (n, h, w, c) = dims4("max_pool2d", xv.shape());
        let win = Window::new((h, w, c), (sh, sw), (sh, sw), (0, 0));
        let (oh, ow) = win.output;
        let x = xv.as_standard_layout();
        let x = x.as_slice().expect("standard layout");

        let per_sample = oh * ow * c;
        let mut value = vec![0.0; n * per_sample];
        // Position of the winner inside its input sample, for backward.
        let mut argmax = vec![0u32; n * per_sample];
        value
            .par_chunks_mut(per_sample)
            .zip(argmax.par_chunks_mut(per_sample))
            .zip(x.par_chunks(h * w * c))
            .for_each(|((out, arg), image)| {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let at = (oy * ow + ox) * c;
                        let (out, arg) =
                            (&mut out[at..][..c], &mut arg[at..][..c]);
                        out.fill(Float::NEG_INFINITY);
                        for ky in 0..sh {
                            for kx in 0..sw {
                                let from =
                                    ((oy * sh + ky) * w + ox * sw + kx) * c;
                                for ci in 0..c {
                                    let v = image[from + ci];
                                    if v > out[ci] {
                                        out[ci] = v;
                                        arg[ci] = (from + ci) as u32;
                                    }
                                }
                            }
                        }
                    }
                }
            });
        drop(xv);

        let value = ArrayD::from_shape_vec(IxDyn(&[n, oh, ow, c]), value)
            .expect("same entries");
        Tensor::from_op(
            value,
            Op::MaxPool2d {
                x: self.clone(),
                argmax,
            },
        )
    }
}

/// Backward rule of [`Tensor::conv2d`].
pub(super) fn conv2d_backward(
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    win: &Window,
    cols: Option<&Array2<Float>>,
    grad: &ArrayD<Float>,
) -> Vec<InputGrad> {
    let (n, oh, ow, c_out) = dims4("conv2d grad", grad.shape());
    // The gradient in the layout of the forward product:
    // (n * positions, c_out).
    let g = grad
        .to_shape((n * oh * ow, c_out))
        .expect("same entries")
        .into_owned();

    let mut grads = Vec::new();
    if w.requires_grad() {
        let cols = cols.expect("patches kept for the weight gradient");
        let dw = transposed_product(cols, &g);
        grads.push(InputGrad::full(
            w,
            dw.into_shape_with_order(IxDyn(&w.shape()))
                .expect("same entries"),
        ));
    }
    if b.requires_grad() {
        grads.push(InputGrad::full(b, g.sum_axis(Axis(0)).into_dyn()));
    }
    if x.requires_grad() {
        let wv = w.value();
        let w2 = wv.to_shape((win.patch_len(), c_out)).expect("contiguous");
        let dcols = g.dot(&w2.t());
        grads.push(InputGrad::full(x, col2im(&dcols, n, win)));
    }
    grads
}

/// `aᵀ · b` for two matrices with the same (long) number of rows.
///
/// For the first layer the result is tiny (e.g. 25 x 32) but the shared
/// axis is long (batch x positions, e.g. 100,000), and the matrix code
/// then runs on one core. Splitting the shared axis into one piece per
/// core and adding the partial products uses them all.
fn transposed_product(a: &Array2<Float>, b: &Array2<Float>) -> Array2<Float> {
    let (rows, cols, shared) = (a.ncols(), b.ncols(), a.nrows());
    let pieces = rayon::current_num_threads();
    if rows * cols > 1 << 14 || pieces < 2 || shared < 1 << 14 {
        return a.t().dot(b);
    }
    let piece = shared.div_ceil(pieces);
    (0..pieces)
        .into_par_iter()
        .map(|i| {
            let range =
                ndarray::s![i * piece..((i + 1) * piece).min(shared), ..];
            a.slice(range).t().dot(&b.slice(range))
        })
        .reduce(|| Array2::zeros((rows, cols)), |sum, part| sum + part)
}

/// Backward rule of [`Tensor::max_pool2d`]: only the winner of each window
/// moved the output, so it gets the whole gradient and the rest get 0.
pub(super) fn max_pool2d_backward(
    x: &Tensor,
    argmax: &[u32],
    grad: &ArrayD<Float>,
) -> Vec<InputGrad> {
    if !x.requires_grad() {
        return Vec::new();
    }
    let shape = x.shape();
    let n = shape[0];
    let mut dx = ArrayD::<Float>::zeros(IxDyn(&shape));
    let per_sample_in = dx.len() / n.max(1);
    let per_sample_out = grad.len() / n.max(1);
    let g = grad.as_standard_layout();
    let g = g.as_slice().expect("standard layout");

    dx.as_slice_mut()
        .expect("contiguous")
        .par_chunks_mut(per_sample_in.max(1))
        .zip(g.par_chunks(per_sample_out.max(1)))
        .zip(argmax.par_chunks(per_sample_out.max(1)))
        .for_each(|((image, g), arg)| {
            for (&g, &at) in g.iter().zip(arg) {
                image[at as usize] += g;
            }
        });
    vec![InputGrad::full(x, dx)]
}
