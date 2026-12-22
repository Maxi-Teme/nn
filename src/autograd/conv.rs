//! Convolution and max pooling on images and sequences, as single graph
//! nodes with hand-written backward rules (like the fused layers in
//! `fused.rs`).
//!
//! Images are 4-D tensors in the layout `(batch, channels, height, width)`
//! ("NCHW", as in PyTorch). Sequences are 3-D, `(batch, channels,
//! length)`, and run through the same code as images of height 1.
//!
//! # Convolution as one matrix product ("im2col")
//!
//! A convolution slides a small kernel over the image and takes a dot
//! product at every position. Written out directly that is six nested
//! loops. The standard trick is to copy every image patch the kernel sees
//! into a column of a matrix, `cols`, with one row per (input channel,
//! kernel row, kernel column) and one column per (sample, output
//! position). The whole convolution is then one matrix product,
//!
//! ```text
//! out = W · cols + b      W: out_channels x (in_channels * kh * kw)
//! ```
//!
//! which runs on the fast matrix code (and Apple Accelerate with the
//! `accelerate` feature). The backward rules are those of a dense layer:
//! `dW = dout · colsᵀ`, `db = row sums of dout`, `dcols = Wᵀ · dout`, and
//! `dcols` is added back into the image positions each patch came from
//! ("col2im"). Patches overlap, so one pixel receives gradient from every
//! patch that contained it.

use std::ops::Range;

use ndarray::{Array1, Array2, ArrayD, ArrayView4, Ix4, IxDyn};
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
    /// `(channels, height, width)` of one input image.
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
        let (_, h, w) = input;
        let (kh, kw) = kernel;
        let (ph, pw) = padding;
        assert!(
            h + 2 * ph >= kh && w + 2 * pw >= kw,
            "kernel {kernel:?} is larger than the padded input {h}x{w} \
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

    /// The output rows whose input row lies inside the image (not in the
    /// zero padding) at kernel row `k`.
    fn valid_rows(&self, k: usize) -> Range<usize> {
        valid(
            k,
            self.input.1,
            self.output.0,
            self.stride.0,
            self.padding.0,
        )
    }

    /// The same for output columns at kernel column `k`.
    fn valid_columns(&self, k: usize) -> Range<usize> {
        valid(
            k,
            self.input.2,
            self.output.1,
            self.stride.1,
            self.padding.1,
        )
    }
}

/// The output coordinates `o` whose input coordinate `o * s + k - p` (at
/// kernel offset `k`, stride `s`, padding `p`) lies inside `0..len` rather
/// than in the zero padding, for an output axis of `out_len`.
fn valid(
    k: usize,
    len: usize,
    out_len: usize,
    s: usize,
    p: usize,
) -> Range<usize> {
    let lo = if p > k { (p - k).div_ceil(s) } else { 0 };
    let hi = if len + p > k {
        ((len - 1 + p - k) / s + 1).min(out_len)
    } else {
        0
    };
    lo..hi.max(lo)
}

/// `(batch, channels, height, width)` of a 4-D value.
fn dims4(op: &str, shape: &[usize]) -> (usize, usize, usize, usize) {
    match *shape {
        [n, c, h, w] => (n, c, h, w),
        _ => panic!(
            "{op} needs a (batch, channels, height, width) tensor, got \
             shape {shape:?}"
        ),
    }
}

fn view4(a: &ArrayD<Float>) -> ArrayView4<'_, Float> {
    a.view().into_dimensionality::<Ix4>().expect("4 axes")
}

/// Copies every patch of `x` into a column: the result has one row per
/// (channel, kernel row, kernel column) and one column per (sample,
/// output row, output column). Padding positions are zero.
fn im2col(x: &[Float], n: usize, win: &Window) -> Array2<Float> {
    let (c, h, w) = win.input;
    let (kh, kw) = win.kernel;
    let (oh, ow) = win.output;
    let ((sy, sx), (py, px)) = (win.stride, win.padding);
    let positions = oh * ow;
    let mut cols = Array2::zeros((c * kh * kw, n * positions));

    // Every row is one (channel, ky, kx) and can be filled independently.
    cols.as_slice_mut()
        .expect("new arrays are contiguous")
        .par_chunks_mut(n * positions)
        .enumerate()
        .for_each(|(row_index, row)| {
            let ci = row_index / (kh * kw);
            let (ky, kx) = ((row_index / kw) % kh, row_index % kw);
            let rows = win.valid_rows(ky);
            let columns = win.valid_columns(kx);
            for b in 0..n {
                let image = &x[(b * c + ci) * h * w..][..h * w];
                for oy in rows.clone() {
                    let iy = oy * sy + ky - py;
                    let source = &image[iy * w..][..w];
                    let out = &mut row[b * positions + oy * ow..][..ow];
                    if sx == 1 {
                        let shift = kx + columns.start - px;
                        out[columns.clone()].copy_from_slice(
                            &source[shift..shift + columns.len()],
                        );
                    } else {
                        for ox in columns.clone() {
                            out[ox] = source[ox * sx + kx - px];
                        }
                    }
                }
            }
        });
    cols
}

/// The reverse of [`im2col`]: adds every entry of `cols` back to the input
/// position it was copied from.
fn col2im(cols: &Array2<Float>, n: usize, win: &Window) -> ArrayD<Float> {
    let (c, h, w) = win.input;
    let (kh, kw) = win.kernel;
    let (oh, ow) = win.output;
    let ((sy, sx), (py, px)) = (win.stride, win.padding);
    let positions = oh * ow;
    let cols = cols.as_standard_layout();
    let cols = cols.as_slice().expect("standard layout");
    let mut dx = ArrayD::zeros(IxDyn(&[n, c, h, w]));

    // Every (sample, channel) plane only receives from its own rows and
    // columns, so planes are filled in parallel without conflicts.
    dx.as_slice_mut()
        .expect("new arrays are contiguous")
        .par_chunks_mut(h * w)
        .enumerate()
        .for_each(|(plane_index, plane)| {
            let (b, ci) = (plane_index / c, plane_index % c);
            for ky in 0..kh {
                for kx in 0..kw {
                    let row_index = (ci * kh + ky) * kw + kx;
                    let row = &cols[row_index * n * positions..]
                        [b * positions..][..positions];
                    let columns = win.valid_columns(kx);
                    for oy in win.valid_rows(ky) {
                        let iy = oy * sy + ky - py;
                        let target = &mut plane[iy * w..][..w];
                        let source = &row[oy * ow..][..ow];
                        for ox in columns.clone() {
                            target[ox * sx + kx - px] += source[ox];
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
    /// - `self`: `(batch, in_channels, height, width)`
    /// - `weights`: `(out_channels, in_channels, kernel_h, kernel_w)`
    /// - `bias`: `(out_channels)`
    /// - result: `(batch, out_channels, out_h, out_w)` with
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
    /// - `self`: `(batch, in_channels, length)`
    /// - `weights`: `(out_channels, in_channels, kernel)`
    /// - `bias`: `(out_channels)`
    /// - result: `(batch, out_channels, out_length)` with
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
        let (n, c, len) = dims3("conv1d", &self.shape());
        let (c_out, c_in, k) = dims3("conv1d weights", &weights.shape());
        let y = self.reshape(&[n, c, 1, len]).convolve(
            &weights.reshape(&[c_out, c_in, 1, k]),
            bias,
            (1, stride),
            (0, padding),
        );
        let out_len = y.shape()[3];
        y.reshape(&[n, c_out, out_len])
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
        let (n, c, h, w) = dims4("conv2d", xv.shape());
        let (c_out, c_in, kh, kw) = dims4("conv2d weights", wv.shape());
        assert_eq!(
            c, c_in,
            "convolution: input has {c} channels, weights expect {c_in}"
        );
        assert_eq!(
            bv.shape(),
            [c_out],
            "convolution: bias must be (out_channels)"
        );
        let win = Window::new((c, h, w), (kh, kw), stride, padding);
        let (oh, ow) = win.output;

        let x = xv.as_standard_layout();
        let cols = im2col(x.as_slice().expect("standard layout"), n, &win);
        drop(x);
        let w2 = wv.to_shape((c_out, c * kh * kw)).expect("weights reshape");
        // One matrix product for the whole batch: (c_out, n * positions).
        let product = w2.dot(&cols);
        let product = product.as_slice().expect("new arrays are contiguous");

        // Reorder to (n, c_out, oh, ow) and add the bias of every channel.
        let positions = oh * ow;
        let bias_values: Vec<Float> = bv.iter().copied().collect();
        let mut value = ArrayD::zeros(IxDyn(&[n, c_out, oh, ow]));
        value
            .as_slice_mut()
            .expect("new arrays are contiguous")
            .par_chunks_mut(positions)
            .enumerate()
            .for_each(|(map, out)| {
                let (b, o) = (map / c_out, map % c_out);
                let source =
                    &product[o * n * positions + b * positions..][..positions];
                for (out, &v) in out.iter_mut().zip(source) {
                    *out = v + bias_values[o];
                }
            });
        drop((xv, wv, bv));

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
    /// do not overlap) is replaced by its largest entry. Halves height and
    /// width for `size = 2`; leftover rows or columns at the edge are
    /// dropped.
    ///
    /// `self` and the result are `(batch, channels, height, width)`.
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
    /// `self` and the result are `(batch, channels, length)`.
    ///
    /// # Panics
    ///
    /// Panics if `self` does not have 3 axes or is shorter than `size`.
    pub fn max_pool1d(&self, size: usize) -> Tensor {
        let (n, c, len) = dims3("max_pool1d", &self.shape());
        let y = self.reshape(&[n, c, 1, len]).max_pool((1, size));
        let out_len = y.shape()[3];
        y.reshape(&[n, c, out_len])
    }

    /// Max pooling with a `(height, width)` window that moves by its own
    /// size.
    fn max_pool(&self, (sh, sw): (usize, usize)) -> Tensor {
        let xv = self.value();
        let (n, c, h, w) = dims4("max_pool2d", xv.shape());
        let win = Window::new((c, h, w), (sh, sw), (sh, sw), (0, 0));
        let (oh, ow) = win.output;
        let x = view4(&xv);

        let planes = n * c;
        let mut value = Array1::zeros(planes * oh * ow);
        // Position of the winner inside its input plane, for backward.
        let mut argmax = vec![0u32; planes * oh * ow];
        value
            .as_slice_mut()
            .expect("contiguous")
            .par_chunks_mut(oh * ow)
            .zip(argmax.par_chunks_mut(oh * ow))
            .enumerate()
            .for_each(|(plane, (out, arg))| {
                let image = x.slice(ndarray::s![plane / c, plane % c, .., ..]);
                for oy in 0..oh {
                    for ox in 0..ow {
                        let (mut best, mut best_at) = (Float::NEG_INFINITY, 0);
                        for ky in 0..sh {
                            for kx in 0..sw {
                                let (iy, ix) = (oy * sh + ky, ox * sw + kx);
                                let v = image[(iy, ix)];
                                if v > best {
                                    (best, best_at) = (v, iy * w + ix);
                                }
                            }
                        }
                        out[oy * ow + ox] = best;
                        arg[oy * ow + ox] = best_at as u32;
                    }
                }
            });
        drop(xv);

        let value = value
            .into_shape_with_order(IxDyn(&[n, c, oh, ow]))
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

/// `(batch, channels, length)` of a 3-D shape.
fn dims3(op: &str, shape: &[usize]) -> (usize, usize, usize) {
    match *shape {
        [n, c, len] => (n, c, len),
        _ => panic!(
            "{op} needs a (batch, channels, length) tensor, got shape \
             {shape:?}"
        ),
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
    let (n, c_out, oh, ow) = dims4("conv2d grad", grad.shape());
    let (c, _, _) = win.input;
    let (kh, kw) = win.kernel;
    // The gradient in the layout of the forward product: (c_out, n *
    // positions).
    let positions = oh * ow;
    let grad = grad.as_standard_layout();
    let grad = grad.as_slice().expect("standard layout");
    let mut g = Array2::<Float>::zeros((c_out, n * positions));
    g.as_slice_mut()
        .expect("new arrays are contiguous")
        .par_chunks_mut(n * positions)
        .enumerate()
        .for_each(|(o, row)| {
            for b in 0..n {
                row[b * positions..][..positions].copy_from_slice(
                    &grad[(b * c_out + o) * positions..][..positions],
                );
            }
        });

    let mut grads = Vec::new();
    if w.requires_grad() {
        let cols = cols.expect("patches kept for the weight gradient");
        let dw = transposed_product(&g, cols);
        grads.push(InputGrad::full(
            w,
            dw.into_shape_with_order(IxDyn(&[c_out, c, kh, kw]))
                .expect("same entries"),
        ));
    }
    if b.requires_grad() {
        let db: Vec<Float> = g
            .outer_iter()
            .into_par_iter()
            .map(|row| row.sum())
            .collect();
        grads.push(InputGrad::full(b, Array1::from(db).into_dyn()));
    }
    if x.requires_grad() {
        let wv = w.value();
        let w2 = wv.to_shape((c_out, c * kh * kw)).expect("contiguous");
        let dcols = w2.t().dot(&g);
        grads.push(InputGrad::full(x, col2im(&dcols, n, win)));
    }
    grads
}

/// `a · bᵀ` for two matrices with the same (long) number of columns.
///
/// For the first layer the result is tiny (e.g. 32 x 25) but the shared
/// axis is long (batch x positions, e.g. 100,000), and the matrix code
/// then runs on one core. Splitting the shared axis into one piece per
/// core and adding the partial products uses them all.
fn transposed_product(a: &Array2<Float>, b: &Array2<Float>) -> Array2<Float> {
    let (rows, cols, shared) = (a.nrows(), b.nrows(), a.ncols());
    let pieces = rayon::current_num_threads();
    if rows * cols > 1 << 14 || pieces < 2 || shared < 1 << 14 {
        return a.dot(&b.t());
    }
    let piece = shared.div_ceil(pieces);
    (0..pieces)
        .into_par_iter()
        .map(|i| {
            let range =
                ndarray::s![.., i * piece..((i + 1) * piece).min(shared)];
            a.slice(range).dot(&b.slice(range).t())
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
    let (_, _, h, w) = dims4("max_pool2d", &shape);
    let mut dx = ArrayD::<Float>::zeros(IxDyn(&shape));
    let per_plane = grad.len() / (dx.len() / (h * w));
    let g = grad.as_standard_layout();
    let g = g.as_slice().expect("standard layout");

    dx.as_slice_mut()
        .expect("contiguous")
        .par_chunks_mut(h * w)
        .zip(g.par_chunks(per_plane))
        .zip(argmax.par_chunks(per_plane))
        .for_each(|((plane, g), arg)| {
            for (&g, &at) in g.iter().zip(arg) {
                plane[at as usize] += g;
            }
        });
    vec![InputGrad::full(x, dx)]
}
