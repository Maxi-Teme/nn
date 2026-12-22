//! Layers for [`Sequential`](crate::Sequential).
//!
//! A layer is only its forward computation, written with
//! [`Tensor`] operations. The backward pass is derived by
//! [autograd](crate::autograd), so there is no `backward` method to write
//! or get wrong.

use crate::Float;
use ndarray::{Array, Array2, Dimension, ShapeBuilder};
use ndarray_rand::RandomExt;
use ndarray_rand::rand::Rng;
use ndarray_rand::rand_distr::Uniform;
use serde::{Deserialize, Serialize};

use crate::autograd::Tensor;
use crate::recurrent::{Gru, Lstm, Output};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub enum Layer {
    Dense(Dense),
    Conv2d(Conv2d),
    MaxPool2d(MaxPool2d),
    Dropout(Dropout),
    ReLU(ReLU),
    Softmax(Softmax),
    Conv1d(Conv1d),
    MaxPool1d(MaxPool1d),
    Gru(Gru),
    Lstm(Lstm),
}

impl Layer {
    pub fn new_dense(n_inputs: usize, size: usize) -> Self {
        Self::Dense(Dense::new(n_inputs, size))
    }

    /// See [`Conv2d::new`].
    pub fn new_conv2d(
        input: (usize, usize, usize),
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> Self {
        Self::Conv2d(Conv2d::new(input, out_channels, kernel, stride, padding))
    }

    /// See [`MaxPool2d::new`].
    pub fn new_max_pool2d(input: (usize, usize, usize), size: usize) -> Self {
        Self::MaxPool2d(MaxPool2d::new(input, size))
    }

    /// See [`Conv1d::new`].
    pub fn new_conv1d(
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> Self {
        Self::Conv1d(Conv1d::new(
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
        ))
    }

    /// See [`MaxPool1d::new`].
    pub fn new_max_pool1d(channels: usize, size: usize) -> Self {
        Self::MaxPool1d(MaxPool1d::new(channels, size))
    }

    /// See [`Gru::new`].
    pub fn new_gru(features: usize, hidden: usize, output: Output) -> Self {
        Self::Gru(Gru::new(features, hidden, output))
    }

    /// See [`Lstm::new`].
    pub fn new_lstm(features: usize, hidden: usize, output: Output) -> Self {
        Self::Lstm(Lstm::new(features, hidden, output))
    }

    pub fn new_dropout(
        n_inputs: usize,
        numerator: u32,
        denominator: u32,
    ) -> Self {
        Self::Dropout(Dropout::new(n_inputs, numerator, denominator))
    }

    pub fn new_relu() -> Self {
        Self::ReLU(ReLU)
    }

    pub fn new_softmax() -> Self {
        Self::Softmax(Softmax)
    }

    /// Applies the layer to a batch (one sample per row).
    ///
    /// `training` switches on behaviour that only applies while training,
    /// such as dropout.
    pub fn forward(&self, inputs: &Tensor, training: bool) -> Tensor {
        match self {
            Self::Dense(dense) => dense.forward(inputs),
            Self::Conv2d(conv) => conv.forward(inputs),
            Self::MaxPool2d(pool) => pool.forward(inputs),
            Self::Dropout(dropout) => dropout.forward(inputs, training),
            Self::ReLU(_) => inputs.relu(),
            Self::Softmax(_) => inputs.softmax(),
            Self::Conv1d(conv) => conv.forward(inputs),
            Self::MaxPool1d(pool) => pool.forward(inputs),
            Self::Gru(gru) => gru.forward(inputs),
            Self::Lstm(lstm) => lstm.forward(inputs),
        }
    }

    /// The trainable tensors of this layer.
    pub fn params(&self) -> Vec<Tensor> {
        match self {
            Self::Dense(dense) => dense.params(),
            Self::Conv2d(conv) => conv.params(),
            Self::Conv1d(conv) => conv.params(),
            Self::Gru(gru) => gru.params(),
            Self::Lstm(lstm) => lstm.params(),
            Self::MaxPool2d(_)
            | Self::MaxPool1d(_)
            | Self::Dropout(_)
            | Self::ReLU(_)
            | Self::Softmax(_) => vec![],
        }
    }

    /// Number of input columns the layer requires, if it is fixed. For
    /// image layers that is `channels * height * width`. Sequence layers
    /// take any number of steps, so they fix none.
    pub fn n_inputs(&self) -> Option<usize> {
        match self {
            Self::Dense(dense) => Some(dense.n_inputs()),
            Self::Conv2d(conv) => Some(volume(conv.input)),
            Self::MaxPool2d(pool) => Some(volume(pool.input)),
            Self::Dropout(dropout) => Some(dropout.n_inputs),
            Self::ReLU(_)
            | Self::Softmax(_)
            | Self::Conv1d(_)
            | Self::MaxPool1d(_)
            | Self::Gru(_)
            | Self::Lstm(_) => None,
        }
    }

    /// Number of output columns for `n_inputs` input columns.
    pub fn n_outputs(&self, n_inputs: usize) -> usize {
        match self {
            Self::Dense(dense) => dense.n_outputs(),
            Self::Conv2d(conv) => volume(conv.output_shape()),
            Self::MaxPool2d(pool) => volume(pool.output_shape()),
            Self::Conv1d(conv) => conv.n_outputs(n_inputs),
            Self::MaxPool1d(pool) => pool.n_outputs(n_inputs),
            Self::Gru(gru) => gru.n_outputs(n_inputs),
            Self::Lstm(lstm) => lstm.n_outputs(n_inputs),
            Self::Dropout(_) | Self::ReLU(_) | Self::Softmax(_) => n_inputs,
        }
    }
}

/// Fully connected layer: `y = x W + b`.
///
/// `W` is `n_inputs x size` and `b` is a `1 x size` row that is broadcast
/// over the batch.
#[derive(Debug, Deserialize, Serialize)]
pub struct Dense {
    pub weights: Tensor,
    pub biases: Tensor,
}

impl Dense {
    /// Weights are drawn uniformly from `±1/sqrt(n_inputs)`, biases start at
    /// zero.
    ///
    /// The scale keeps the output variance roughly independent of the
    /// number of inputs, so deep stacks neither blow up nor fade out at the
    /// start of training.
    pub fn new(n_inputs: usize, size: usize) -> Self {
        let bound = 1.0 / (n_inputs as Float).sqrt();
        let weights = random_uniform((n_inputs, size), bound);
        Self {
            weights: Tensor::param(weights),
            biases: Tensor::param(Array2::zeros((1, size))),
        }
    }

    pub fn forward(&self, inputs: &Tensor) -> Tensor {
        // `inputs · weights + biases` as one fused operation.
        inputs.linear(&self.weights, &self.biases)
    }

    pub fn params(&self) -> Vec<Tensor> {
        vec![self.weights.clone(), self.biases.clone()]
    }

    pub fn n_inputs(&self) -> usize {
        self.weights.shape2().0
    }

    pub fn n_outputs(&self) -> usize {
        self.weights.shape2().1
    }
}

/// A copy with its own parameters (cloning a [`Tensor`] would share them).
impl Clone for Dense {
    fn clone(&self) -> Self {
        Self {
            weights: self.weights.deep_copy(),
            biases: self.biases.deep_copy(),
        }
    }
}

/// Inverted dropout layer.
///
/// During training every input is zeroed with probability
/// `p = numerator / denominator` and the surviving inputs are scaled by
/// `1 / (1 - p)`, so the expected activation stays the same. At inference
/// the layer is therefore the identity.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Dropout {
    n_inputs: usize,
    frac: (u32, u32),
}

impl Dropout {
    /// Creates a dropout layer that drops `numerator / denominator` of its
    /// inputs.
    ///
    /// # Panics
    ///
    /// Panics unless `numerator < denominator`.
    pub fn new(n_inputs: usize, numerator: u32, denominator: u32) -> Self {
        assert!(
            numerator < denominator,
            "dropout rate {numerator}/{denominator} must be in [0, 1)"
        );
        Self {
            n_inputs,
            frac: (numerator, denominator),
        }
    }

    /// Multiplies by a random constant mask. The mask is a constant tensor,
    /// so autograd routes the gradient through the kept entries only.
    pub fn forward(&self, inputs: &Tensor, training: bool) -> Tensor {
        assert_eq!(
            inputs.shape().last().copied(),
            Some(self.n_inputs),
            "Dropout layer expected {} inputs",
            self.n_inputs
        );
        if !training {
            return inputs.clone();
        }
        inputs.mul(&Tensor::new(self.new_mask(inputs.shape())))
    }

    fn new_mask(&self, shape: Vec<usize>) -> ndarray::ArrayD<Float> {
        let (numerator, denominator) = self.frac;
        let keep_scale =
            denominator as Float / (denominator - numerator) as Float;
        crate::random::with_rng(|rng| {
            ndarray::ArrayD::from_shape_simple_fn(shape, || {
                if rng.random_ratio(numerator, denominator) {
                    0.0
                } else {
                    keep_scale
                }
            })
        })
    }
}

/// Rectified linear activation: `max(x, 0)`.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ReLU;

/// Softmax activation over every row.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Softmax;

/// Entries drawn uniformly from `±bound`, from the library's seedable
/// generator ([`crate::random`]).
pub(crate) fn random_uniform<D: Dimension, Sh: ShapeBuilder<Dim = D>>(
    shape: Sh,
    bound: Float,
) -> Array<Float, D> {
    let distribution =
        Uniform::new_inclusive(-bound, bound).expect("finite bound");
    crate::random::with_rng(|rng| Array::random_using(shape, distribution, rng))
}

/// `channels * height * width`.
fn volume((c, h, w): (usize, usize, usize)) -> usize {
    c * h * w
}

/// Turns a batch of flat rows (or images) into `(batch, c, h, w)` images.
fn as_images(inputs: &Tensor, (c, h, w): (usize, usize, usize)) -> Tensor {
    let shape = inputs.shape();
    if shape.len() == 4 && shape[1..] == [c, h, w] {
        return inputs.clone();
    }
    let per_image = c * h * w;
    assert!(
        !shape.is_empty() && inputs.len() == shape[0] * per_image,
        "image layer expected {per_image} = {c}x{h}x{w} entries per \
         sample, got shape {shape:?}"
    );
    inputs.reshape(&[shape[0], c, h, w])
}

/// Turns `(batch, ...)` into `(batch, rest)` rows.
fn as_rows(images: Tensor) -> Tensor {
    let shape = images.shape();
    images.reshape(&[shape[0], shape[1..].iter().product()])
}

/// 2-D convolution layer for images: `out_channels` learned
/// `kernel x kernel` filters slide over the image, each producing one
/// output map. See [`Tensor::conv2d`].
///
/// Like every layer of [`Sequential`](crate::Sequential) it takes and
/// returns one row per sample: the input row is read as an image of
/// shape `input = (channels, height, width)` and the output is
/// `output_shape()` flattened. So a [`Dense`] layer can follow directly.
///
/// Weights are `(out_channels, channels, kernel, kernel)`, drawn uniformly
/// from `±1/sqrt(channels * kernel * kernel)` (the number of inputs each
/// output sees, as in [`Dense`]); biases start at zero.
#[derive(Debug, Deserialize, Serialize)]
pub struct Conv2d {
    pub weights: Tensor,
    pub biases: Tensor,
    input: (usize, usize, usize),
    stride: usize,
    padding: usize,
}

impl Conv2d {
    /// `input` is `(channels, height, width)` of one image. With stride 1,
    /// `padding = kernel / 2` (odd kernel) keeps height and width.
    pub fn new(
        input: (usize, usize, usize),
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> Self {
        let fan_in = input.0 * kernel * kernel;
        let bound = 1.0 / (fan_in as Float).sqrt();
        Self {
            weights: Tensor::param(random_uniform(
                (out_channels, input.0, kernel, kernel),
                bound,
            )),
            biases: Tensor::param(ndarray::Array1::zeros(out_channels)),
            input,
            stride,
            padding,
        }
    }

    pub fn forward(&self, inputs: &Tensor) -> Tensor {
        let images = as_images(inputs, self.input);
        as_rows(images.conv2d(
            &self.weights,
            &self.biases,
            self.stride,
            self.padding,
        ))
    }

    pub fn params(&self) -> Vec<Tensor> {
        vec![self.weights.clone(), self.biases.clone()]
    }

    /// `(channels, height, width)` of one input image.
    pub fn input_shape(&self) -> (usize, usize, usize) {
        self.input
    }

    /// `(out_channels, out_height, out_width)` of one output.
    pub fn output_shape(&self) -> (usize, usize, usize) {
        let shape = self.weights.shape();
        let (c_out, k) = (shape[0], shape[2]);
        let out = |len: usize| (len + 2 * self.padding - k) / self.stride + 1;
        (c_out, out(self.input.1), out(self.input.2))
    }
}

/// A copy with its own parameters (cloning a [`Tensor`] would share them).
impl Clone for Conv2d {
    fn clone(&self) -> Self {
        Self {
            weights: self.weights.deep_copy(),
            biases: self.biases.deep_copy(),
            ..*self
        }
    }
}

/// Max pooling layer: keeps the largest entry of every `size x size`
/// window of every channel. See [`Tensor::max_pool2d`]. Takes and returns
/// one row per sample, like [`Conv2d`].
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MaxPool2d {
    input: (usize, usize, usize),
    size: usize,
}

impl MaxPool2d {
    /// `input` is `(channels, height, width)` of one image.
    ///
    /// # Panics
    ///
    /// Panics if `size` is 0 or larger than the image.
    pub fn new(input: (usize, usize, usize), size: usize) -> Self {
        assert!(
            size > 0 && size <= input.1 && size <= input.2,
            "pooling window {size} does not fit {input:?}"
        );
        Self { input, size }
    }

    pub fn forward(&self, inputs: &Tensor) -> Tensor {
        as_rows(as_images(inputs, self.input).max_pool2d(self.size))
    }

    /// `(channels, height / size, width / size)`, rounded down.
    pub fn output_shape(&self) -> (usize, usize, usize) {
        let (c, h, w) = self.input;
        (c, h / self.size, w / self.size)
    }
}

/// Reads rows of `(steps, channels)` as `(batch, channels, steps)`, the
/// layout of [`Tensor::conv1d`].
fn as_channels_first(inputs: &Tensor, channels: usize) -> Tensor {
    let shape = inputs.shape();
    let sequence = match shape[..] {
        [_, _, c] if c == channels => inputs.clone(),
        [n, width] if width % channels == 0 && width > 0 => {
            inputs.reshape(&[n, width / channels, channels])
        }
        _ => panic!(
            "sequence layer expected rows of steps x {channels} channels, \
             got shape {shape:?}"
        ),
    };
    sequence.permute(&[0, 2, 1])
}

/// Turns `(batch, channels, steps)` back into rows of `(steps, channels)`.
fn as_step_rows(sequence: Tensor) -> Tensor {
    let shape = sequence.shape();
    sequence
        .permute(&[0, 2, 1])
        .reshape(&[shape[0], shape[1] * shape[2]])
}

/// 1-D convolution layer for sequences: `out_channels` learned filters,
/// each `kernel` steps long, slide along the sequence. See
/// [`Tensor::conv1d`].
///
/// It reads and writes rows in the layout of the recurrent layers
/// ([`crate::recurrent`]): the sequence in time order, with the channels
/// of each step next to each other, `(steps, channels)` flattened. So it
/// takes a time series directly (one channel), and a [`Gru`], an [`Lstm`]
/// or another `Conv1d` can follow. It works for any number of steps.
///
/// Weights are `(out_channels, in_channels, kernel)`, drawn uniformly from
/// `±1/sqrt(in_channels * kernel)`; biases start at zero.
#[derive(Debug, Deserialize, Serialize)]
pub struct Conv1d {
    pub weights: Tensor,
    pub biases: Tensor,
    stride: usize,
    padding: usize,
}

impl Conv1d {
    /// With stride 1, `padding = kernel / 2` (odd kernel) keeps the
    /// number of steps.
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> Self {
        let bound = 1.0 / ((in_channels * kernel) as Float).sqrt();
        Self {
            weights: Tensor::param(random_uniform(
                (out_channels, in_channels, kernel),
                bound,
            )),
            biases: Tensor::param(ndarray::Array1::zeros(out_channels)),
            stride,
            padding,
        }
    }

    pub fn forward(&self, inputs: &Tensor) -> Tensor {
        let x = as_channels_first(inputs, self.in_channels());
        as_step_rows(x.conv1d(
            &self.weights,
            &self.biases,
            self.stride,
            self.padding,
        ))
    }

    pub fn params(&self) -> Vec<Tensor> {
        vec![self.weights.clone(), self.biases.clone()]
    }

    pub fn in_channels(&self) -> usize {
        self.weights.shape()[1]
    }

    pub fn out_channels(&self) -> usize {
        self.weights.shape()[0]
    }

    /// Output steps for a sequence of `steps`.
    pub fn output_steps(&self, steps: usize) -> usize {
        let kernel = self.weights.shape()[2];
        (steps + 2 * self.padding - kernel) / self.stride + 1
    }

    /// Output columns for rows of `n_inputs = steps * in_channels`.
    pub fn n_outputs(&self, n_inputs: usize) -> usize {
        self.output_steps(n_inputs / self.in_channels()) * self.out_channels()
    }
}

/// A copy with its own parameters (cloning a [`Tensor`] would share them).
impl Clone for Conv1d {
    fn clone(&self) -> Self {
        Self {
            weights: self.weights.deep_copy(),
            biases: self.biases.deep_copy(),
            ..*self
        }
    }
}

/// Max pooling along a sequence: keeps the largest of every `size`
/// consecutive steps, per channel. See [`Tensor::max_pool1d`]. Rows are
/// `(steps, channels)` flattened, as for [`Conv1d`].
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MaxPool1d {
    channels: usize,
    size: usize,
}

impl MaxPool1d {
    /// # Panics
    ///
    /// Panics if `size` is 0.
    pub fn new(channels: usize, size: usize) -> Self {
        assert!(size > 0, "pooling window must be at least 1 step");
        Self { channels, size }
    }

    pub fn forward(&self, inputs: &Tensor) -> Tensor {
        as_step_rows(
            as_channels_first(inputs, self.channels).max_pool1d(self.size),
        )
    }

    /// Output columns for rows of `n_inputs = steps * channels`: the
    /// steps divided by `size`, rounded down.
    pub fn n_outputs(&self, n_inputs: usize) -> usize {
        n_inputs / self.channels / self.size * self.channels
    }
}
