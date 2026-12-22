//! Layers for [`Sequential`](crate::Sequential).
//!
//! A layer is only its forward computation, written with
//! [`Tensor`] operations. The backward pass is derived by
//! [autograd](crate::autograd), so there is no `backward` method to write
//! or get wrong.

use ndarray::{Array, Array1, Array2, Dimension, ShapeBuilder};
use ndarray_rand::RandomExt;
use ndarray_rand::rand::Rng;
use ndarray_rand::rand_distr::Uniform;
use serde::{Deserialize, Serialize};

use crate::autograd::Tensor;
use crate::recurrent::{Gru, Lstm};
use crate::{Error, Float};

/// One layer of a [`Sequential`](crate::Sequential) model.
///
/// Every layer type converts into a `Layer` with `From`, so
/// [`Sequential::add`](crate::Sequential::add) takes them directly.
///
/// # Layout
///
/// Every layer takes and returns one row per sample, so any layer can
/// follow any other. Where a row holds more than a list of numbers, the
/// last axis is always the features (channels) and the positions come
/// first:
///
/// - an image is `(height, width, channels)` flattened: the channels of a
///   pixel are next to each other;
/// - a sequence is `(steps, features)` flattened, oldest step first: the
///   features of a step are next to each other.
///
/// This is the rule of every operation in nn (dense, softmax, layer norm
/// and the convolutions act on the last axis), so a [`Dense`] layer
/// applied to a 3-D `(batch, steps, features)` tensor works on each step,
/// and the layers only reshape rows, never reorder them. A one-channel
/// image or a plain time series is already in this layout. (PyTorch puts
/// the channels first; TensorFlow, like nn, last.)
#[derive(Debug, Clone, Deserialize, Serialize)]
pub enum Layer {
    Dense(Dense),
    Conv1d(Conv1d),
    Conv2d(Conv2d),
    MaxPool1d(MaxPool1d),
    MaxPool2d(MaxPool2d),
    Gru(Gru),
    Lstm(Lstm),
    Dropout(Dropout),
    ReLU(ReLU),
    Sigmoid(Sigmoid),
    Tanh(Tanh),
    Softmax(Softmax),
}

macro_rules! into_layer {
    ($($kind:ident),*) => {$(
        impl From<$kind> for Layer {
            fn from(layer: $kind) -> Self {
                Self::$kind(layer)
            }
        }
    )*};
}

into_layer!(
    Dense, Conv1d, Conv2d, MaxPool1d, MaxPool2d, Gru, Lstm, Dropout, ReLU,
    Sigmoid, Tanh, Softmax
);

impl Layer {
    /// Applies the layer to a batch (one sample per row).
    ///
    /// `training` switches on behaviour that only applies while training,
    /// such as dropout.
    ///
    /// # Panics
    ///
    /// Panics if the rows do not fit the layer; [`Self::output_width`]
    /// checks that beforehand.
    pub fn forward(&self, inputs: &Tensor, training: bool) -> Tensor {
        match self {
            Self::Dense(dense) => dense.forward(inputs),
            Self::Conv1d(conv) => conv.forward(inputs),
            Self::Conv2d(conv) => conv.forward(inputs),
            Self::MaxPool1d(pool) => pool.forward(inputs),
            Self::MaxPool2d(pool) => pool.forward(inputs),
            Self::Gru(gru) => gru.forward(inputs),
            Self::Lstm(lstm) => lstm.forward(inputs),
            Self::Dropout(dropout) => dropout.forward(inputs, training),
            Self::ReLU(_) => inputs.relu(),
            Self::Sigmoid(_) => inputs.sigmoid(),
            Self::Tanh(_) => inputs.tanh(),
            Self::Softmax(_) => inputs.softmax(),
        }
    }

    /// The trainable tensors of this layer.
    pub fn params(&self) -> Vec<Tensor> {
        match self {
            Self::Dense(dense) => dense.params(),
            Self::Conv1d(conv) => conv.params(),
            Self::Conv2d(conv) => conv.params(),
            Self::Gru(gru) => gru.params(),
            Self::Lstm(lstm) => lstm.params(),
            Self::MaxPool1d(_)
            | Self::MaxPool2d(_)
            | Self::Dropout(_)
            | Self::ReLU(_)
            | Self::Sigmoid(_)
            | Self::Tanh(_)
            | Self::Softmax(_) => vec![],
        }
    }

    /// The number of output columns for input rows of `width` columns.
    ///
    /// # Errors
    ///
    /// [`Error::ShapeMismatch`] if rows of that width do not fit the
    /// layer: a [`Dense`] or image layer needs exactly its input size, a
    /// sequence layer a whole number of steps, at least one kernel long.
    pub fn output_width(&self, width: usize) -> Result<usize, Error> {
        let mismatch = |expected: String| {
            Err(Error::ShapeMismatch {
                what: "layer input columns",
                expected,
                actual: width.to_string(),
            })
        };
        let exactly = |n: usize, out: usize| {
            if width == n {
                Ok(out)
            } else {
                mismatch(n.to_string())
            }
        };
        // `width` read as steps of `features`, at least `min_steps` long.
        let steps = |features: usize, min_steps: usize| {
            if width % features == 0 && width / features >= min_steps {
                Ok(width / features)
            } else {
                mismatch(format!(
                    "a multiple of {features} (features per step), at least \
                     {min_steps} step(s)"
                ))
            }
        };
        match self {
            Self::Dense(dense) => exactly(dense.n_inputs(), dense.n_outputs()),
            Self::Conv2d(conv) => {
                exactly(volume(conv.input), volume(conv.output_shape()))
            }
            Self::MaxPool2d(pool) => {
                exactly(volume(pool.input), volume(pool.output_shape()))
            }
            Self::Conv1d(conv) => {
                let min = conv.kernel().saturating_sub(2 * conv.padding).max(1);
                let steps = steps(conv.in_channels(), min)?;
                Ok(conv.output_steps(steps) * conv.out_channels())
            }
            Self::MaxPool1d(pool) => {
                let steps = steps(pool.channels, pool.size)?;
                Ok(steps / pool.size * pool.channels)
            }
            Self::Gru(gru) => {
                let steps = steps(gru.features(), 1)?;
                Ok(gru.output.width(steps, gru.hidden()))
            }
            Self::Lstm(lstm) => {
                let steps = steps(lstm.features(), 1)?;
                Ok(lstm.output.width(steps, lstm.hidden()))
            }
            Self::Dropout(_)
            | Self::ReLU(_)
            | Self::Sigmoid(_)
            | Self::Tanh(_)
            | Self::Softmax(_) => Ok(width),
        }
    }
}

/// Fully connected layer: `y = x W + b`.
///
/// `W` is `n_inputs x n_outputs` and `b` is a `1 x n_outputs` row that is
/// broadcast over the batch. With more than two axes, it acts on the last
/// one.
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
    pub fn new(n_inputs: usize, n_outputs: usize) -> Self {
        let bound = 1.0 / (n_inputs as Float).sqrt();
        let weights = random_uniform((n_inputs, n_outputs), bound);
        Self {
            weights: Tensor::param(weights),
            biases: Tensor::param(Array2::zeros((1, n_outputs))),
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
/// During training every input is zeroed with probability `rate` and the
/// surviving inputs are scaled by `1 / (1 - rate)`, so the expected
/// activation stays the same. At inference the layer is therefore the
/// identity. The masks come from [`crate::random`].
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Dropout {
    rate: Float,
}

impl Dropout {
    /// Drops the fraction `rate` of its inputs, for example 0.2.
    ///
    /// # Panics
    ///
    /// Panics unless `0 <= rate < 1`.
    pub fn new(rate: Float) -> Self {
        assert!(
            (0.0..1.0).contains(&rate),
            "dropout rate {rate} must be at least 0 and below 1"
        );
        Self { rate }
    }

    pub fn rate(&self) -> Float {
        self.rate
    }

    /// Multiplies by a random constant mask. The mask is a constant tensor,
    /// so autograd routes the gradient through the kept entries only.
    pub fn forward(&self, inputs: &Tensor, training: bool) -> Tensor {
        if !training || self.rate == 0.0 {
            return inputs.clone();
        }
        // `Float` is already `f64` with the `f64` feature.
        #[allow(clippy::useless_conversion)]
        let rate = f64::from(self.rate);
        let keep_scale = 1.0 / (1.0 - self.rate);
        let mask = crate::random::with_rng(|rng| {
            ndarray::ArrayD::from_shape_simple_fn(inputs.shape(), || {
                if rng.random_bool(rate) {
                    0.0
                } else {
                    keep_scale
                }
            })
        });
        inputs.mul(&Tensor::new(mask))
    }
}

/// Rectified linear activation: `max(x, 0)`.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
pub struct ReLU;

/// Logistic activation `1 / (1 + e^-x)`, between 0 and 1.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
pub struct Sigmoid;

/// Hyperbolic tangent activation, between -1 and 1.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
pub struct Tanh;

/// Softmax activation over every row: turns scores into probabilities.
/// Only needed with [`Loss::CrossEntropy`](crate::Loss::CrossEntropy);
/// [`Loss::SoftmaxCrossEntropy`](crate::Loss::SoftmaxCrossEntropy) takes
/// the scores directly.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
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

/// `height * width * channels`.
fn volume((h, w, c): (usize, usize, usize)) -> usize {
    h * w * c
}

/// Reads rows of `(height, width, channels)` images as a 4-D tensor.
fn as_images(inputs: &Tensor, (h, w, c): (usize, usize, usize)) -> Tensor {
    let shape = inputs.shape();
    assert!(
        !shape.is_empty() && inputs.len() == shape[0] * h * w * c,
        "image layer expected {} = {h}x{w}x{c} entries per sample, got \
         shape {shape:?}",
        h * w * c
    );
    inputs.reshape(&[shape[0], h, w, c])
}

/// Reads rows of `(steps, channels)` as a 3-D `(batch, steps, channels)`
/// tensor.
fn as_sequences(inputs: &Tensor, channels: usize) -> Tensor {
    let shape = inputs.shape();
    match shape[..] {
        [_, _, c] if c == channels => inputs.clone(),
        [n, width] if width % channels == 0 && width > 0 => {
            inputs.reshape(&[n, width / channels, channels])
        }
        _ => panic!(
            "sequence layer expected rows of steps x {channels} channels, \
             got shape {shape:?}"
        ),
    }
}

/// One row per sample: `(batch, ...)` to `(batch, rest)`.
fn as_rows(x: Tensor) -> Tensor {
    let shape = x.shape();
    x.reshape(&[shape[0], shape[1..].iter().product()])
}

/// 2-D convolution layer for images: `out_channels` learned
/// `kernel x kernel` filters slide over the image, each producing one
/// output channel. See [`Tensor::conv2d`].
///
/// Rows are images of shape `input = (height, width, channels)`
/// flattened, and the output is [`output_shape`](Self::output_shape)
/// flattened the same way (see [the layout](Layer#layout)). So a [`Dense`] layer
/// can follow directly.
///
/// Stride 1 and no padding unless set with [`with_stride`](Self::with_stride)
/// and [`with_padding`](Self::with_padding). Weights are
/// `(kernel, kernel, channels, out_channels)`, drawn uniformly from
/// `±1/sqrt(kernel * kernel * channels)` (the number of inputs each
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
    /// `input` is `(height, width, channels)` of one image.
    ///
    /// # Panics
    ///
    /// Panics if `kernel` is 0 or larger than the image.
    pub fn new(
        input: (usize, usize, usize),
        out_channels: usize,
        kernel: usize,
    ) -> Self {
        let (h, w, c) = input;
        assert!(
            kernel > 0 && kernel <= h && kernel <= w,
            "kernel {kernel} does not fit images of {h}x{w}"
        );
        let bound = 1.0 / ((c * kernel * kernel) as Float).sqrt();
        Self {
            weights: Tensor::param(random_uniform(
                (kernel, kernel, c, out_channels),
                bound,
            )),
            biases: Tensor::param(Array1::zeros(out_channels)),
            input,
            stride: 1,
            padding: 0,
        }
    }

    /// Moves the filters by `stride` pixels instead of 1.
    ///
    /// # Panics
    ///
    /// Panics if `stride` is 0.
    pub fn with_stride(mut self, stride: usize) -> Self {
        assert!(stride > 0, "stride must be at least 1");
        self.stride = stride;
        self
    }

    /// Surrounds the image with `padding` rows and columns of zeros. With
    /// stride 1, `padding = kernel / 2` (odd kernel) keeps height and
    /// width.
    pub fn with_padding(mut self, padding: usize) -> Self {
        self.padding = padding;
        self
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

    /// `(height, width, channels)` of one input image.
    pub fn input_shape(&self) -> (usize, usize, usize) {
        self.input
    }

    /// `(out_height, out_width, out_channels)` of one output.
    pub fn output_shape(&self) -> (usize, usize, usize) {
        let shape = self.weights.shape();
        let (k, c_out) = (shape[0], shape[3]);
        let out = |len: usize| (len + 2 * self.padding - k) / self.stride + 1;
        (out(self.input.0), out(self.input.1), c_out)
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
/// window of every channel. See [`Tensor::max_pool2d`]. Rows are images
/// of shape `(height, width, channels)` flattened, as for [`Conv2d`].
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MaxPool2d {
    input: (usize, usize, usize),
    size: usize,
}

impl MaxPool2d {
    /// `input` is `(height, width, channels)` of one image, for example
    /// [`Conv2d::output_shape`].
    ///
    /// # Panics
    ///
    /// Panics if `size` is 0 or larger than the image.
    pub fn new(input: (usize, usize, usize), size: usize) -> Self {
        assert!(
            size > 0 && size <= input.0 && size <= input.1,
            "pooling window {size} does not fit {input:?}"
        );
        Self { input, size }
    }

    pub fn forward(&self, inputs: &Tensor) -> Tensor {
        as_rows(as_images(inputs, self.input).max_pool2d(self.size))
    }

    /// `(height / size, width / size, channels)`, rounded down.
    pub fn output_shape(&self) -> (usize, usize, usize) {
        let (h, w, c) = self.input;
        (h / self.size, w / self.size, c)
    }
}

/// 1-D convolution layer for sequences: `out_channels` learned filters,
/// each `kernel` steps long, slide along the sequence. See
/// [`Tensor::conv1d`].
///
/// Rows are `(steps, channels)` flattened (see [the layout](Layer#layout)), so it
/// takes a time series directly (one channel), and a [`Gru`], an
/// [`Lstm`] or another `Conv1d` can follow. It works for any number of
/// steps.
///
/// Stride 1 and no padding unless set with [`with_stride`](Self::with_stride)
/// and [`with_padding`](Self::with_padding). Weights are
/// `(kernel, in_channels, out_channels)`, drawn uniformly from
/// `±1/sqrt(kernel * in_channels)`; biases start at zero.
#[derive(Debug, Deserialize, Serialize)]
pub struct Conv1d {
    pub weights: Tensor,
    pub biases: Tensor,
    stride: usize,
    padding: usize,
}

impl Conv1d {
    /// # Panics
    ///
    /// Panics if `kernel` is 0.
    pub fn new(in_channels: usize, out_channels: usize, kernel: usize) -> Self {
        assert!(kernel > 0, "kernel must be at least 1 step");
        let bound = 1.0 / ((in_channels * kernel) as Float).sqrt();
        Self {
            weights: Tensor::param(random_uniform(
                (kernel, in_channels, out_channels),
                bound,
            )),
            biases: Tensor::param(Array1::zeros(out_channels)),
            stride: 1,
            padding: 0,
        }
    }

    /// Moves the filters by `stride` steps instead of 1.
    ///
    /// # Panics
    ///
    /// Panics if `stride` is 0.
    pub fn with_stride(mut self, stride: usize) -> Self {
        assert!(stride > 0, "stride must be at least 1");
        self.stride = stride;
        self
    }

    /// Adds `padding` steps of zeros at both ends. With stride 1,
    /// `padding = kernel / 2` (odd kernel) keeps the number of steps.
    pub fn with_padding(mut self, padding: usize) -> Self {
        self.padding = padding;
        self
    }

    pub fn forward(&self, inputs: &Tensor) -> Tensor {
        let x = as_sequences(inputs, self.in_channels());
        as_rows(x.conv1d(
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
        self.weights.shape()[2]
    }

    pub fn kernel(&self) -> usize {
        self.weights.shape()[0]
    }

    /// Output steps for a sequence of `steps`.
    pub fn output_steps(&self, steps: usize) -> usize {
        (steps + 2 * self.padding - self.kernel()) / self.stride + 1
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
    /// Panics if `channels` or `size` is 0.
    pub fn new(channels: usize, size: usize) -> Self {
        assert!(channels > 0, "pooling needs at least 1 channel");
        assert!(size > 0, "pooling window must be at least 1 step");
        Self { channels, size }
    }

    pub fn forward(&self, inputs: &Tensor) -> Tensor {
        as_rows(as_sequences(inputs, self.channels).max_pool1d(self.size))
    }
}
