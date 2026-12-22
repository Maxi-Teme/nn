//! Layers for [`Sequential`](crate::Sequential).
//!
//! A layer is only its forward computation, written with
//! [`Tensor`] operations. The backward pass is derived by
//! [autograd](crate::autograd), so there is no `backward` method to write
//! or get wrong.

use crate::Float;
use ndarray::Array2;
use ndarray_rand::RandomExt;
use ndarray_rand::rand::Rng;
use ndarray_rand::rand_distr::Uniform;
use serde::{Deserialize, Serialize};

use crate::autograd::Tensor;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub enum Layer {
    Dense(Dense),
    Dropout(Dropout),
    ReLU(ReLU),
    Softmax(Softmax),
}

impl Layer {
    pub fn new_dense(n_inputs: usize, size: usize) -> Self {
        Self::Dense(Dense::new(n_inputs, size))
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
            Self::Dropout(dropout) => dropout.forward(inputs, training),
            Self::ReLU(_) => inputs.relu(),
            Self::Softmax(_) => inputs.softmax(),
        }
    }

    /// The trainable tensors of this layer.
    pub fn params(&self) -> Vec<Tensor> {
        match self {
            Self::Dense(dense) => dense.params(),
            Self::Dropout(_) | Self::ReLU(_) | Self::Softmax(_) => vec![],
        }
    }

    /// Number of input columns the layer requires, if it is fixed.
    pub fn n_inputs(&self) -> Option<usize> {
        match self {
            Self::Dense(dense) => Some(dense.n_inputs()),
            Self::Dropout(dropout) => Some(dropout.n_inputs),
            Self::ReLU(_) | Self::Softmax(_) => None,
        }
    }

    /// Number of output columns for `n_inputs` input columns.
    pub fn n_outputs(&self, n_inputs: usize) -> usize {
        match self {
            Self::Dense(dense) => dense.n_outputs(),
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
        let weights = Array2::random(
            (n_inputs, size),
            Uniform::new_inclusive(-bound, bound).expect("finite bound"),
        );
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
        let mut rng = ndarray_rand::rand::rng();

        ndarray::ArrayD::from_shape_simple_fn(shape, || {
            if rng.random_ratio(numerator, denominator) {
                0.0
            } else {
                keep_scale
            }
        })
    }
}

/// Rectified linear activation: `max(x, 0)`.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ReLU;

/// Softmax activation over every row.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Softmax;
