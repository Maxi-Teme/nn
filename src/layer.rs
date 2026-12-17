use serde::{Deserialize, Serialize};

use ndarray::{Array1, Array2, Axis};
use ndarray_rand::RandomExt;
use ndarray_rand::rand::Rng;
use ndarray_rand::rand_distr::Uniform;

use crate::functions::{relu, relu_grad, softmax, softmax_grad};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub enum Layer {
    /// Boxed because it is much larger than the other variants.
    Dense(Box<Dense>),
    Dropout(Dropout),
    ReLU(ReLU),
    Softmax(Softmax),
}

impl Layer {
    pub fn new_dense(n_inputs: usize, size: usize) -> Self {
        Self::Dense(Box::new(Dense::new(n_inputs, size)))
    }

    pub fn new_dropout(
        n_inputs: usize,
        numerator: u32,
        denominator: u32,
    ) -> Self {
        Self::Dropout(Dropout::new(n_inputs, numerator, denominator))
    }

    pub fn new_relu() -> Self {
        Self::ReLU(ReLU::new())
    }

    pub fn new_softmax() -> Self {
        Self::Softmax(Softmax::new())
    }

    pub fn forward(&mut self, inputs: Array2<f64>) -> Array2<f64> {
        match self {
            Self::Dense(dense) => dense.forward(inputs),
            Self::Dropout(dropout) => dropout.forward(inputs),
            Self::ReLU(relu) => relu.forward(inputs),
            Self::Softmax(softmax) => softmax.forward(inputs),
        }
    }

    pub fn backward(&mut self, dvalues: &Array2<f64>) -> Array2<f64> {
        match self {
            Self::Dense(dense) => dense.backward(dvalues),
            Self::Dropout(dropout) => dropout.backward(dvalues),
            Self::ReLU(relu) => relu.backward(dvalues),
            Self::Softmax(softmax) => softmax.backward(dvalues),
        }
    }

    pub fn predict(&self, inputs: Array2<f64>) -> Array2<f64> {
        match self {
            Self::Dense(dense) => dense.predict(inputs),
            Self::Dropout(dropout) => dropout.predict(inputs),
            Self::ReLU(relu) => relu.predict(inputs),
            Self::Softmax(softmax) => softmax.predict(inputs),
        }
    }

    /// Number of input columns the layer requires, if it is fixed.
    pub fn n_inputs(&self) -> Option<usize> {
        match self {
            Self::Dense(dense) => Some(dense.weights.nrows()),
            Self::Dropout(dropout) => Some(dropout.n_inputs),
            Self::ReLU(_) | Self::Softmax(_) => None,
        }
    }

    /// Number of output columns for `n_inputs` input columns.
    pub fn n_outputs(&self, n_inputs: usize) -> usize {
        match self {
            Self::Dense(dense) => dense.weights.ncols(),
            Self::Dropout(_) | Self::ReLU(_) | Self::Softmax(_) => n_inputs,
        }
    }
}

trait Layerable {
    fn forward(&mut self, inputs: Array2<f64>) -> Array2<f64>;

    fn backward(&mut self, dvalues: &Array2<f64>) -> Array2<f64>;

    fn predict(&self, inputs: Array2<f64>) -> Array2<f64>;
}

/// dense network layer with weights and biases
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Dense {
    weights: Array2<f64>,
    biases: Array1<f64>,

    #[serde(skip)]
    last_inputs: Array2<f64>,
    #[serde(skip)]
    dweights: Array2<f64>,
    #[serde(skip)]
    dbiases: Array1<f64>,
}

impl Dense {
    pub fn new(n_inputs: usize, size: usize) -> Self {
        Self {
            weights: Array2::<f64>::random(
                (n_inputs, size),
                Uniform::new(-1.0, 1.0).unwrap(),
            ),
            biases: Array1::<f64>::zeros(size),

            last_inputs: Array2::<f64>::zeros((0, 0)),
            dweights: Array2::<f64>::zeros((0, 0)),
            dbiases: Array1::<f64>::zeros(0),
        }
    }

    /// Parameters together with their gradients from the last `backward`:
    /// `(weights, dweights, biases, dbiases)`.
    pub(crate) fn params_and_grads(
        &mut self,
    ) -> (
        &mut Array2<f64>,
        &Array2<f64>,
        &mut Array1<f64>,
        &Array1<f64>,
    ) {
        (
            &mut self.weights,
            &self.dweights,
            &mut self.biases,
            &self.dbiases,
        )
    }
}

impl Layerable for Dense {
    fn forward(&mut self, inputs: Array2<f64>) -> Array2<f64> {
        self.last_inputs = inputs;

        self.last_inputs.dot(&self.weights) + &self.biases
    }

    fn backward(&mut self, dvalues: &Array2<f64>) -> Array2<f64> {
        self.dweights = self.last_inputs.t().dot(dvalues);
        self.dbiases = dvalues.sum_axis(Axis(0));

        dvalues.dot(&self.weights.t())
    }

    fn predict(&self, inputs: Array2<f64>) -> Array2<f64> {
        inputs.dot(&self.weights) + &self.biases
    }
}

/// Inverted dropout layer.
///
/// During training every input is zeroed with probability
/// `p = numerator / denominator` and the surviving inputs are scaled by
/// `1 / (1 - p)`, so the expected activation stays the same. At inference
/// (`predict`) the layer is therefore the identity.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Dropout {
    n_inputs: usize,
    frac: (u32, u32),

    /// Mask of the last forward pass, one entry per input element.
    #[serde(skip)]
    mask: Array2<f64>,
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
            mask: Array2::zeros((0, 0)),
        }
    }

    fn new_mask(&self, shape: (usize, usize)) -> Array2<f64> {
        let (numerator, denominator) = self.frac;
        let keep_scale =
            f64::from(denominator) / f64::from(denominator - numerator);
        let mut rng = ndarray_rand::rand::rng();

        Array2::from_shape_simple_fn(shape, || {
            if rng.random_ratio(numerator, denominator) {
                0.0
            } else {
                keep_scale
            }
        })
    }
}

impl Layerable for Dropout {
    fn forward(&mut self, inputs: Array2<f64>) -> Array2<f64> {
        assert_eq!(
            inputs.ncols(),
            self.n_inputs,
            "Dropout layer expected {} inputs",
            self.n_inputs
        );
        self.mask = self.new_mask(inputs.dim());

        inputs * &self.mask
    }

    fn backward(&mut self, dvalues: &Array2<f64>) -> Array2<f64> {
        dvalues * &self.mask
    }

    fn predict(&self, inputs: Array2<f64>) -> Array2<f64> {
        inputs
    }
}

/// rectified linear activation function layer
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ReLU {
    #[serde(skip)]
    last_inputs: Array2<f64>,
}

impl ReLU {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Layerable for ReLU {
    fn forward(&mut self, inputs: Array2<f64>) -> Array2<f64> {
        self.last_inputs = inputs;

        relu(&self.last_inputs)
    }

    fn backward(&mut self, dvalues: &Array2<f64>) -> Array2<f64> {
        relu_grad(&self.last_inputs, dvalues)
    }

    fn predict(&self, inputs: Array2<f64>) -> Array2<f64> {
        relu(&inputs)
    }
}

/// Softmax activation function layer
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Softmax {
    /// Softmax outputs of the last forward pass; the Jacobian is built from
    /// these, not from the inputs.
    #[serde(skip)]
    last_outputs: Array2<f64>,
}

impl Softmax {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Layerable for Softmax {
    fn forward(&mut self, inputs: Array2<f64>) -> Array2<f64> {
        self.last_outputs = softmax(&inputs);

        self.last_outputs.clone()
    }

    fn backward(&mut self, dvalues: &Array2<f64>) -> Array2<f64> {
        softmax_grad(&self.last_outputs, dvalues)
    }

    fn predict(&self, inputs: Array2<f64>) -> Array2<f64> {
        softmax(&inputs)
    }
}
