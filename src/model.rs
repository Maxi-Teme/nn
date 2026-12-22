use crate::Float;
use std::path::Path;

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::autograd::{AsMatrix, Tensor, no_grad};
use crate::data::{batches, select_rows};
use crate::functions::accuracy;
use crate::optimizer::clip_grad_norm;
use crate::{Error, Layer, Loss, Optimizer};

/// A stack of layers trained end to end: the output of each layer is the
/// input of the next.
///
/// It takes and returns one row per sample (see [`Layer`] for how rows
/// hold images and sequences). The methods that take data check it first
/// and return an [`Error`] if it does not fit the model.
///
/// Defaults: [`Loss::SoftmaxCrossEntropy`], [`Optimizer::adam`] with a
/// learning rate of `1e-3`, no gradient clipping.
///
/// ```
/// use nn::{Dense, Loss, ReLU, Sequential};
///
/// let mut model = Sequential::new();
/// model
///     .add(Dense::new(2, 16))
///     .add(ReLU)
///     .add(Dense::new(16, 1))
///     .set_loss(Loss::MeanSquaredError);
/// let x = ndarray::array![[0.0, 1.0], [1.0, 0.0]];
/// let y = ndarray::array![[1.0], [-1.0]];
/// let loss = model.train_epoch(&x, &y, 2).unwrap();
/// assert!(loss.is_finite());
/// ```
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Sequential {
    layers: Vec<Layer>,
    loss: Loss,
    optimizer: Optimizer,
    max_grad_norm: Option<Float>,
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Sequential {
    /// A model without layers; see the defaults above.
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            loss: Loss::default(),
            optimizer: Optimizer::adam(1e-3),
            max_grad_norm: None,
        }
    }

    /// Appends a layer: anything that converts into a [`Layer`], such as
    /// a [`Dense`](crate::Dense) or [`ReLU`](crate::ReLU).
    pub fn add(&mut self, layer: impl Into<Layer>) -> &mut Self {
        self.layers.push(layer.into());
        self
    }

    pub fn set_loss(&mut self, loss: Loss) -> &mut Self {
        self.loss = loss;
        self
    }

    /// Replaces the optimizer, and with it the optimizer's memory.
    pub fn set_optimizer(&mut self, optimizer: Optimizer) -> &mut Self {
        self.optimizer = optimizer;
        self
    }

    /// Clips the gradients of every training step to this total length
    /// (see [`clip_grad_norm`]), or not at all with `None`. `Some(1.0)` is
    /// common for recurrent layers, whose gradients can grow over many
    /// steps.
    pub fn set_max_grad_norm(&mut self, max_norm: Option<Float>) -> &mut Self {
        self.max_grad_norm = max_norm;
        self
    }

    pub fn loss_function(&self) -> Loss {
        self.loss
    }

    pub fn optimizer(&self) -> &Optimizer {
        &self.optimizer
    }

    /// For changing the learning rate between steps, for example from a
    /// [`Schedule`](crate::schedule::Schedule).
    pub fn optimizer_mut(&mut self) -> &mut Optimizer {
        &mut self.optimizer
    }

    /// The layers, in order.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// All trainable tensors of all layers, in layer order.
    pub fn params(&self) -> Vec<Tensor> {
        self.layers.iter().flat_map(Layer::params).collect()
    }

    /// The number of trainable numbers.
    pub fn n_params(&self) -> usize {
        self.params().iter().map(Tensor::len).sum()
    }

    /// The number of output columns for input rows of `input_width`
    /// columns.
    ///
    /// # Errors
    ///
    /// [`Error::EmptyModel`] without layers, [`Error::ShapeMismatch`] if
    /// the rows do not fit the first layer or a layer's output does not
    /// fit the next.
    pub fn output_width(&self, input_width: usize) -> Result<usize, Error> {
        if self.layers.is_empty() {
            return Err(Error::EmptyModel);
        }
        self.layers.iter().enumerate().try_fold(
            input_width,
            |width, (i, layer)| {
                layer.output_width(width).map_err(|e| match e {
                    Error::ShapeMismatch {
                        expected, actual, ..
                    } => Error::ShapeMismatch {
                        what: if i == 0 {
                            "input columns"
                        } else {
                            "layer input columns"
                        },
                        expected: format!("{expected} (layer {i})"),
                        actual,
                    },
                    other => other,
                })
            },
        )
    }

    /// Runs the layers on a batch and records the graph for autograd, for
    /// training loops of your own. `training` switches on dropout.
    ///
    /// # Panics
    ///
    /// Panics if the rows do not fit the model; [`Self::output_width`]
    /// checks that beforehand.
    pub fn forward(&self, inputs: &Tensor, training: bool) -> Tensor {
        self.layers
            .iter()
            .fold(inputs.clone(), |x, layer| layer.forward(&x, training))
    }

    /// One training step on all of `inputs` at once: forward pass, loss,
    /// backward pass, gradient clipping (if set), update. Returns the loss
    /// before the update.
    pub fn train_step(
        &mut self,
        inputs: &Array2<Float>,
        targets: &Array2<Float>,
    ) -> Result<Float, Error> {
        self.check_targets(inputs, targets)?;
        Ok(self.train_step_unchecked(inputs.clone(), targets.clone()))
    }

    /// Trains for one epoch: shuffles the samples (with
    /// [`crate::random`]) and takes one [`Self::train_step`] per batch of
    /// `batch_size` (the last batch may be smaller). Returns the mean
    /// training loss over the epoch.
    pub fn train_epoch(
        &mut self,
        inputs: &Array2<Float>,
        targets: &Array2<Float>,
        batch_size: usize,
    ) -> Result<Float, Error> {
        if batch_size == 0 {
            return Err(Error::ZeroBatchSize);
        }
        self.check_targets(inputs, targets)?;

        let mut total = 0.0;
        for batch in batches(inputs.nrows(), batch_size, true) {
            let loss = self.train_step_unchecked(
                select_rows(inputs, &batch),
                select_rows(targets, &batch),
            );
            total += loss * batch.len() as Float;
        }
        Ok(total / inputs.nrows().max(1) as Float)
    }

    /// The model's output for `inputs`, without dropout.
    pub fn predict(
        &self,
        inputs: &Array2<Float>,
    ) -> Result<Array2<Float>, Error> {
        self.check_inputs(inputs)?;
        Ok(self.predict_unchecked(inputs))
    }

    /// Mean loss of the model's predictions for `inputs`.
    pub fn loss(
        &self,
        inputs: &Array2<Float>,
        targets: &Array2<Float>,
    ) -> Result<Float, Error> {
        self.check_targets(inputs, targets)?;
        let predictions = self.predict_unchecked(inputs);
        Ok(self.loss.mean_loss(&predictions, targets))
    }

    /// Fraction of samples whose highest output is the target class (the
    /// hot entry of a one-hot row). For classification only.
    pub fn accuracy(
        &self,
        inputs: &Array2<Float>,
        targets: &Array2<Float>,
    ) -> Result<Float, Error> {
        self.check_targets(inputs, targets)?;
        Ok(accuracy(&self.predict_unchecked(inputs), targets))
    }

    /// Writes the model in nn's binary format ([`crate::format`]): layers,
    /// loss and optimizer with its memory, so training can resume where
    /// it stopped. Call [`Optimizer::reset`] first to leave the memory
    /// out (Adam's is twice the size of the weights).
    pub fn save(&self, filepath: impl AsRef<Path>) -> Result<(), Error> {
        crate::format::save(self, filepath)
    }

    /// Reads a file written by [`Self::save`].
    pub fn load(filepath: impl AsRef<Path>) -> Result<Self, Error> {
        crate::format::load(filepath)
    }

    fn train_step_unchecked(
        &mut self,
        inputs: Array2<Float>,
        targets: Array2<Float>,
    ) -> Float {
        // Forward: build the graph from the inputs to the loss.
        let output = self.forward(&Tensor::new(inputs), true);
        let loss = self.loss.forward(&output, &Tensor::new(targets));

        // Backward: autograd fills in the gradient of every parameter.
        let params = self.params();
        for param in &params {
            param.zero_grad();
        }
        loss.backward();
        if let Some(max_norm) = self.max_grad_norm {
            clip_grad_norm(&params, max_norm);
        }

        // Update: the optimizer moves every parameter against its gradient.
        self.optimizer.step(&params);
        loss.item()
    }

    fn predict_unchecked(&self, inputs: &Array2<Float>) -> Array2<Float> {
        no_grad(|| {
            let output = self.forward(&Tensor::new(inputs.clone()), false);
            output.value().matrix().to_owned()
        })
    }

    /// Checks that `inputs` is finite and fits the model. Returns the
    /// number of output columns.
    fn check_inputs(&self, inputs: &Array2<Float>) -> Result<usize, Error> {
        let width = self.output_width(inputs.ncols())?;
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite { what: "inputs" });
        }
        Ok(width)
    }

    /// [`Self::check_inputs`] plus: `targets` is finite and has one row per
    /// input and one column per model output.
    fn check_targets(
        &self,
        inputs: &Array2<Float>,
        targets: &Array2<Float>,
    ) -> Result<(), Error> {
        let n_outputs = self.check_inputs(inputs)?;
        if !targets.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite { what: "targets" });
        }
        if targets.dim() != (inputs.nrows(), n_outputs) {
            return Err(Error::ShapeMismatch {
                what: "targets shape",
                expected: format!("({}, {n_outputs})", inputs.nrows()),
                actual: format!("{:?}", targets.dim()),
            });
        }
        Ok(())
    }
}
