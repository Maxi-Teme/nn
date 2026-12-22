use crate::Float;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::autograd::{AsMatrix, Tensor, no_grad};
use crate::data::{batches, select_rows};
use crate::{Layer, Loss, NNError, Optimizer};

/// A stack of layers trained end to end.
///
/// Defaults: categorical cross-entropy loss and SGD with a learning rate of
/// [`DEFAULT_LEARNING_RATE`](crate::optimizer::DEFAULT_LEARNING_RATE).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Sequential {
    layers: Vec<Layer>,
    loss_fn: Loss,
    optimizer: Optimizer,
}

impl Sequential {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_layer(&mut self, layer: Layer) -> &mut Self {
        self.layers.push(layer);
        self
    }

    pub fn set_loss_fn(&mut self, loss_fn: Loss) -> &mut Self {
        self.loss_fn = loss_fn;
        self
    }

    pub fn set_optimizer(&mut self, optimizer: Optimizer) -> &mut Self {
        self.optimizer = optimizer;
        self
    }

    pub fn optimizer(&self) -> &Optimizer {
        &self.optimizer
    }

    pub fn learning_rate(&self) -> Float {
        self.optimizer.learning_rate()
    }

    pub fn set_learning_rate(&mut self, learning_rate: Float) -> &mut Self {
        self.optimizer.set_learning_rate(learning_rate);
        self
    }

    /// Runs one forward and backward pass over all of `inputs` and updates
    /// the parameters once. Returns the loss before the update.
    pub fn fit(
        &mut self,
        inputs: &Array2<Float>,
        labels: &Array2<Float>,
    ) -> Result<Float, NNError> {
        self.check_labels(inputs, labels)?;
        Ok(self.fit_unchecked(inputs.clone(), labels))
    }

    /// Trains for one epoch: shuffles the samples and calls [`Self::fit`] on
    /// consecutive batches of `batch_size` (the last batch may be smaller).
    /// Returns the mean training loss over the epoch's batches.
    pub fn fit_epoch(
        &mut self,
        inputs: &Array2<Float>,
        labels: &Array2<Float>,
        batch_size: usize,
    ) -> Result<Float, NNError> {
        if batch_size == 0 {
            return Err(NNError::ZeroBatchSize);
        }
        self.check_labels(inputs, labels)?;

        let mut total = 0.0;
        for batch in batches(inputs.nrows(), batch_size, true) {
            let x_batch = select_rows(inputs, &batch);
            let y_batch = select_rows(labels, &batch);
            total +=
                self.fit_unchecked(x_batch, &y_batch) * batch.len() as Float;
        }

        Ok(total / inputs.nrows().max(1) as Float)
    }

    pub fn predict(
        &self,
        inputs: &Array2<Float>,
    ) -> Result<Array2<Float>, NNError> {
        self.check_inputs(inputs)?;
        Ok(self.predict_unchecked(inputs.clone()))
    }

    /// Mean loss of the model's predictions for `inputs`.
    pub fn loss(
        &self,
        inputs: &Array2<Float>,
        targets: &Array2<Float>,
    ) -> Result<Float, NNError> {
        self.check_labels(inputs, targets)?;
        let predictions = self.predict_unchecked(inputs.clone());
        Ok(self.loss_fn.mean_loss(&predictions, targets))
    }

    /// Fraction of samples whose predicted class matches the target class.
    pub fn accuracy(
        &self,
        inputs: &Array2<Float>,
        targets: &Array2<Float>,
    ) -> Result<Float, NNError> {
        self.check_labels(inputs, targets)?;
        let predictions = self.predict_unchecked(inputs.clone());
        Ok(self.loss_fn.accuracy(&predictions, targets))
    }

    pub fn load(filepath: impl AsRef<Path>) -> Result<Self, NNError> {
        let reader = BufReader::new(File::open(filepath)?);
        Ok(serde_json::from_reader(reader)?)
    }

    pub fn save(&self, filepath: impl AsRef<Path>) -> Result<(), NNError> {
        let writer = BufWriter::new(File::create(filepath)?);
        Ok(serde_json::to_writer(writer, self)?)
    }

    /// The layers, in order.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// All trainable tensors of all layers, in layer order.
    pub fn params(&self) -> Vec<Tensor> {
        self.layers.iter().flat_map(Layer::params).collect()
    }

    /// One training step: forward pass, loss, backward pass, update.
    /// Returns the loss.
    fn fit_unchecked(
        &mut self,
        inputs: Array2<Float>,
        labels: &Array2<Float>,
    ) -> Float {
        // Forward: build the graph from the inputs to the loss.
        let mut output = Tensor::new(inputs);
        for layer in &self.layers {
            output = layer.forward(&output, true);
        }
        let loss = self.loss_fn.forward(&output, &Tensor::new(labels.clone()));

        // Backward: autograd fills in the gradient of every parameter.
        let params = self.params();
        for param in &params {
            param.zero_grad();
        }
        loss.backward();

        // Update: the optimizer moves every parameter against its gradient.
        self.optimizer.step(&params);
        loss.item()
    }

    fn predict_unchecked(&self, inputs: Array2<Float>) -> Array2<Float> {
        no_grad(|| {
            let mut output = Tensor::new(inputs);
            for layer in &self.layers {
                output = layer.forward(&output, false);
            }
            output.value().matrix().to_owned()
        })
    }

    /// Checks that the model has layers, that their sizes chain up, and that
    /// `inputs` is finite and fits the first layer. Returns the number of
    /// output columns.
    fn check_inputs(&self, inputs: &Array2<Float>) -> Result<usize, NNError> {
        if self.layers.is_empty() {
            return Err(NNError::EmptyModel);
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(NNError::NonFinite { what: "inputs" });
        }

        let mut width = inputs.ncols();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(expected) = layer.n_inputs()
                && expected != width
            {
                return Err(NNError::ShapeMismatch {
                    what: if i == 0 {
                        "input columns"
                    } else {
                        "layer input size"
                    },
                    expected: format!("{expected} (layer {i})"),
                    actual: width.to_string(),
                });
            }
            width = layer.n_outputs(width);
        }

        Ok(width)
    }

    /// [`Self::check_inputs`] plus: `labels` is finite and has one row per
    /// input and one column per model output.
    fn check_labels(
        &self,
        inputs: &Array2<Float>,
        labels: &Array2<Float>,
    ) -> Result<(), NNError> {
        let n_outputs = self.check_inputs(inputs)?;

        if !labels.iter().all(|v| v.is_finite()) {
            return Err(NNError::NonFinite { what: "labels" });
        }
        if labels.dim() != (inputs.nrows(), n_outputs) {
            return Err(NNError::ShapeMismatch {
                what: "labels shape",
                expected: format!("({}, {n_outputs})", inputs.nrows()),
                actual: format!("{:?}", labels.dim()),
            });
        }

        Ok(())
    }
}
