use std::fs::File;
use std::path::Path;

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::{Layer, Loss, NNError};

pub trait Model {
    fn load(filepath: impl AsRef<Path>) -> Result<Box<Self>, NNError>;

    fn fit(&mut self, inputs: &Array2<f64>, labels: &Array2<f64>);

    fn predict(&self, inputs: &Array2<f64>) -> Array2<f64>;

    fn loss(&self, inputs: &Array2<f64>, targets: &Array2<f64>) -> f64;

    fn accuracy(&self, inputs: &Array2<f64>, targets: &Array2<f64>) -> f64;

    fn save(&self, filepath: impl AsRef<Path>) -> Result<(), NNError>;
}

/// Sequential model with default learning rate of 0.1
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Sequential {
    layers: Vec<Layer>,
    loss_fn: Loss,
}

impl Sequential {
    pub fn new() -> Self {
        Self {
            layers: vec![],
            loss_fn: Loss::new_cce(),
        }
    }

    pub fn add_layer(&mut self, layer: Layer) -> &mut Self {
        self.layers.push(layer);
        self
    }

    pub fn set_loss_fn(&mut self, loss_fn: Loss) {
        self.loss_fn = loss_fn;
    }

    pub fn set_learning_rate(&mut self, learning_rate: f64) {
        for l in self.layers.iter_mut() {
            match l {
                Layer::Dense(dense) => dense.set_learning_rate(learning_rate),
                Layer::Dropout(_) => {}
                Layer::ReLU(_) => {}
                Layer::Softmax(_) => {}
            }
        }
    }
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for Sequential {
    fn fit(&mut self, inputs: &Array2<f64>, labels: &Array2<f64>) {
        assert!(
            !self.layers.is_empty(),
            "Expected Sequential model to have at least one layer"
        );
        assert!(inputs.iter().all(|i| !i.is_nan() && !i.is_infinite()));
        assert!(labels.iter().all(|i| !i.is_nan() && !i.is_infinite()));

        //
        // forward
        let mut last_output = inputs.clone();

        for l in self.layers.iter_mut() {
            last_output = l.forward(last_output);
        }

        //
        // backward
        let mut partial_deriv = self.loss_fn.backward(&last_output, labels);

        for l in self.layers.iter_mut().rev() {
            partial_deriv = l.backward(&partial_deriv);
        }
    }

    fn predict(&self, inputs: &Array2<f64>) -> Array2<f64> {
        let mut last_output = inputs.clone();

        for l in self.layers.iter() {
            last_output = l.predict(last_output);
        }

        last_output
    }

    fn loss(&self, inputs: &Array2<f64>, targets: &Array2<f64>) -> f64 {
        self.loss_fn.mean_loss(&self.predict(inputs), targets)
    }

    fn accuracy(&self, inputs: &Array2<f64>, targets: &Array2<f64>) -> f64 {
        self.loss_fn.accuracy(&self.predict(inputs), targets)
    }

    fn load(filepath: impl AsRef<Path>) -> Result<Box<Self>, NNError> {
        let file = File::open(filepath).map_err(NNError::FileSystem)?;
        let model: Self =
            serde_json::from_reader(&file).map_err(NNError::Serde)?;

        Ok(Box::new(model))
    }

    fn save(&self, filepath: impl AsRef<Path>) -> Result<(), NNError> {
        let file = File::create(filepath).map_err(NNError::FileSystem)?;

        serde_json::to_writer(&file, &self).map_err(NNError::Serde)
    }
}

#[cfg(test)]
mod test {
    use crate::{Layer, Loss, Model};

    use super::Sequential;

    #[test]
    fn save_load_model_test() {
        let mut model = Sequential::new();
        model.add_layer(Layer::new_dense(2, 4, Some(0.1)));
        model.add_layer(Layer::new_relu());
        model.add_layer(Layer::new_dense(4, 4, Some(0.1)));
        model.add_layer(Layer::new_softmax());
        model.add_layer(Layer::new_dropout(4, 9, 10));
        model.set_loss_fn(Loss::new_scce());

        let path = std::env::temp_dir().join(format!(
            "nn-save_load_model_test-{}.json",
            std::process::id()
        ));

        model.save(&path).unwrap();

        let mut loaded_model = Sequential::load(&path).unwrap();
        loaded_model.set_learning_rate(0.05);

        // Saving the loaded model again must round-trip as well.
        loaded_model.save(&path).unwrap();
        let reloaded_model = Sequential::load(&path).unwrap();
        std::fs::remove_file(&path).ok();

        let inputs = ndarray::array![[0.5, -1.0], [2.0, 0.25]];
        assert_eq!(loaded_model.predict(&inputs), model.predict(&inputs));
        assert_eq!(reloaded_model.predict(&inputs), model.predict(&inputs));
    }
}
