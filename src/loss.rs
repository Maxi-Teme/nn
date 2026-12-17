use serde::{Deserialize, Serialize};

use ndarray::Array2;

use crate::functions::{
    accuracy, cce_grad, cce_mean, softmax, softmax_and_cce_grad,
};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub enum Loss {
    /// The alias keeps model files saved under the old misspelled name
    /// loadable.
    #[serde(alias = "CategoricalCrossEntorpy")]
    CategoricalCrossEntropy(CategoricalCrossEntropy),
    SoftmaxAndCategoricalCrossEntropy(SoftmaxAndCategoricalCrossEntropy),
}

impl Default for Loss {
    fn default() -> Self {
        Self::new_cce()
    }
}

impl Loss {
    pub fn new_cce() -> Self {
        Self::CategoricalCrossEntropy(CategoricalCrossEntropy)
    }

    pub fn new_scce() -> Self {
        Self::SoftmaxAndCategoricalCrossEntropy(
            SoftmaxAndCategoricalCrossEntropy,
        )
    }

    pub fn mean_loss(
        &self,
        predictions: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> f64 {
        match self {
            Self::CategoricalCrossEntropy(cce) => {
                cce.mean_loss(predictions, targets)
            }
            Self::SoftmaxAndCategoricalCrossEntropy(scce) => {
                scce.mean_loss(predictions, targets)
            }
        }
    }

    pub fn accuracy(
        &self,
        predictions: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> f64 {
        match self {
            Self::CategoricalCrossEntropy(cce) => {
                cce.accuracy(predictions, targets)
            }
            Self::SoftmaxAndCategoricalCrossEntropy(scce) => {
                scce.accuracy(predictions, targets)
            }
        }
    }

    pub fn backward(
        &self,
        dvalues: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> Array2<f64> {
        match self {
            Self::CategoricalCrossEntropy(cce) => {
                cce.backward(dvalues, targets)
            }
            Self::SoftmaxAndCategoricalCrossEntropy(scce) => {
                scce.backward(dvalues, targets)
            }
        }
    }
}

trait LossFn {
    fn mean_loss(
        &self,
        predictions: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> f64;

    fn accuracy(&self, predictions: &Array2<f64>, targets: &Array2<f64>)
    -> f64;

    fn backward(
        &self,
        dvalues: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> Array2<f64>;
}

/// Categorical cross entropy loss layer
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CategoricalCrossEntropy;

impl LossFn for CategoricalCrossEntropy {
    fn mean_loss(
        &self,
        predictions: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> f64 {
        cce_mean(predictions, targets)
    }

    fn accuracy(
        &self,
        predictions: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> f64 {
        accuracy(predictions, targets)
    }

    fn backward(
        &self,
        dvalues: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> Array2<f64> {
        cce_grad(dvalues, targets)
    }
}

/// Softmax activation and categorical cross entropy loss layer
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SoftmaxAndCategoricalCrossEntropy;

impl LossFn for SoftmaxAndCategoricalCrossEntropy {
    fn mean_loss(
        &self,
        predictions: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> f64 {
        cce_mean(&softmax(predictions), targets)
    }

    fn accuracy(
        &self,
        predictions: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> f64 {
        accuracy(&softmax(predictions), targets)
    }

    fn backward(
        &self,
        last_output: &Array2<f64>,
        targets: &Array2<f64>,
    ) -> Array2<f64> {
        softmax_and_cce_grad(&softmax(last_output), targets)
    }
}
