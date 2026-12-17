use ndarray::{Array, Dimension};

pub mod conversions;
mod error;
pub mod functions;
pub mod helpers;
mod layer;
mod loss;
mod model;

pub use error::NNError;
pub use layer::{Dense, Dropout, Layer, ReLU, Softmax};
pub use loss::{
    CategoricalCrossEntropy, Loss, SoftmaxAndCategoricalCrossEntropy,
};
pub use model::{Model, Sequential};

pub fn clamp64<D: Dimension>(arr: &mut Array<f64, D>) {
    arr.map_inplace(|i| {
        if i.is_nan() {
            *i = 0.0
        } else if *i == f64::INFINITY {
            *i = f64::MAX
        } else if *i == f64::NEG_INFINITY {
            *i = f64::MIN
        }
    });
}

#[cfg(test)]
mod test {
    use ndarray::Array2;

    use crate::Layer;

    use super::{Model, Sequential};

    #[test]
    fn sequential_model_test() {
        let x_train = Array2::from_shape_vec(
            (4, 5),
            vec![
                1.0, 1.0, 1.0, 0.0, 2.0, 2.0, 2.0, 0.0, 3.0, 3.0, 3.0, 0.0,
                4.0, 4.0, 4.0, 0.0, 5.0, 5.0, 5.0, 0.0,
            ],
        )
        .unwrap();
        let y_train = Array2::from_shape_vec(
            (4, 2),
            vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0],
        )
        .unwrap();

        let mut model = Sequential::new();

        model.add_layer(Layer::new_dense(5, 10, None));
        model.add_layer(Layer::new_relu());
        model.add_layer(Layer::new_dense(10, 2, None));
        model.add_layer(Layer::new_softmax());

        model.fit(&x_train, &y_train);

        // model.test(&x_train, &y_train);
    }
}
