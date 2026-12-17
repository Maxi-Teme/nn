use ndarray::{Array1, Array2};
use nn::Float;
use nn::conversions::one_hot_encode;
use nn::{Layer, Loss, NNError, Optimizer, Sequential};

/// Inputs and one-hot encoded labels.
type Dataset = (Array2<Float>, Array2<Float>);

pub fn load_mnist_dataset() -> Result<(Dataset, Dataset), NNError> {
    let image_size = 28 * 28;

    let x_train_raw: Vec<Float> =
        mnist_read::read_data("data/mnist/train-images.idx3-ubyte")
            .into_iter()
            .map(|d| d as Float / 255.0)
            .collect();

    let y_train_raw: Vec<Float> =
        mnist_read::read_labels("data/mnist/train-labels.idx1-ubyte")
            .into_iter()
            .map(|l| l as Float)
            .collect();

    let x_test_raw: Vec<Float> =
        mnist_read::read_data("data/mnist/t10k-images.idx3-ubyte")
            .into_iter()
            .map(|d| d as Float / 255.0)
            .collect();

    let y_test_raw: Vec<Float> =
        mnist_read::read_labels("data/mnist/t10k-labels.idx1-ubyte")
            .into_iter()
            .map(|l| l as Float)
            .collect();

    let x_train: Array2<Float> = Array2::from_shape_vec(
        (x_train_raw.len() / image_size, image_size),
        x_train_raw,
    )
    .unwrap();

    let y_train = one_hot_encode(Array1::<Float>::from_vec(y_train_raw))?;

    println!(
        "\nx_train: {:?}, y_train: {:?}",
        x_train.shape(),
        y_train.shape()
    );

    let x_test: Array2<Float> = Array2::from_shape_vec(
        (x_test_raw.len() / image_size, image_size),
        x_test_raw,
    )
    .unwrap();

    let y_test = one_hot_encode(Array1::<Float>::from_vec(y_test_raw))?;

    println!(
        "x_test: {:?}, y_test: {:?}\n",
        x_test.shape(),
        y_test.shape()
    );

    Ok(((x_train, y_train), (x_test, y_test)))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let epochs = 20;
    let batch_size = 10000;
    let learning_rate = 0.1;

    let ((x_train, y_train), (x_test, y_test)) = load_mnist_dataset()?;

    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_dense(x_train.ncols(), 800))
        .add_layer(Layer::new_relu())
        .add_layer(Layer::new_dropout(800, 1, 10))
        .add_layer(Layer::new_dense(800, y_train.ncols()));
    model
        .set_loss_fn(Loss::new_scce())
        .set_optimizer(Optimizer::sgd(learning_rate));

    println!(
        "Training on {} samples for {epochs} epochs with batches of \
         {batch_size}",
        x_train.nrows()
    );

    for e in 1..=epochs {
        model.fit_epoch(&x_train, &y_train, batch_size)?;

        println!(
            "epoch {e}/{epochs}: loss: {:.4} acc: {:.4}",
            model.loss(&x_train, &y_train)?,
            model.accuracy(&x_train, &y_train)?,
        );
    }

    std::fs::create_dir_all("data/models")?;
    model.save("data/models/mnist.json")?;

    let loaded_model = Sequential::load("data/models/mnist.json")?;

    println!(
        "\nloaded model on test set: loss: {:.4} acc: {:.4}",
        loaded_model.loss(&x_test, &y_test)?,
        loaded_model.accuracy(&x_test, &y_test)?,
    );

    Ok(())
}
