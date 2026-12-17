use ndarray::{Array1, Array2, Axis};
use ndarray_rand::rand::seq::SliceRandom;
use nn::conversions::one_hot_encode;
use nn::{Layer, Loss, Model, Sequential};

/// Inputs and one-hot encoded labels.
type Dataset = (Array2<f64>, Array2<f64>);

pub fn load_mnist_dataset() -> (Dataset, Dataset) {
    let image_size = 28 * 28;

    let x_train_raw: Vec<f64> =
        mnist_read::read_data("data/mnist/train-images.idx3-ubyte")
            .into_iter()
            .map(|d| d as f64 / 255.0)
            .collect();

    let y_train_raw: Vec<f64> =
        mnist_read::read_labels("data/mnist/train-labels.idx1-ubyte")
            .into_iter()
            .map(|l| l as f64)
            .collect();

    let x_test_raw: Vec<f64> =
        mnist_read::read_data("data/mnist/t10k-images.idx3-ubyte")
            .into_iter()
            .map(|d| d as f64 / 255.0)
            .collect();

    let y_test_raw: Vec<f64> =
        mnist_read::read_labels("data/mnist/t10k-labels.idx1-ubyte")
            .into_iter()
            .map(|l| l as f64)
            .collect();

    let x_train: Array2<f64> = Array2::from_shape_vec(
        (x_train_raw.len() / image_size, image_size),
        x_train_raw,
    )
    .unwrap();

    let y_train = one_hot_encode(Array1::<f64>::from_vec(y_train_raw));

    println!(
        "\nx_train: {:?}, y_train: {:?}",
        x_train.shape(),
        y_train.shape()
    );

    let x_test: Array2<f64> = Array2::from_shape_vec(
        (x_test_raw.len() / image_size, image_size),
        x_test_raw,
    )
    .unwrap();

    let y_test = one_hot_encode(Array1::<f64>::from_vec(y_test_raw));

    println!(
        "x_test: {:?}, y_test: {:?}\n",
        x_test.shape(),
        y_test.shape()
    );

    ((x_train, y_train), (x_test, y_test))
}

fn main() {
    let epochs = 20;
    let batch_size = 10000;
    let learning_rate = 0.1;

    let ((x_train, y_train), (x_test, y_test)) = load_mnist_dataset();

    let mut model = Sequential::new();
    model.add_layer(Layer::new_dense(
        x_train.ncols(),
        800,
        Some(learning_rate),
    ));
    model.add_layer(Layer::new_relu());
    model.add_layer(Layer::new_dropout(800, 1, 10));
    model.add_layer(Layer::new_dense(
        800,
        y_train.ncols(),
        Some(learning_rate),
    ));
    model.set_loss_fn(Loss::new_scce());

    let n_samples = x_train.nrows();
    let number_of_batches = n_samples.div_ceil(batch_size);

    println!("Training data has {n_samples} datapoints.\n");
    println!(
        "Will train {epochs} epochs each with {number_of_batches} batches \
         of size {batch_size}"
    );

    let mut rng = ndarray_rand::rand::rng();
    let mut indices: Vec<usize> = (0..n_samples).collect();

    for e in 0..epochs {
        println!("\nEpoch: {}", e + 1);

        indices.shuffle(&mut rng);

        // The last batch may be smaller than `batch_size`.
        for (i, batch) in indices.chunks(batch_size).enumerate() {
            let x_batch = x_train.select(Axis(0), batch);
            let y_batch = y_train.select(Axis(0), batch);

            model.fit(&x_batch, &y_batch);

            println!(
                "[{}/{}]: loss: {:.4} acc: {:.4}",
                i * batch_size + batch.len(),
                n_samples,
                model.loss(&x_batch, &y_batch),
                model.accuracy(&x_batch, &y_batch),
            );
        }
    }

    std::fs::create_dir_all("data/models").unwrap();
    model.save("data/models/mnist.json").unwrap();

    let loaded_model = Sequential::load("data/models/mnist.json").unwrap();

    println!(
        "\nloaded model on test set: loss: {:.4} acc: {:.4}",
        loaded_model.loss(&x_test, &y_test),
        loaded_model.accuracy(&x_test, &y_test),
    );
}
