//! The network of the book *Neural Networks from Scratch*, with
//! `Sequential`: spiral data, two hidden layers, plain SGD with a decaying
//! learning rate. `nnfs_manual` does the same with hand-written gradients.
//!
//! cargo run --release --example nnfs

use nn::data::{one_hot, spiral};
use nn::{Dense, Loss, Optimizer, ReLU, Sequential};

fn main() -> Result<(), nn::Error> {
    let n_epochs = 10000;
    let initial_learning_rate = 1.0;

    let n_inputs = 2;
    let hidden_layer_size = 64;
    let n_outputs = 3;

    let mut model = Sequential::new();
    model
        .add(Dense::new(n_inputs, hidden_layer_size))
        .add(ReLU)
        .add(Dense::new(hidden_layer_size, hidden_layer_size))
        .add(ReLU)
        .add(Dense::new(hidden_layer_size, n_outputs));
    model
        .set_loss(Loss::SoftmaxCrossEntropy)
        .set_optimizer(Optimizer::sgd(initial_learning_rate));

    let (x, labels) = spiral(100, n_outputs);
    let y = one_hot(&labels, n_outputs)?;

    for e in 1..=n_epochs {
        model.train_step(&x, &y)?;

        if e % 200 == 0 {
            println!("\nepoch {e}/{n_epochs}");
            println!("loss: {}", model.loss(&x, &y)?);
            println!("acc: {}", model.accuracy(&x, &y)?);

            let optimizer = model.optimizer_mut();
            optimizer.set_learning_rate(optimizer.learning_rate() * 0.9);
        }
    }

    Ok(())
}
