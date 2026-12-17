use nn::conversions::one_hot_encode;
use nn::helpers;
use nn::{Layer, Loss, Optimizer, Sequential};

fn main() -> Result<(), nn::NNError> {
    let n_epochs = 10000;
    let initial_learning_rate = 1.0;

    let n_inputs = 2;
    let hidden_layer_size = 64;
    let n_outputs = 3;

    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_dense(n_inputs, hidden_layer_size))
        .add_layer(Layer::new_relu())
        .add_layer(Layer::new_dense(hidden_layer_size, hidden_layer_size))
        .add_layer(Layer::new_relu())
        .add_layer(Layer::new_dense(hidden_layer_size, n_outputs));
    model
        .set_loss_fn(Loss::new_scce())
        .set_optimizer(Optimizer::sgd(initial_learning_rate));

    let (x, y) = helpers::spiral_data(100, 3);
    let y = one_hot_encode(y)?;

    for e in 1..=n_epochs {
        model.fit(&x, &y)?;

        if e % 200 == 0 {
            println!("\nepoch {e}/{n_epochs}");
            println!("loss: {}", model.loss(&x, &y)?);
            println!("acc: {}", model.accuracy(&x, &y)?);

            let decayed = model.learning_rate() * 0.9;
            model.set_learning_rate(decayed);
        }
    }

    Ok(())
}
