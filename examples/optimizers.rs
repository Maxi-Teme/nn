//! Compares optimizers and a learning-rate schedule on the same task.
//!
//! cargo run --release --example optimizers
//!
//! Every run trains the same network from the same starting weights on the
//! spiral data, in shuffled mini-batches of 32, for the same number of
//! steps. Only the optimizer differs.

use nn::data::{one_hot, spiral};
use nn::random::set_seed;
use nn::schedule::Schedule;
use nn::{Dense, Error, Optimizer, ReLU, Sequential};

const EPOCHS: usize = 300;
const BATCH_SIZE: usize = 32;

fn main() -> Result<(), Error> {
    set_seed(0);
    let (x, labels) = spiral(100, 3);
    let y = one_hot(&labels, 3)?;
    let steps_per_epoch = x.nrows().div_ceil(BATCH_SIZE);
    let total_steps = EPOCHS * steps_per_epoch;

    let mut initial = Sequential::new();
    initial
        .add(Dense::new(2, 64))
        .add(ReLU)
        .add(Dense::new(64, 64))
        .add(ReLU)
        .add(Dense::new(64, 3));

    let runs = [
        ("SGD lr 0.1", Optimizer::sgd(0.1), None),
        (
            "SGD + momentum 0.9",
            Optimizer::sgd_momentum(0.1, 0.9),
            None,
        ),
        ("Adam lr 0.005", Optimizer::adam(0.005), None),
        (
            "Adam + warmup/cosine",
            Optimizer::adam(0.0),
            Some(Schedule::warmup_cosine(
                0.01,
                total_steps / 20,
                total_steps,
                1e-4,
            )),
        ),
    ];

    println!(
        "{:<22} {:>10} {:>10} {:>10}",
        "", "epoch 30", "epoch 100", "epoch 300"
    );
    for (name, optimizer, schedule) in runs {
        // `clone` gives every run its own copy of the same initial weights.
        let mut model = initial.clone();
        model.set_optimizer(optimizer);

        let mut step = 0;
        let mut row = format!("{name:<22}");
        for epoch in 1..=EPOCHS {
            if let Some(schedule) = &schedule {
                // The schedule is per step; train_epoch takes many steps,
                // so set the rate for the middle of this epoch.
                model
                    .optimizer_mut()
                    .set_learning_rate(schedule.at(step + steps_per_epoch / 2));
            }
            model.train_epoch(&x, &y, BATCH_SIZE)?;
            step += steps_per_epoch;

            if [30, 100, 300].contains(&epoch) {
                let loss = model.loss(&x, &y)?;
                row += &format!(" {loss:>10.4}");
            }
        }
        println!("{row}   accuracy {:.1} %", 100.0 * model.accuracy(&x, &y)?);
    }
    println!("\n(numbers are the training loss; lower is better)");

    Ok(())
}
