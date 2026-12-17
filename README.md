# nn

A small neural-network library in Rust, built on
[`ndarray`](https://crates.io/crates/ndarray). It started as a Rust take on
the book *Neural Networks from Scratch* by Harrison Kinsley (sentdex) and
Daniel Kukieła.

Pure Rust: no BLAS or other system libraries needed.

## What's in it

- `Sequential` model with `fit` (one full-batch step) and `fit_epoch`
  (shuffled mini-batches)
- Layers: `Dense`, `ReLU`, `Softmax`, `Dropout` (inverted dropout)
- Losses: categorical cross-entropy, and softmax combined with
  categorical cross-entropy (`Loss::new_scce`, faster and more stable)
- Optimizer: SGD
- Save and load models as JSON
- Helpers: one-hot encoding, spiral test data

## Example

```rust
use nn::conversions::one_hot_encode;
use nn::helpers::spiral_data;
use nn::{Layer, Loss, Optimizer, Sequential};

fn main() -> Result<(), nn::NNError> {
    let (x, labels) = spiral_data(100, 3);
    let y = one_hot_encode(labels)?;

    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_dense(2, 64))
        .add_layer(Layer::new_relu())
        .add_layer(Layer::new_dense(64, 3));
    model
        .set_loss_fn(Loss::new_scce())
        .set_optimizer(Optimizer::sgd(1.0));

    for _ in 0..1000 {
        model.fit_epoch(&x, &y, 32)?;
    }
    println!("accuracy: {}", model.accuracy(&x, &y)?);

    model.save("model.json")?;
    let _loaded = Sequential::load("model.json")?;
    Ok(())
}
```

## Examples

```sh
cargo run --release --example nnfs         # spiral data with Sequential
cargo run --release --example nnfs_manual  # same network, written by hand
cargo run --release --example mnist        # needs the data below
```

The `mnist` example expects the four uncompressed MNIST files
(`train-images.idx3-ubyte`, `train-labels.idx1-ubyte`,
`t10k-images.idx3-ubyte`, `t10k-labels.idx1-ubyte`) in `data/mnist/`.

## Development

Requires Rust 1.85 or newer (edition 2024).

```sh
cargo fmt --check
cargo clippy --all-targets
cargo test
```

## License

MIT, see [LICENSE](LICENSE).
