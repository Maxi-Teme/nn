# nn

A small neural-network library in Rust, built on
[`ndarray`](https://crates.io/crates/ndarray). It started as a Rust take on
the book *Neural Networks from Scratch* by Harrison Kinsley (sentdex) and
Daniel Kukieła. It is growing step by step into a library for learning how
modern models work from the ground up; see [ROADMAP.md](ROADMAP.md).

Pure Rust: no BLAS or other system libraries needed. On macOS, add
`--features accelerate` to any `cargo` command to run matrix products on
Apple's Accelerate framework, which is much faster on Apple Silicon.

Tensors are `f32` and the heavy operations (matrix products, attention,
row-wise softmax and cross-entropy, large element-wise maps) run on all
CPU cores. `--features f64` switches every tensor to `f64`, which the
strict gradient checks in the tests need (`cargo test --features f64`).
To measure speed on your machine:

```sh
cargo run --release --example benchmark
cargo run --release --features accelerate --example benchmark   # macOS
```

## What's in it

- `autograd`: a reverse-mode automatic differentiation engine on 2-D
  tensors. Build a computation from `Tensor` operations, call `backward()`
  on the loss, and every parameter holds its gradient. Includes gradient
  checking against finite differences.
- `Sequential` model with `fit` (one full-batch step) and `fit_epoch`
  (shuffled mini-batches)
- Layers: `Dense`, `ReLU`, `Softmax`, `Dropout` (inverted dropout), all
  forward-only: autograd derives their gradients
- Losses: categorical cross-entropy, and softmax combined with
  categorical cross-entropy (`Loss::new_scce`, faster and more stable)
- Optimizers: SGD (with optional momentum), Adam and AdamW; gradient
  clipping
- Learning-rate schedules: constant, step decay, warmup plus cosine decay
- Mini-batch iteration (`data::batches`)
- Text: corpus loading (a file or a folder of books, Project Gutenberg
  headers stripped) and a byte-level BPE tokenizer
- Embeddings: an `Embedding` lookup module and word2vec (skip-gram with
  negative sampling) with nearest-neighbour search
- Transformer modules: `LayerNorm`, `MultiHeadAttention` (causal or
  not), `FeedForward`, `TransformerBlock`
- `TransformerLm`: a small GPT-style language model with sampling
- Retrieval: passages with sources, a `TextEncoder` trained on raw text
  with the inverse cloze task and a contrastive loss, an exact vector
  index, and BM25 keyword search as a baseline
- Reader: marks the answer span inside a passage, trained on raw text
  with recurring span selection (mask a phrase, find it in the
  neighbouring passage); `Retriever` and `Reader` chain into extractive
  question answering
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

## Autograd in five lines

```rust
use ndarray::array;
use nn::autograd::Tensor;

let w = Tensor::param(array![[2.0, -1.0]]);
let x = Tensor::new(array![[3.0, 4.0]]);
let loss = w.mul(&x).sum().powf(2.0); // (2*3 - 1*4)^2 = 4
loss.backward();
assert_eq!(*w.grad().unwrap(), array![[12.0, 16.0]]); // 2 * 2 * x
```

## Examples

```sh
cargo run --example autograd_basics        # autograd step by step
cargo run --release --example optimizers   # SGD vs. momentum vs. Adam
cargo run --release --example embeddings [corpus]  # BPE + word2vec
cargo run --release --example char_transformer [corpus]  # tiny GPT
cargo run --release --example retrieval [corpus]  # ask the books questions
cargo run --release --example reader       # answer spans; after retrieval
cargo run --release --example benchmark    # ms per training step
cargo run --release --example nnfs         # spiral data with Sequential
cargo run --release --example nnfs_manual  # same network, gradients by hand
cargo run --release --example mnist        # needs the data below
```

The `mnist` example expects the four uncompressed MNIST files
(`train-images.idx3-ubyte`, `train-labels.idx1-ubyte`,
`t10k-images.idx3-ubyte`, `t10k-labels.idx1-ubyte`) in `data/mnist/`.

The corpus examples take a text file or a folder of `.txt` files. Without
one, they download seven public-domain maths books from Project Gutenberg
(about 4 MB, Poincaré, Venn, Jevons, Flatland and others) to
`data/corpus/maths/`; `sh scripts/download_maths_corpus.sh` does the same
by hand.

The examples take `--option value` flags for model size and training
length; pass an unknown one (e.g. `--help x`) to list them. For example, a
larger language model on BPE tokens:

```sh
cargo run --release --features accelerate --example char_transformer \
    data/corpus/maths --tokenizer bpe --vocab 2000 \
    --dim 128 --layers 4 --heads 4 --context 128 --steps 2000
```

It saves a checkpoint at every evaluation; `--load FILE --steps 0` only
writes text from it.

## Development

Requires Rust 1.85 or newer (edition 2024).

```sh
cargo fmt --check
cargo clippy --all-targets
cargo test
```

## License

MIT, see [LICENSE](LICENSE).
