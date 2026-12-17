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
  headers stripped), a byte-level BPE tokenizer, and memory-mapped token
  files (`TokenFile`) for corpora too large for RAM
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
cargo run --release --example tokenize_corpus  # see "Pretraining on physics and electronics"
cargo run --release --example pretrain     # see "Pretraining on physics and electronics"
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

## Pretraining on physics and electronics

A small language model trained from scratch on physics and electronics
text, at three sizes (about 1 M, 3 M and 10 M parameters), to see how loss
falls with model size. Everything runs on your machine; the corpus goes to
`data/corpus/electronics/` and the runs to `data/runs/`, both ignored by
git.

### 1. Build the corpus

Needs [uv](https://docs.astral.sh/uv/) (`brew install uv`), which installs
the Python dependencies of the script on first use, and git.

```sh
uv run scripts/electronics_corpus.py all
```

This fetches every public source, one after the other, and then cleans,
deduplicates and splits them (`build`). Each source is saved to
`data/corpus/electronics/raw/<source>.jsonl` and skipped next time, so an
interrupted run continues where it stopped; a source that fails is
reported and the rest continues. Run one source on its own with its name
(`textbooks`, `stackexchange`, `wikipedia`, `fineweb`), with `--force` to
fetch it again, and `build` afterwards. `--help` after a step lists its
options.

| source | what | kept (default) | license |
|--------|------|----------------|---------|
| `textbooks` | Lessons in Electric Circuits (all six volumes), OpenStax University Physics 1 to 3 and College Physics, Wikibooks electronics books | about 20 MB | Design Science License; CC BY-NC-SA 4.0 (as stated in OpenStax's sources); CC BY-SA |
| `stackexchange` | Electronics Stack Exchange: questions with score 1 or more, each followed by its accepted and best answers (up to 3) | all, a few hundred MB | CC BY-SA |
| `wikipedia` | English Wikipedia (2023-11-01): articles that pass the keyword filter, plus a random general slice | 400 MB topic, 100 MB general | CC BY-SA |
| `fineweb` | FineWeb-Edu (`sample-10BT`, educational score 3 or more) through the same filter | 500 MB, reading at most 30 GB | ODC-By |

The keyword filter counts words about electricity (voltage, resistor,
breaker, socket and about 150 more, counted double) and physics (energy,
force, wave ...) per 100 words of the first 6000 characters; tune it with
`--min-score`. Everything is a guess until you look at the result:
`raw/*.jsonl` has one document per line.

Your own appliance manuals (`.pdf`, `.txt`, `.md`, `.html`), optional:

```sh
uv run scripts/electronics_corpus.py manuals ~/path/to/manuals
uv run scripts/electronics_corpus.py build
```

They are copied into `data/corpus/electronics/raw/manuals.jsonl`, under
`data/`, which git ignores. Never commit them.

`build` writes `train.txt` and `val.txt` (0.5 % of documents, chosen by a
hash of their id, so the split is stable when sources are added) and prints
a table of documents, megabytes and estimated tokens per source. It drops
exact duplicate documents and every long paragraph (200 characters or
more) seen before, which catches the second OpenStax physics edition and
Wikipedia text copied onto web pages.

What to expect (estimates; the downloads depend on your connection):

- Downloads: Wikipedia streams about 11 GB, FineWeb-Edu up to about 15 GB
  (it stops once 500 MB pass the filter), the Stack Exchange dump is about
  0.7 GB. Wikipedia and FineWeb-Edu each take one to two hours.
- Disk: about 7 GB at the peak (the extracted Stack Exchange `Posts.xml` is
  deleted after use), about 4 GB afterwards.
- Corpus: about 1.2 to 1.5 GB of text, 300 to 400 M tokens.

### 2. Tokenize

```sh
cargo run --release --example tokenize_corpus
```

Learns a 4096-token BPE vocabulary from a 20 MB sample of `train.txt` (a
minute or two), then encodes both files on all cores and appends an
end-of-text token after every document. It writes
`data/corpus/electronics/tokens/`: `tokenizer.json`, `train.bin` and
`val.bin` (2 bytes per token, about 0.7 GB for 350 M tokens) and
`meta.json` with the token counts. Expect about 3.6 to 4 bytes of text per
token. The vocabulary is reused if `tokenizer.json` exists, so delete it
after changing `--vocab`.

### 3. Scaling runs

```sh
cargo run --release --features accelerate --example pretrain -- --preset 1m
cargo run --release --features accelerate --example pretrain -- --preset 3m
cargo run --release --features accelerate --example pretrain -- --preset 10m
uv run scripts/scaling_report.py
```

| preset | dim, layers, heads | parameters (without embeddings) | tokens | steps | time on an M-series Mac (estimate) | checkpoint |
|--------|--------------------|---------------------------------|--------|-------|-------------------------------------|------------|
| `1m`  |  96, 2, 3  | 1.04 M (0.22 M) | 21 M  | 5 100  | 5 to 10 min | 40 MB |
| `3m`  | 192, 3, 6  | 2.96 M (1.33 M) | 59 M  | 14 500 | 30 to 60 min | 120 MB |
| `10m` | 320, 6, 10 | 10.1 M (7.4 M)  | 202 M | 49 400 | 5 to 7 h | 400 MB |

All three see 20 training tokens per parameter (the compute-optimal ratio
of Hoffmann et al., 2022), with a context of 256 tokens, batches of 16
sequences (4096 tokens per step), AdamW with warmup and cosine decay. The
times are extrapolated from a cloud machine with the speed ratio of
`benchmark`; the run prints its own estimate at every evaluation.

The runs write to `data/runs/<preset>/`:

- `checkpoint.json` every 15 minutes (`--checkpoint-minutes`) and at the
  end: model, Adam state and progress. Stop with Ctrl-C at any time and
  start the same command again to continue. Delete the folder to start
  over.
- `log.csv`: step, tokens, training loss, validation loss (on the same 64
  fixed windows for every run), learning rate, hours.
- `samples.txt`: 80 tokens written after "The resistor" at every
  evaluation (`--prompt` changes it).
- `summary.json` at the end, with the validation loss on 512 windows.

`scaling_report.py` prints a table of the finished runs, fits a power law
`loss = a * params^-alpha`, and saves `data/runs/scaling.png` with the
learning curves and loss against size.

For a quick check that everything works, before the long runs:
`--tokens 500000 --out data/runs/smoke` (under a minute; delete the folder afterwards so the report ignores it).

What to look for:

- The validation loss starts near ln(4097) = 8.3 (a uniform guess) and
  drops fast in the first few hundred steps.
- At the same number of tokens, the larger model should be lower once
  past the first few percent of training. On the log-log plot the three
  final losses should lie close to a straight line. Kaplan et al. (2020)
  found alpha of about 0.076 for non-embedding parameters on web text;
  anything between 0.03 and 0.15 here is plausible. If 10m is not clearly
  better than 3m, the learning rate is likely too high for it (try
  `--lr 6e-4`, delete its folder, start again).
- Training and validation loss should stay close: the 10 M run sees less
  than one pass over the data, so it cannot memorize. A growing gap means
  the validation set differs from the training mix, not overfitting.
- In `samples.txt`: the 1 M model writes domain words in broken sentences,
  the 10 M model should write mostly grammatical sentences about circuits
  and physics, with confidently wrong facts. Do not expect correct
  answers yet; that is what retrieval and later fine-tuning are for.

## Development

Requires Rust 1.85 or newer (edition 2024).

```sh
cargo fmt --check
cargo clippy --all-targets
cargo test
```

## License

MIT, see [LICENSE](LICENSE).
