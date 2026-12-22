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

- `autograd`: a reverse-mode automatic differentiation engine on
  n-dimensional tensors, with NumPy-style broadcasting, batched matrix
  products, reshape and permute. Build a computation from `Tensor` operations, call `backward()`
  on the loss, and every parameter holds its gradient. Includes gradient
  checking against finite differences.
- `Sequential`: a stack of layers with `train_step` (one step on the
  given rows), `train_epoch` (shuffled mini-batches), `predict`, `loss`,
  `accuracy`, optional gradient clipping, and save/load. Its methods
  check the data and return `nn::Error` if it does not fit the model.
  `forward` gives the autograd graph for training loops of your own
- Layers: `Dense`, `Conv2d`, `MaxPool2d`, `Conv1d`, `MaxPool1d`, the
  recurrent `Gru` and `Lstm` (`nn::recurrent`), `Dropout` (inverted
  dropout), and the activations `ReLU`, `Sigmoid`, `Tanh`, `Softmax`. All
  are forward-only: autograd derives their gradients, including
  backpropagation through time for the recurrent layers
- One layout everywhere: features on the last axis. A row per sample;
  an image row is `(height, width, channels)` flattened, a sequence row
  `(steps, features)` flattened, oldest step first. So a time series or a
  grey image needs no rearranging, sequence layers work for any length
  and stack (`Conv1d` into `Gru`, `Gru` into `Gru`), and `Dense` follows
  any of them. The tensor operations `Tensor::conv2d` and
  `Tensor::conv1d` take `(batch, height, width, channels)` and `(batch,
  length, channels)` (as TensorFlow; PyTorch puts channels first) with
  `(kernel_h, kernel_w, in, out)` kernels, and run as one matrix product
  (im2col)
- Seedable randomness (`random::set_seed`): the same seed gives the same
  initial weights, batch order and dropout masks; `random::fork` gives a
  generator that follows the seed for functions that take one
- Losses (`Loss`): softmax cross-entropy on raw scores (the default),
  cross-entropy on probabilities, and for predicting numbers mean squared
  error and Huber loss (also as `Tensor::mse`, `Tensor::huber`)
- Optimizers: SGD (with optional momentum), Adam and AdamW; gradient
  clipping
- Learning-rate schedules: constant, step decay, warmup plus cosine decay
- Data helpers (`nn::data`): mini-batch iteration, one-hot labels, the
  spiral toy dataset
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
- Save and load models, tokenizers and checkpoints in a compact binary
  format (`nn::format`: a short header, then the values encoded with
  [postcard](https://docs.rs/postcard), about 4 bytes per parameter)
- `nn::manual`: the hand-written forward and backward formulas of the
  book, which the library no longer needs; `nnfs_manual` trains with
  them and the tests check autograd against them

## Example

```rust
use nn::data::{one_hot, spiral};
use nn::{Dense, Optimizer, ReLU, Sequential};

fn main() -> Result<(), nn::Error> {
    let (x, labels) = spiral(100, 3);
    let y = one_hot(&labels, 3)?;

    // Softmax cross-entropy is the default loss, Adam with learning rate
    // 1e-3 the default optimizer.
    let mut model = Sequential::new();
    model
        .add(Dense::new(2, 64))
        .add(ReLU)
        .add(Dense::new(64, 64))
        .add(ReLU)
        .add(Dense::new(64, 3))
        .set_optimizer(Optimizer::adam(0.005));

    for _ in 0..300 {
        model.train_epoch(&x, &y, 32)?;
    }
    println!("accuracy: {}", model.accuracy(&x, &y)?);

    model.save("model.nn")?;
    let _loaded = Sequential::load("model.nn")?;
    Ok(())
}
```

For numbers instead of classes, end in a `Dense` layer with one output
per number and pick a regression loss:
`model.set_loss(Loss::MeanSquaredError)`. For recurrent layers, clip the
gradients: `model.set_max_grad_norm(Some(1.0))`.

Errors: anything that reads files or checks data from outside the
program returns `nn::Error`. Mistakes in the calling code (multiplying
tensors of mismatched shapes, a pooling window of 0) panic, as in
`ndarray`, and every such function says so in its documentation.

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
cargo run --release --example build_corpus     # see "Pretraining on physics and electronics"
cargo run --release --example tokenize_corpus  # see "Pretraining on physics and electronics"
cargo run --release --example pretrain     # see "Pretraining on physics and electronics"
cargo run --release --example time_series  # forecasting: MLP vs CNN vs GRU vs LSTM, see below
cargo run --release --example nnfs         # spiral data with Sequential
cargo run --release --example nnfs_manual  # same network, gradients by hand
cargo run --release --example mnist        # MNIST benchmark, see below
```

### MNIST benchmark: MLP vs CNN

`scripts/download_mnist.sh` puts the four MNIST files (11 MB download) in
`data/mnist/`. The `mnist` example trains a model on the 60,000 training
digits, seeded, and records test accuracy against training time a few
times per epoch, the final test accuracy (last epoch, not the best),
parameter count, saved file size and inference speed. Results go to
`data/results/mnist/`, and `--compare` prints one table over all runs,
including how long each model took to first reach 98%, 98.5%, 99% and
99.2%.

```sh
sh scripts/download_mnist.sh
cargo run --release --features accelerate --example mnist -- --model mlp
cargo run --release --features accelerate --example mnist -- --model cnn-small
cargo run --release --features accelerate --example mnist -- --model cnn
cargo run --release --example mnist -- --compare data/results/mnist
```

Models: `mlp` (784-800-10), `cnn-small` (two 5x5 conv + pool blocks with
8 and 16 channels, 11k parameters), `cnn` (32 and 64 channels and a
128-unit dense layer, 455k parameters), or any size written out, such as
`mlp:1024x1024` or `cnn:16,32`. Each runs with seeds 1, 2 and 3 by default
(`--seeds`); `--epochs`, `--lr`, `--batch` and `--dropout` change the
training, and `--train-limit 5000` makes a quick test run.

### Time series benchmark: MLP vs CNN vs GRU vs LSTM

The `time_series` example forecasts the Mackey-Glass series 12 steps
ahead from the last 24 values (generated, nothing to download). It
trains every model in `--models` once per seed (1, 2 and 3 by default)
with early stopping on a validation part, and prints one table: test
error against the "nothing changes" baseline and the noise limit,
parameters, training time, epochs, saved file size and prediction time.

```sh
cargo run --release --features accelerate --example time_series
cargo run --release --example time_series -- --models gru:64,lstm:64 --seeds 1
```

Models: `linear`, `mlp:64x64`, `cnn:16x32:32` (two blocks of 1-D
convolution, kernel 5, with 16 and 32 channels, ReLU and pooling by 2,
then a dense layer of 32), `gru:32` and `lstm:32` (state size 32;
`gru:32x32` stacks two). `--lr`, `--max-epochs` and `--patience` change
the training.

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

### 1. Download (once)

Needs [uv](https://docs.astral.sh/uv/) (`brew install uv`), which installs
the Python dependencies of the script on first use, and git.

```sh
uv run scripts/download_corpus.py all
uv run scripts/download_corpus.py manuals ~/path/to/manuals   # optional
```

Everything lands in `data/corpus/download/` and stays there, unfiltered,
as a reusable copy. Only fast hosts are used: Hugging Face's CDN (8
parallel connections), GitHub and ibiblio. Finished files are never
fetched again and interrupted ones resume, so running the command again is
always safe. Run one source on its own with its name.

| source | what | on disk | license |
|--------|------|---------|---------|
| `wikipedia` | all of English Wikipedia (`wikimedia/wikipedia`, 2023-11-01, 41 Parquet files) | 11.6 GB | CC BY-SA |
| `fineweb` | FineWeb-Edu `sample-10BT`, 3 of its 14 shards (`--shards N` for more) | 6.5 GB | ODC-By |
| `stackexchange` | Electronics Stack Exchange, questions with their answers (`HuggingFaceTB/stackexchange_2025_md`) | 1.0 GB | CC BY-SA |
| `textbooks` | Lessons in Electric Circuits (all six volumes), OpenStax University Physics 1 to 3 and College Physics 2e, converted to `textbooks.jsonl` | 45 MB | Design Science License; CC BY-NC-SA 4.0 (as OpenStax's sources state) |
| `manuals` | your own folder (`.pdf`, `.txt`, `.md`, `.html`), converted to `manuals.jsonl` | small | yours: never commit it |

About 19 GB in all. At 50 MB/s that is about 7 minutes; the textbooks
take a minute.

### 2. Filter and build the corpus

```sh
cargo run --release --example build_corpus
```

Reads the downloads, on all cores, and writes
`data/corpus/electronics/train.txt` and `val.txt` (documents separated by
a line `<|endoftext|>`) and `stats.json`. Expect a few minutes, most of it
for Wikipedia. It prints a table of documents, megabytes, estimated tokens
and duplicates per source. Rerun it with other options to change the mix;
nothing is downloaded again.

- Textbooks and manuals: everything.
- Stack Exchange: questions with score 1 or more, each followed by its
  accepted and best answers (up to 3, score 1 or more), HTML turned into
  plain text.
- Wikipedia: articles that pass the keyword filter (`wikipedia_topic`, up
  to 400 MB), plus an even random slice of the others
  (`wikipedia_general`, up to 100 MB).
- FineWeb-Edu: pages with educational score 3 or more that pass the
  keyword filter, up to 500 MB.

The keyword filter counts words about electricity (voltage, resistor,
breaker, socket and about 150 more, counted double) and physics (energy,
force, wave ...) per 100 words of the first 6000 bytes. Tune it with
`--wikipedia-min-score` (default 4) and `--fineweb-min-score` (5); the
limits with `--wikipedia-topic-mb`, `--wikipedia-general-mb`,
`--fineweb-mb`, `--stackexchange-mb` (0: no limit). An unknown option
(`--help x`) lists all of them.

Sources are read in the order above and earlier ones win: a document whose
text was seen before is dropped, and so is every paragraph of 200 or more
characters seen before (Wikipedia text copied onto web pages). 0.5 % of
documents go to `val.txt`, chosen by a hash of their id, so a document
stays on its side when the corpus is rebuilt.

Expect about 1.2 to 1.5 GB of text, 300 to 400 M tokens.

### 3. Tokenize

```sh
cargo run --release --example tokenize_corpus
```

Learns a 4096-token BPE vocabulary from a 20 MB sample of `train.txt` (a
minute or two), then encodes both files on all cores and appends an
end-of-text token after every document. It writes
`data/corpus/electronics/tokens/`: `tokenizer.nn`, `train.bin` and
`val.bin` (2 bytes per token, about 0.7 GB for 350 M tokens) and
`meta.json` with the token counts. Expect about 3.6 to 4 bytes of text per
token. The vocabulary is reused if `tokenizer.nn` exists, so delete it
after changing `--vocab`.

### 4. Scaling runs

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

- `checkpoint.nn` every 15 minutes (`--checkpoint-minutes`) and at the
  end: model, Adam state and progress. Stop with Ctrl-C at any time and
  start the same command again to continue. Delete the folder to start
  over.
- `log.csv`: step, tokens, training loss, validation loss (on the same 64
  fixed windows for every run), learning rate, hours.
- `samples.txt`: 80 tokens written after "The resistor" at every
  evaluation (`--prompt` changes it). The console shows only a progress
  bar with the latest losses, learning rate, speed and time left, and a
  longer sample at the end; `--show-samples true` prints each sample there
  too.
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
