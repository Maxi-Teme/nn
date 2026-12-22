# Roadmap

The goal: grow `nn` step by step into a library for "special knowledge"
models. Feed it raw prose about one topic (books, articles, no labels, no
question and answer pairs) and ask it questions about that topic. It does
not need to write fluent language.

Two rules shape every step:

- **Learn by building.** Every piece is written by hand first, with
  comments that explain the math. The only dependencies are linear algebra
  (`ndarray`) and serialization (`serde`). Once a piece is understood, it
  can be swapped for a faster library.
- **Each step is usable.** Every step ends with a runnable example.

The example corpus is mathematical prose: seven public-domain books from
Project Gutenberg, among them Henri Poincaré's *The Foundations of
Science*, Venn's *The Logic of Chance* and *Flatland* (about 4 MB). Nothing
in the library is specific to it: every example takes a path to any text
file or folder of text files, so you can point it at your own books.

## Why this order

A model trained only on raw prose learns by predicting text from text.
That is self-supervised learning, and it needs no labels. Two things come
out of it:

- **Retrieval works at small scale.** An encoder trained on the text itself
  (for example, "this sentence belongs with that paragraph") turns a
  question into a vector that lands near the passages that answer it. You
  get exact passages with their source, and it runs on a laptop.
- **Written answers need scale.** A generative model only starts to answer
  questions after it has read a lot of general text (hundreds of MB or
  more). So it is pretrained on free raw text first (Project Gutenberg,
  Wikipedia) and then trained further on the topic books.

Steps 1 to 4 are needed for both. Retrieval comes next because it is useful
early. The generative model follows as its own branch.

## Steps

### 1. Autograd ✅

A reverse-mode automatic differentiation engine on tensors
(`src/autograd/`). Every operation knows its forward value and its local
derivative; `backward()` applies the chain rule across the whole graph.
Layers become forward-only code, and gradient checking against finite
differences tests every rule.

Tensors started as matrices only. They now have any number of axes, with
NumPy-style broadcasting, batched matrix products over the last two axes,
`reshape`, `permute`, `narrow`, `concat` and reductions along one axis.
Row-wise operations (softmax, layer norm, dense layers, cross-entropy)
act on the last axis. The models keep their matrix layout and speed; the
extra axes are there for models that need them, such as convolutions or
attention written as `(batch, heads, time, head_dim)` (see
`tests/tensor_nd.rs`).

Example: `cargo run --example autograd_basics`.

Convolutions came next: `Tensor::conv2d` (im2col plus one matrix product,
with a hand-written backward rule), `Tensor::max_pool2d`, the `Conv2d`
and `MaxPool2d` layers for `Sequential`, and a seeded MNIST benchmark
(`examples/mnist.rs`) that compares MLPs and CNNs on accuracy, training
time, time to a target accuracy, and model size.

Then sequence layers: `Tensor::conv1d` and `Tensor::max_pool1d` (the 2-D
code on images of height 1), the `Conv1d` and `MaxPool1d` layers, and the
recurrent `Gru` and `Lstm` (`src/recurrent.rs`), built from tensor
operations step by step so that autograd does backpropagation through
time. `examples/time_series.rs` compares them with an MLP on a
forecasting task.

Then an API cleanup, with no backward compatibility kept: one
`Sequential` for every layer stack (regression losses and gradient
clipping included, so the time series example needs no loop of its
own), layer types that convert into `Layer` (`model.add(Dense::new(2,
8))`), one layout for all layers and convolutions (features on the last
axis, `(batch, height, width, channels)` images), `nn::Error` returned
where data or files come in, `nn::data` for batches, one-hot labels and
the spiral data, and the hand-written NNFS formulas moved to
`nn::manual`. Saved `.nn` files from before do not load.

### 2. Optimizers and training loop ✅

Adam and AdamW, SGD with momentum (`src/optimizer.rs`), mini-batch
iteration (`src/data.rs`), learning-rate schedules with warmup and cosine
decay (`src/schedule.rs`), gradient clipping. These make the larger models
of steps 3 and 4 trainable in reasonable time. Optional Apple Accelerate
backend for fast matrix products on Apple Silicon
(`--features accelerate`).

Example: `cargo run --release --example optimizers`.

### 3. Tokenizer and embeddings ✅

A byte-level BPE tokenizer trained on any corpus (`src/text/`), and
word2vec (skip-gram with negative sampling, `src/word2vec.rs`) trained on
the resulting tokens. This is where you see what an embedding is: tokens
used in similar contexts end up as nearby vectors. On Poincaré, after
20 seconds of training, " geometry" lands next to " Euclidean",
" geometries" and " Lobachevski", and " number" next to " finite",
" infinite" and " incommensurable".

Example: `cargo run --release --example embeddings [corpus]`.

### 4. Attention and the transformer block ✅

Layer normalization, multi-head causal self-attention, the feed-forward
block, residual connections, and a transformer block built from them
(`src/modules/`), plus a small GPT-style language model
(`src/language_model.rs`). Example: a character-level model trained on the
corpus that writes text in its style.

Example: `cargo run --release --example char_transformer [corpus]`.

### 5. Retrieval encoder ✅

A transformer encoder (`src/retrieval/`) trained contrastively on raw
text with the inverse cloze task: a sentence taken out of a passage must
find that passage, and the other passages in the batch are the negatives.
Passages are cut from the corpus with their source (`text::split_passages`)
and stored as vectors in an exact nearest-neighbour index. BM25 keyword
search runs alongside as the baseline to beat. Ask a question, get the
passages that answer it, with the book they come from.

Example: `cargo run --release --example retrieval [corpus]`.

### 6. Reader ✅

Point at the answer inside the retrieved passages instead of only
returning them (`src/reader/`). Question and passage go through a
bidirectional transformer encoder as one sequence; two linear heads score
every passage token as the start and the end of the answer, trained with
cross-entropy over positions. Without labelled question and answer pairs,
it learns from recurring spans (Splinter): a phrase that occurs in two
neighbouring passages is replaced by `[MASK]` in one, which becomes the
question, and must be found in the other. The example chains it with step
5: question, candidate passages, best answer span, and its source.

Example: `cargo run --release --example reader` (after the retrieval
example).

### Speed ✅

Tensors in `f32` (`f64` behind a feature, for gradient checks), fused
operations for dense layers, layer norm and attention with hand-written
backward rules (`src/autograd/fused.rs`), and multi-core execution with
rayon. On a 4-core x86 machine a training step got 3 to 4 times faster
(`cargo run --release --example benchmark`).

### Generative branch: a small GPT

A decoder-only transformer (step 4 scaled up) pretrained on general public
domain text, then trained further on the topic corpus. Once it is good
enough, it can write its own question and answer pairs from the corpus,
which then train the reader of step 6 without manual work. Expect vague or
wrong answers at the sizes a laptop can train; this branch is for learning
how language models work, the retrieval path is the reliable one.
