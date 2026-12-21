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
- Market experiment (`market`): candles of many coins on one clock,
  features without look-ahead, ridge regression, a small regression
  network (`Tensor::huber`, `Tensor::mse`), walk-forward folds and a
  backtest with trading costs and funding; funding carry between two
  DEXs (`market::carry`); trend following across commodities, stock
  indices, currencies and bonds (`market::trend`)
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
cargo run --release --example build_corpus     # see "Pretraining on physics and electronics"
cargo run --release --example tokenize_corpus  # see "Pretraining on physics and electronics"
cargo run --release --example pretrain     # see "Pretraining on physics and electronics"
cargo run --release --example market       # see "Ranking coins by their next hour"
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
`data/corpus/electronics/tokens/`: `tokenizer.json`, `train.bin` and
`val.bin` (2 bytes per token, about 0.7 GB for 350 M tokens) and
`meta.json` with the token counts. Expect about 3.6 to 4 bytes of text per
token. The vocabulary is reused if `tokenizer.json` exists, so delete it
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

- `checkpoint.json` every 15 minutes (`--checkpoint-minutes`) and at the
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

## Ranking coins by their next hour

A side branch away from text: `nn::market` asks whether a model can
predict which perpetual futures do a little better than the others over
the next hours, and tests the answer the hard way. It is an experiment
with an open outcome, not a money machine. Published results put what is
predictable at around one basis point (0.01%) per trade or less, which is
below the fee of most exchanges and only becomes interesting on venues
that charge none.

### 1. Download (once)

```sh
uv run scripts/download_market_data.py                # 35 coins since 2021
uv run scripts/download_market_data.py --symbols BTC,ETH,SOL --start 2023-01
```

Hourly candles and funding payments from Binance's free public archive
(no account), about 300 MB under `data/market/`, 5 to 15 minutes. A DEX serves only a few
months of hourly history, so this is the training history; the same coins
trade on the perp DEXs within a few basis points of these prices.

### 2. Run the experiment

```sh
cargo run --release --features accelerate --example market -- --holdout-days 120
```

It builds one sample per coin and hour (25 features such as recent
returns, volume, buying pressure and funding, all relative to the other
coins), then walks forward through time: train on the past, pick settings
on the 60 days that follow, test once on the 60 days after that, move on.
Four models are tested side by side: two fixed rules, ridge regression
and a small network. Each is traded as a portfolio that buys the
predicted winners and sells the predicted losers with equal risk on both
sides, paying trading costs and funding. A full run takes 5 to 15
minutes.

| option | default | meaning |
|---|---|---|
| `--horizon` | 1 | bars a prediction is held |
| `--delay` | 0 | bars between prediction and trade; 1 is a harsh check |
| `--cost-bps` | 1.0 | cost per unit traded, in hundredths of a percent |
| `--signals` | auto | optional signal groups on top of the basic ones: `slow` (last one to three months, coin age), `risk` (how wild, how heavily traded, how tied to the market), `positioning` (open interest, long/short ratios), `premium` (perpetual against the coin's own price) `flow` (inside the hours, from 5-minute candles) and `depth` (order book), all from step 5. `auto` takes every group the folder has data for, `none` the basic ones alone |
| `--target` | total | what the models learn to predict: `total` is the price change minus the funding paid while holding, `price` the price change alone |
| `--holdout-days` | 0 | most recent days kept out of everything |
| `--train-days`, `--validation-days`, `--test-days` | 365, 60, 60 | fold layout |
| `--rolling-days` | 0 | train only on this many latest days (0: all) |
| `--hidden`, `--epochs`, `--ensemble` | 32,16 / 20 / 3 | network size, training length, random starts averaged |
| `--symbols` | all | e.g. `BTCUSDT,ETHUSDT,SOLUSDT` |
| `--universe` | 0 | trade only the N most traded coins as of each day (0: every coin in the folder) |
| `--min-age-days` | 0 | with `--universe`: days a coin must have traded before it can be picked |
| `--exclude` | tradfi | with `--universe`: tickers never picked. `tradfi` is the built-in list of perps on stocks, funds, metals and currencies; `none` keeps everything; `tradfi,FOO,BAR` adds to the list |

### 3. Read the result honestly

The column that decides is **break-even**: what the strategy earns per
unit traded before trading costs. Compare it with what a trade really
costs you: about half the spread on a zero-fee venue (well under 1 bp for
Bitcoin, several bp for small coins), 4.5 bp as a taker on Hyperliquid.

The first table trades every prediction at full speed. The second lets
every fold pick, on its validation block, how far the portfolio moves
toward its new target per bar (all the way, or a half, a quarter, a
tenth, a twentieth). Trading less gives up some profit and saves far
more in costs, so the second table is the one to judge by.

A third table shows the profit of the tuned rows at 0, 1, 2 and 5 bp
per trade. A result that needs 1 bp to survive is a result for a
zero-fee venue or for resting orders only.

More tables show where the profit comes from:

- **By year.** An edge that shrinks every year is being competed away.
  The last columns split each year into the long side, the short side
  and funding, and show its worst single day.
- **By source.** Coins bought that beat the average coin, coins sold
  short that fell behind it, the market as a whole, funding, costs.
  Profit that sits only in short positions is the hardest to collect.
- **By coin.** The ten coins that earned and the ten that lost the most.
  A result carried by three coins is three lucky trades, not a method.
- **By liquidity.** Only profit in heavily traded coins, where spreads
  are narrow, can actually be collected.

### 4. Include the coins that died

The default coin list is today's survivors. A backtest on survivors
flatters itself, most of all a strategy that buys what went up: the
coins that collapsed are simply missing. The stricter test downloads
every perpetual the archive ever held and picks the coins to trade anew
every day, from past volume only:

```sh
uv run scripts/download_market_data.py --symbols all --no-checksum --jobs 16
cargo run --release --features accelerate --example market -- \
    data/market/binance-1h-all --universe 30 --horizon 24 --delay 1
```

That is about 930 coins, 45 000 small files and 2 GB, 20 to 60 minutes
(`--symbols all --dry-run` lists them first). Files already downloaded
are not fetched again. `--universe 30` trades the 30 most traded coins
of the last 30 days (`--universe-days`), ranked daily; only coins that
were ever picked are loaded.

Two things this test is careful about:

- **A coin is held until it stops trading.** The models predict for
  every coin that has a price now, whether or not it still has one a day
  later, and the backtest settles a vanished coin at its last price.
  Leaving out the samples whose outcome is unknown sounds harmless and
  is not: it steps out of every collapsing coin a day before the end.
- **Stocks are not coins.** A quarter of the perpetuals Binance lists
  by late 2026 follow stocks, funds, gold, oil or currencies. They rank
  high by volume but sleep at the weekend, and the calm ones (gold,
  index funds) get outsized positions in a book sized by volatility.
  `src/market/not_crypto.txt` lists them (put together by hand, so
  check the "By coin" table for strangers) and they are left out unless
  you pass `--exclude none`.

### 5. More to go on: who holds what

Candles say what the price did. Binance also publishes, every five
minutes since December 2021, how many contracts are open (open
interest) and how the long/short ratio stands among all accounts and
among the largest ones. Fetch it for the coins whose candles you have:

```sh
uv run scripts/download_market_data.py --symbols all --metrics --no-checksum --jobs 32
```

It only comes as one file per coin and day. For the coins that were
ever among the 60 most traded of a month that is about 300 coins,
270 000 small files, 3 GB, around an hour; a second run fetches only
what is new. The result is one `<SYMBOL>.metrics.csv` per coin next to
the candles, and the example picks it up by itself and adds six
signals: the change in open interest over a day and a week, open
interest against daily trading, the lean of large accounts and of the
crowd, and how the crowd's lean changed. `--signals slow,risk` runs
without them, to see what they are worth.

The premium index is a second, much smaller download:

```sh
uv run scripts/download_market_data.py --symbols all --premium --no-checksum --jobs 16
```

It says how far each perpetual trades above or below the price of the
coin itself, at the close of every hour (about 20 000 files, 400 MB,
10 to 30 minutes). Funding is computed from this premium but capped and
paid hours later; the premium itself shows the pressure as it is now.
It adds three signals: the premium now and its average over the last
day and week.

What happened inside the hours comes from 5-minute candles, fetched for
the same coins as the positioning data:

```sh
uv run scripts/download_market_data.py --symbols all --flow --no-checksum --jobs 16
```

About 13 000 monthly files, 3 to 4 GB, 20 to 40 minutes. Every hour is
summed up in `<SYMBOL>.flow.csv`, and the example adds five signals:
how closely prices followed what takers bought and sold over the last
day (strongly in thin coins, or when the flow knows something), whether
the day's moves reverted within the hour or ran on, the move and the
takers' net buying in the last quarter hour, and whether trading came
in bursts. The raw trades behind this are far too large to fetch (BTC
alone is 46 GB), so 5 minutes is as fine as it gets here.

The order book is the largest download and optional:

```sh
uv run scripts/download_market_data.py --symbols all --depth --no-checksum --jobs 16 --drop-zips
```

Binance records every 30 seconds how much money waits to buy within 1%
and 5% below the price and to sell above it, since January 2023, one
file of about 0.5 MB per coin and day. Only the days a coin was among
the 30 most traded (listed for 180 days, as `--universe 30
--min-age-days 180` picks them) are fetched: about 40 000 files, 20 GB,
an hour or more. `--drop-zips` deletes each file once it is summed up
into `<SYMBOL>.depth.csv` (about 100 MB in all); without it the files
stay on disk. Five signals: whether more waits to buy or to sell near
the price and further out, how that tilt changed over the day, how deep
the book is against an hour of trading, and whether liquidity was
pulled. Before 2023 there is no book and every coin counts as average.

### 6. Funding carry between two DEXs

The ranking earns most of its money from funding, and loses it again on
the price of the coins it shorts. The carry keeps the funding and drops
the price: hold a coin long on the venue that pays less funding and
short on the one that pays more. The two positions cancel each other's
price moves, and what is left is the gap between the two rates.

Hyperliquid and Lighter both pay funding every hour and serve its
history through their APIs (Hyperliquid since May 2023, Lighter since
January 2025). Fetch it for the coins listed on both, about 100:

```sh
uv run scripts/download_dex_funding.py
```

Both APIs are rate-limited, so this takes two to three hours, for only
about 60 MB; the venues are fetched side by side and a second run only
fetches what is new. The result is under `data/market/dex/`, one
`<COIN>.funding.csv` per venue and coin. Then:

```sh
cargo run --release --example carry
cargo run --release --example carry -- --slots 5 --cost-a-bps 2.5
```

It first shows how large the gaps are and how long they last (the
correlation of the average gap over the last hours with that of the
next hours), then walks forward in blocks of 30 days. Two ways of
choosing coins compete: a rule that holds the coins whose gap was
largest over the last 8 to 720 hours, and ridge regression on the
recent gaps, rates and premium. Each picks its settings on the 60 days
before a block. A coin is opened only if its expected gap over the
expected holding time pays for the four trades, and closed when its
gap turns.

| option | default | meaning |
|---|---|---|
| `--slots` | 10 | most coins held at once; each gets 1/slots of the capital per leg |
| `--cost-a-bps` | 5.5 | cost per trade on the first venue: Hyperliquid taker fee 4.5 bp plus half the spread; 2.5 as maker |
| `--cost-b-bps` | 1.0 | the same on Lighter: no fee, half the spread |
| `--delay` | 0 | hours between decision and trade |

The results are per unit of capital at a leverage of one per leg. Not
counted: the moving difference between the two prices, margin on two
venues, liquidation of one leg in a violent move, and that coins with
large gaps are often thin on one venue.

### 7. Trend following across asset classes

Every test above ran on the same four years of crypto, and each new try
on that history was another lottery ticket. A rule with a century of
evidence behind it needs none of that: hold an asset long while its
price is above where it was a year ago, short (or out) while below.
Moskowitz, Ooi and Pedersen ("Time series momentum", 2012) found it in
58 futures markets; Hurst, Ooi and Pedersen took it back to 1880. It is
also the "protect in bear markets, gain in bull markets" switch: in a
long fall the rule is out or short.

The settings are theirs and fixed before any result here: the trend is
the 12-month return (or the average of the signs over 1, 3 and 12
months); each asset is sized to move 40% a year on its own, from a
60-day average of its squared daily returns; the portfolio holds 1/N of
each; positions are reset weekly and traded one day after the decision.
Nothing is tuned.

Get daily closes since the 1970s to 1990s for metals, oil and gas, stock
indices, currencies and US bonds, plus Bitcoin and Ether (a few MB, from
the Federal Reserve, the EIA and Yahoo Finance):

```sh
uv run scripts/download_macro_data.py
cargo run --release --example trend
cargo run --release --example trend -- --funding 0.11 --cost-bps 10
```

The example compares four rules (always long as the yardstick, long or
out, long or short, and the 1-3-12 blend) on all assets and on only
those that trade as perpetuals on Hyperliquid or Lighter; then by
decade, by year, in the worst stretches for stocks (1990 to 2022) and
by asset class; then with the funding a long pays on a DEX at 0, 5 and
11% a year. Crypto is left out of all of that and run last, on its own
and together with the DEX assets, as a class the rules were never
judged on.

| option | default | meaning |
|---|---|---|
| `--cost-bps` | 5 | cost per unit traded, in basis points |
| `--funding` | 0.05 | yearly funding a long pays on a DEX perpetual (a short receives it) |
| `--asset-vol` | 0.40 | yearly volatility each asset is sized to on its own |
| `--rebalance` | 7 | calendar days between decisions |
| `--delay` | 1 | rows between decision and trade |
| `--start` | 1990-01-01 | first day of the test |

Not counted: the interest a currency pays, dividends (the indices are
price indices), the roll of the metal futures, and wider spreads in a
crash. The bond is a total-return index rebuilt from the yield.

Rules that keep you from fooling yourself:

- The network has to beat ridge regression and the fixed rules. Often it
  does not.
- Every variant you try on the same history is another lottery ticket.
  Work with `--holdout-days 120`, and run without it once when you think
  you are done. That one number is the result.
- `--delay 1` trades one bar late. An edge that vanishes there lives in
  the first minutes after the close and needs faster data than hourly
  candles to be tested properly.
- Candle closes are last traded prices. Part of any "fade the last move"
  profit is the bounce between buy and sell price, which cannot be
  earned. A cost of at least half the spread removes it.

The method is explained in the module documentation (`src/market/`).

## Development

Requires Rust 1.85 or newer (edition 2024).

```sh
cargo fmt --check
cargo clippy --all-targets
cargo test
```

## License

MIT, see [LICENSE](LICENSE).
