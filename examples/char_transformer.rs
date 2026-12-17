//! Step 4 of the roadmap: a small GPT-style transformer trained on a corpus.
//!
//! cargo run --release --example char_transformer [corpus] [--option value ...]
//!
//! Trains a model to predict the next token of the corpus (a text file or a
//! folder of `.txt` files; by default seven public-domain maths books) and prints text it writes along the way. Early samples are
//! noise; after a few hundred steps words appear; later the text takes on
//! the look of the corpus, and with a large enough model and enough
//! steps, some of its sense.
//!
//! Options (defaults in brackets):
//!
//! - model: --dim [64] --layers [2] --heads [4] --context [64]
//! - tokens: --tokenizer [char] (`char` or `bpe`), --vocab [2000] (bpe only)
//! - training: --steps [2000] --batch [16] --lr [0.003] --eval-every [250]
//! - files: --save [data/models/char_transformer.json] checkpoint, written
//!   at every evaluation; --load PATH continues from a checkpoint (its model
//!   size and tokenizer win over the options above)
//! - writing: --prompt ["The "] --temperature [0.8] --generate [300]
//!   characters or tokens written at the end
//!
//! Only write text from a saved model: `--load PATH --steps 0`.

mod common;

use nn::Float;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::time::Instant;

use nn::autograd::no_grad;
use nn::language_model::{TransformerLm, TransformerLmConfig, sample_batch};
use nn::optimizer::clip_grad_norm;
use nn::schedule::Schedule;
use nn::text::{Bpe, CharVocab, load_corpus};
use nn::{NNError, Optimizer};
use serde::{Deserialize, Serialize};

/// Characters or BPE tokens.
#[derive(Serialize, Deserialize)]
enum Tokenizer {
    Char(CharVocab),
    Bpe(Bpe),
}

impl Tokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        match self {
            Self::Char(vocab) => vocab.encode(text),
            Self::Bpe(bpe) => bpe.encode(text),
        }
    }

    fn decode(&self, ids: &[usize]) -> String {
        match self {
            Self::Char(vocab) => vocab.decode(ids),
            Self::Bpe(bpe) => bpe.decode(ids),
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            Self::Char(vocab) => vocab.vocab_size(),
            Self::Bpe(bpe) => bpe.vocab_size(),
        }
    }
}

/// Everything needed to use a trained model again.
#[derive(Deserialize)]
struct Checkpoint {
    tokenizer: Tokenizer,
    model: TransformerLm,
    steps_done: usize,
}

/// The same fields as [`Checkpoint`], borrowed, for saving.
#[derive(Serialize)]
struct CheckpointRef<'a> {
    tokenizer: &'a Tokenizer,
    model: &'a TransformerLm,
    steps_done: usize,
}

fn save(path: &str, checkpoint: &CheckpointRef) -> Result<(), NNError> {
    if let Some(dir) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(dir)?;
    }
    let writer = BufWriter::new(File::create(path)?);
    Ok(serde_json::to_writer(writer, checkpoint)?)
}

fn main() -> Result<(), NNError> {
    let mut args = common::Args::parse();
    let dim = args.get("dim", 64);
    let n_layers = args.get("layers", 2);
    let n_heads = args.get("heads", 4);
    let context_len = args.get("context", 64);
    let tokenizer_kind: String = args.get("tokenizer", "char".to_owned());
    let bpe_vocab = args.get("vocab", 2000);
    let steps = args.get("steps", 2000);
    let batch_size = args.get("batch", 16);
    let peak_lr = args.get("lr", 3e-3);
    let eval_every = args.get("eval-every", 250).max(1);
    let save_path: String =
        args.get("save", "data/models/char_transformer.json".to_owned());
    let load_path = args.get_opt("load");
    let prompt: String = args.get("prompt", "The ".to_owned());
    let temperature = args.get("temperature", 0.8);
    let n_generate = args.get("generate", 300);
    args.finish();

    let path = args.corpus();
    let text = load_corpus(&path)?;

    let (tokenizer, model, steps_done) = match &load_path {
        Some(load_path) => {
            let reader = BufReader::new(File::open(load_path)?);
            let checkpoint: Checkpoint = serde_json::from_reader(reader)?;
            println!(
                "loaded {load_path} ({} steps trained)",
                checkpoint.steps_done
            );
            (
                checkpoint.tokenizer,
                checkpoint.model,
                checkpoint.steps_done,
            )
        }
        None => {
            let start = Instant::now();
            let tokenizer = match tokenizer_kind.as_str() {
                "char" => Tokenizer::Char(CharVocab::new(&text)),
                "bpe" => Tokenizer::Bpe(Bpe::train(&text, bpe_vocab)),
                other => panic!("--tokenizer must be char or bpe, not {other}"),
            };
            println!(
                "tokenizer: {tokenizer_kind}, {} tokens ({:.1} s)",
                tokenizer.vocab_size(),
                start.elapsed().as_secs_f64()
            );
            let model = TransformerLm::new(TransformerLmConfig {
                vocab_size: tokenizer.vocab_size(),
                context_len,
                dim,
                n_heads,
                n_layers,
            });
            (tokenizer, model, 0)
        }
    };

    let tokens = tokenizer.encode(&text);
    // Hold out the last 10 % to see whether the model generalizes or only
    // memorizes.
    let split = tokens.len() * 9 / 10;
    let (train, validation) = tokens.split_at(split);
    let config = &model.config;
    let seq_len = config.context_len;
    println!(
        "corpus: {}, {} characters, {} tokens",
        path.display(),
        text.chars().count(),
        tokens.len()
    );
    println!(
        "model: {} parameters (dim {}, {} layers, {} heads, context {})",
        model.n_params(),
        config.dim,
        config.n_layers,
        config.n_heads,
        config.context_len
    );
    println!(
        "training: {steps} steps of {batch_size} x {seq_len} tokens = {:.1} \
         passes over the training text\n",
        (steps * batch_size * seq_len) as Float / train.len() as Float
    );

    let params = model.params();
    let warmup = (steps / 20).clamp(1, 200).min(steps.max(1));
    let schedule =
        Schedule::warmup_cosine(peak_lr, warmup, steps.max(1), peak_lr / 30.0);
    let mut optimizer = Optimizer::adam_w(schedule.at(0), 0.01);
    let mut rng = ndarray_rand::rand::rng();
    let start = Instant::now();

    for step in 0..=steps {
        if steps > 0 && (step % eval_every == 0 || step == steps) {
            // Average over a few batches: one batch is a noisy estimate.
            let val_loss = no_grad(|| {
                (0..4)
                    .map(|_| {
                        let (x, y) = sample_batch(
                            validation, batch_size, seq_len, &mut rng,
                        );
                        model.loss(&x, &y).item()
                    })
                    .sum::<Float>()
                    / 4.0
            });
            let elapsed = start.elapsed().as_secs_f64();
            let remaining = if step == 0 {
                String::new()
            } else {
                format!(
                    ", about {:.0} min left",
                    elapsed / step as f64 * (steps - step) as f64 / 60.0
                )
            };
            let sample = model.generate(
                &tokenizer.encode(&prompt),
                120,
                temperature,
                &mut rng,
            );
            println!(
                "step {step:6}  validation loss {val_loss:.3}  ({:.0} s{remaining})\n  {:?}\n",
                elapsed,
                tokenizer.decode(&sample)
            );
            if step > 0 {
                save(
                    &save_path,
                    &CheckpointRef {
                        tokenizer: &tokenizer,
                        model: &model,
                        steps_done: steps_done + step,
                    },
                )?;
            }
        }
        if step == steps {
            break;
        }

        let (x, y) = sample_batch(train, batch_size, seq_len, &mut rng);
        let loss = model.loss(&x, &y);
        for param in &params {
            param.zero_grad();
        }
        loss.backward();
        clip_grad_norm(&params, 1.0);
        optimizer.set_learning_rate(schedule.at(step));
        optimizer.step(&params);
    }
    if steps > 0 {
        println!("saved {save_path}");
    }

    if n_generate > 0 {
        let sample = model.generate(
            &tokenizer.encode(&prompt),
            n_generate,
            temperature,
            &mut rng,
        );
        println!(
            "\n--- {n_generate} tokens, temperature {temperature} ---\n{}",
            tokenizer.decode(&sample)
        );
    }
    Ok(())
}
