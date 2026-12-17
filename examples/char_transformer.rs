//! Step 4 of the roadmap: a tiny character-level transformer.
//!
//! cargo run --release --example char_transformer [corpus]
//!
//! Trains a small GPT-style model to predict the next character of the
//! corpus (a text file or a folder of `.txt` files; by default Poincaré's
//! "The Foundations of Science"), and prints text it writes along the
//! way. Expect a few minutes on a laptop CPU (much less with
//! `--features accelerate` on a Mac). Early samples are noise; after a
//! few hundred steps words appear; by the end the text has the look of the
//! corpus, if not its sense.

mod common;

use std::time::Instant;

use nn::autograd::no_grad;
use nn::language_model::{TransformerLm, TransformerLmConfig, sample_batch};
use nn::optimizer::clip_grad_norm;
use nn::schedule::Schedule;
use nn::text::{CharVocab, load_corpus};
use nn::{NNError, Optimizer};

const SEQ_LEN: usize = 64;
const BATCH_SIZE: usize = 16;
const STEPS: usize = 2000;
const EVAL_EVERY: usize = 250;

fn main() -> Result<(), NNError> {
    let path = common::corpus_path();
    let text = load_corpus(&path)?;
    let vocab = CharVocab::new(&text);
    let tokens = vocab.encode(&text);

    // Hold out the last 10 % to see whether the model generalizes or only
    // memorizes.
    let split = tokens.len() * 9 / 10;
    let (train, validation) = tokens.split_at(split);
    println!(
        "corpus: {}, {} characters, {} distinct",
        path.display(),
        tokens.len(),
        vocab.vocab_size()
    );

    let model = TransformerLm::new(TransformerLmConfig {
        vocab_size: vocab.vocab_size(),
        context_len: SEQ_LEN,
        dim: 64,
        n_heads: 4,
        n_layers: 2,
    });
    let params = model.params();
    println!("model: {} parameters\n", model.n_params());

    let schedule = Schedule::warmup_cosine(3e-3, 100, STEPS, 1e-4);
    let mut optimizer = Optimizer::adam_w(schedule.at(0), 0.01);
    let mut rng = ndarray_rand::rand::rng();
    let start = Instant::now();

    for step in 0..=STEPS {
        if step % EVAL_EVERY == 0 {
            let (x, y) = sample_batch(validation, 32, SEQ_LEN, &mut rng);
            let val_loss = no_grad(|| model.loss(&x, &y).item());
            let prompt = vocab.encode("The ");
            let sample = model.generate(&prompt, 160, 0.8, &mut rng);
            println!(
                "step {step:5}  validation loss {val_loss:.3}  ({:.0} s)\n  {:?}\n",
                start.elapsed().as_secs_f64(),
                vocab.decode(&sample)
            );
        }
        if step == STEPS {
            break;
        }

        let (x, y) = sample_batch(train, BATCH_SIZE, SEQ_LEN, &mut rng);
        let loss = model.loss(&x, &y);
        for param in &params {
            param.zero_grad();
        }
        loss.backward();
        clip_grad_norm(&params, 1.0);
        optimizer.set_learning_rate(schedule.at(step));
        optimizer.step(&params);
    }

    std::fs::create_dir_all("data/models")?;
    model.save("data/models/char_transformer.json")?;
    println!("saved data/models/char_transformer.json");
    Ok(())
}
