//! Step 5 of the roadmap: find the passages that answer a question.
//!
//! cargo run --release --example retrieval [corpus] [--option value ...]
//!
//! 1. Cuts the corpus (a text file or a folder of `.txt` files; by default
//!    seven public-domain maths books) into passages of a few hundred
//!    characters.
//! 2. Trains a BPE tokenizer and a transformer encoder on the passages,
//!    with the inverse cloze task: a sentence must find the passage it was
//!    taken from. No labels, only the raw text.
//! 3. Encodes every passage into a vector and answers questions with the
//!    nearest passages, next to classic keyword search (BM25) for
//!    comparison.
//!
//! Options (defaults in brackets):
//!
//! - model: --dim [128] --layers [2] --heads [4] --max-len [128] tokens
//! - training: --steps [1500] --batch [32] --lr [0.001]
//!   --temperature [0.05] --eval-every [250] --vocab [4000]
//! - passages: --passage-chars [450] (about 120 tokens, to fit --max-len)
//! - files: --save [data/models/retrieval.json]; --load PATH skips
//!   training and uses a saved model and index
//! - questions: --question "first?|second?" (default: a few about the
//!   maths books), --top [3], --interactive [false] to type questions
//!
//! Ask your own questions about a trained model:
//! `--load data/models/retrieval.json --interactive true`.

mod common;

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::time::Instant;

use ndarray_rand::rand::SeedableRng;
use ndarray_rand::rand::rngs::StdRng;
use ndarray_rand::rand::seq::SliceRandom;
use nn::retrieval::{
    Bm25, TextEncoder, TextEncoderConfig, VectorIndex, contrastive_loss,
    ict_batch, recall_at_k,
};
use nn::schedule::Schedule;
use nn::text::{Bpe, Passage, load_documents, split_passages, split_sentences};
use nn::{NNError, Optimizer};
use serde::{Deserialize, Serialize};

const QUESTIONS: &str = "Is Euclidean geometry true?|\
How did the Hindus write the number zero?|\
What is the probability of an event?|\
What is a syllogism?|\
How do the inhabitants of Flatland see each other?|\
Why do we believe in induction?";

/// Sentences shorter than this many tokens make poor queries and are
/// joined to the next one.
const MIN_SENTENCE_TOKENS: usize = 6;

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    tokenizer: Bpe,
    encoder: TextEncoder,
    passages: Vec<Passage>,
    index: VectorIndex,
}

fn main() -> Result<(), NNError> {
    let mut args = common::Args::parse();
    let dim = args.get("dim", 128);
    let n_layers = args.get("layers", 2);
    let n_heads = args.get("heads", 4);
    let max_len = args.get("max-len", 128);
    let steps = args.get("steps", 1500);
    let batch_size = args.get("batch", 32);
    let peak_lr = args.get("lr", 1e-3);
    let temperature = args.get("temperature", 0.05);
    let eval_every = args.get("eval-every", 250).max(1);
    let vocab_size = args.get("vocab", 4000);
    let passage_chars = args.get("passage-chars", 450);
    let save_path: String =
        args.get("save", "data/models/retrieval.json".to_owned());
    let load_path = args.get_opt("load");
    let questions: String = args.get("question", QUESTIONS.to_owned());
    let top = args.get("top", 3);
    let interactive = args.get("interactive", false);
    args.finish();

    let checkpoint = match load_path {
        Some(path) => {
            let checkpoint: Checkpoint =
                serde_json::from_reader(BufReader::new(File::open(&path)?))?;
            println!("loaded {path}: {} passages", checkpoint.passages.len());
            checkpoint
        }
        None => {
            let checkpoint = train(&TrainSettings {
                corpus: args.corpus(),
                dim,
                n_layers,
                n_heads,
                max_len,
                steps,
                batch_size,
                peak_lr,
                temperature,
                eval_every,
                vocab_size,
                passage_chars,
            })?;
            if let Some(dir) = std::path::Path::new(&save_path).parent() {
                std::fs::create_dir_all(dir)?;
            }
            serde_json::to_writer(
                BufWriter::new(File::create(&save_path)?),
                &checkpoint,
            )?;
            println!("saved {save_path}");
            checkpoint
        }
    };

    // Keyword search over the same passages, for comparison.
    let texts: Vec<&str> = checkpoint
        .passages
        .iter()
        .map(|p| p.text.as_str())
        .collect();
    let bm25 = Bm25::new(&texts);

    for question in questions.split('|').filter(|q| !q.trim().is_empty()) {
        answer(&checkpoint, &bm25, question.trim(), top);
    }

    if interactive {
        println!("Type a question (empty line to quit):");
        let stdin = std::io::stdin();
        loop {
            print!("> ");
            std::io::stdout().flush()?;
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 || line.trim().is_empty()
            {
                break;
            }
            answer(&checkpoint, &bm25, line.trim(), top);
        }
    }
    Ok(())
}

/// Prints the top passages for `question` from the encoder and from BM25.
fn answer(checkpoint: &Checkpoint, bm25: &Bm25, question: &str, top: usize) {
    let tokens = checkpoint.tokenizer.encode(question);
    let query = checkpoint.encoder.encode(&[tokens], 1);
    let dense = checkpoint.index.search(query.row(0), top);
    let keyword = bm25.search(question, top);

    println!("\n=== {question}");
    for (name, hits) in [("encoder", dense), ("BM25", keyword)] {
        println!("--- {name}");
        for (rank, (i, score)) in hits.into_iter().enumerate() {
            let passage = &checkpoint.passages[i];
            println!(
                "{}. [{} #{}, score {score:.2}] {}",
                rank + 1,
                passage.source,
                passage.number,
                common::preview(&passage.text, 220)
            );
        }
    }
}

struct TrainSettings {
    corpus: std::path::PathBuf,
    dim: usize,
    n_layers: usize,
    n_heads: usize,
    max_len: usize,
    steps: usize,
    batch_size: usize,
    peak_lr: f64,
    temperature: f64,
    eval_every: usize,
    vocab_size: usize,
    passage_chars: usize,
}

fn train(s: &TrainSettings) -> Result<Checkpoint, NNError> {
    // --- 1. Passages ---------------------------------------------------
    let documents = load_documents(&s.corpus)?;
    let passages: Vec<Passage> = documents
        .iter()
        .flat_map(|d| split_passages(d, s.passage_chars))
        .collect();
    println!(
        "corpus: {} ({} files) -> {} passages",
        s.corpus.display(),
        documents.len(),
        passages.len()
    );

    // --- 2. Tokenizer --------------------------------------------------
    let start = Instant::now();
    let all_text: Vec<&str> =
        passages.iter().map(|p| p.text.as_str()).collect();
    let tokenizer = Bpe::train(&all_text.join("\n"), s.vocab_size);
    println!(
        "tokenizer: {} tokens ({:.0} s)",
        tokenizer.vocab_size(),
        start.elapsed().as_secs_f64()
    );

    // Every passage as a list of tokenized sentences, for the inverse
    // cloze task. Very short sentences are joined to the next.
    let sentences: Vec<Vec<Vec<usize>>> = passages
        .iter()
        .map(|p| {
            let mut out: Vec<Vec<usize>> = Vec::new();
            let mut pending: Vec<usize> = Vec::new();
            for sentence in split_sentences(&p.text) {
                if !pending.is_empty() {
                    pending.extend(tokenizer.encode(" "));
                }
                pending.extend(tokenizer.encode(sentence));
                if pending.len() >= MIN_SENTENCE_TOKENS {
                    out.push(std::mem::take(&mut pending));
                }
            }
            if !pending.is_empty() {
                match out.last_mut() {
                    Some(last) => last.extend(pending),
                    None => out.push(pending),
                }
            }
            out
        })
        .collect();

    // Hold out 5 % of the passages to measure whether the encoder
    // generalizes. Only passages with two or more sentences can be used.
    let mut rng = StdRng::seed_from_u64(0);
    let mut usable: Vec<Vec<Vec<usize>>> =
        sentences.iter().filter(|s| s.len() >= 2).cloned().collect();
    usable.shuffle(&mut rng);
    let n_eval = (usable.len() / 20).clamp(s.batch_size, 512);
    let eval_set = usable.split_off(usable.len() - n_eval);
    let train_set = usable;
    println!(
        "inverse cloze task: {} training passages, {} held out",
        train_set.len(),
        eval_set.len()
    );

    // A fixed evaluation batch: every held-out passage once, sentence
    // removed (keep_query 0, the harder case).
    let (eval_queries, eval_contexts) =
        ict_batch(&eval_set, eval_set.len(), 32, s.max_len, 0.0, &mut rng);
    let bm25_recall = {
        let context_texts: Vec<String> =
            eval_contexts.iter().map(|c| tokenizer.decode(c)).collect();
        let refs: Vec<&str> =
            context_texts.iter().map(String::as_str).collect();
        let bm25 = Bm25::new(&refs);
        let mut hits = [0usize; 2];
        for (i, query) in eval_queries.iter().enumerate() {
            let ranked = bm25.search(&tokenizer.decode(query), 10);
            hits[0] +=
                usize::from(ranked.first().is_some_and(|&(j, _)| j == i));
            hits[1] += usize::from(ranked.iter().any(|&(j, _)| j == i));
        }
        hits.map(|h| h as f64 / eval_queries.len() as f64)
    };

    // --- 3. Encoder ----------------------------------------------------
    let encoder = TextEncoder::new(TextEncoderConfig {
        vocab_size: tokenizer.vocab_size(),
        max_len: s.max_len,
        dim: s.dim,
        n_heads: s.n_heads,
        n_layers: s.n_layers,
    });
    let params = encoder.params();
    println!(
        "encoder: {} parameters; {} steps of {} pairs\n",
        encoder.n_params(),
        s.steps,
        s.batch_size
    );
    println!(
        "Held-out check: a sentence must find its passage among {} passages.\n\
         BM25 keyword search: top-1 {:.1} %, top-10 {:.1} %. Random: top-1 {:.1} %.\n",
        eval_set.len(),
        100.0 * bm25_recall[0],
        100.0 * bm25_recall[1],
        100.0 / eval_set.len() as f64
    );

    let warmup = (s.steps / 10).max(1).min(s.steps.max(1));
    let schedule = Schedule::warmup_cosine(
        s.peak_lr,
        warmup,
        s.steps.max(1),
        s.peak_lr / 20.0,
    );
    let mut optimizer = Optimizer::adam_w(schedule.at(0), 0.01);
    let mut train_rng = ndarray_rand::rand::rng();
    let start = Instant::now();
    let mut recent_loss = 0.0;

    for step in 0..=s.steps {
        if step % s.eval_every == 0 || step == s.steps {
            let q = encoder.encode(&eval_queries, 64);
            let c = encoder.encode(&eval_contexts, 64);
            let done = step.max(1) as f64;
            let left = start.elapsed().as_secs_f64() / done
                * (s.steps - step) as f64
                / 60.0;
            println!(
                "step {step:5}  train loss {:.3}  held-out top-1 {:5.1} %  top-10 {:5.1} %  \
                 ({:.0} s, ~{left:.0} min left)",
                recent_loss,
                100.0 * recall_at_k(&q, &c, 1),
                100.0 * recall_at_k(&q, &c, 10),
                start.elapsed().as_secs_f64()
            );
        }
        if step == s.steps {
            break;
        }

        let (queries, contexts) = ict_batch(
            &train_set,
            s.batch_size,
            32,
            s.max_len,
            0.1,
            &mut train_rng,
        );
        let loss = contrastive_loss(
            &encoder.forward(&queries),
            &encoder.forward(&contexts),
            s.temperature,
        );
        for param in &params {
            param.zero_grad();
        }
        loss.backward();
        nn::optimizer::clip_grad_norm(&params, 1.0);
        optimizer.set_learning_rate(schedule.at(step));
        optimizer.step(&params);
        // Smoothed for display.
        recent_loss = if step == 0 {
            loss.item()
        } else {
            0.95 * recent_loss + 0.05 * loss.item()
        };
    }

    // --- 4. Index ------------------------------------------------------
    let start = Instant::now();
    let passage_tokens: Vec<Vec<usize>> =
        passages.iter().map(|p| tokenizer.encode(&p.text)).collect();
    let index = VectorIndex::new(encoder.encode(&passage_tokens, 64));
    println!(
        "\nindexed {} passages ({:.0} s)",
        index.len(),
        start.elapsed().as_secs_f64()
    );

    Ok(Checkpoint {
        tokenizer,
        encoder,
        passages,
        index,
    })
}
