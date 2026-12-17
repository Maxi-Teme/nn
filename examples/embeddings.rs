//! Step 3 of the roadmap: a BPE tokenizer and word2vec embeddings, learned
//! from raw text.
//!
//! cargo run --release --example embeddings [corpus] [--option value ...]
//!
//! `corpus` is a text file or a folder of `.txt` files. Without it, the
//! example downloads seven public-domain maths books (about 4 MB). Results
//! are saved to data/models/.
//!
//! Options (defaults in brackets): --vocab [4000] BPE vocabulary size,
//! --dim [64] --window [4] --negatives [5] --epochs [5] --lr [0.003]
//! for word2vec, --query "word,word,..." words to look up.

mod common;

use nn::Float;
use std::time::Instant;

use nn::NNError;
use nn::text::{Bpe, load_corpus};
use nn::word2vec::{Word2Vec, Word2VecConfig};

/// Words to look up after training. Words that are not a single token in
/// the learned vocabulary are skipped.
const QUERIES: &str = "geometry,triangle,space,number,theorem,probability,force,light,three,Newton";

fn main() -> Result<(), NNError> {
    let mut args = common::Args::parse();
    // Bytes plus merges. 4000 makes most common words one token.
    let vocab_size = args.get("vocab", 4000);
    let defaults = Word2VecConfig::default();
    let config = Word2VecConfig {
        dim: args.get("dim", defaults.dim),
        window: args.get("window", defaults.window),
        negatives: args.get("negatives", defaults.negatives),
        epochs: args.get("epochs", defaults.epochs),
        learning_rate: args.get("lr", defaults.learning_rate),
        ..defaults
    };
    let queries: String = args.get("query", QUERIES.to_owned());
    args.finish();

    let path = args.corpus();
    let text = load_corpus(&path)?;
    println!(
        "corpus: {} ({:.1} MB)",
        path.display(),
        text.len() as Float / 1e6
    );

    // --- 1. Tokenizer --------------------------------------------------
    let start = Instant::now();
    let bpe = Bpe::train(&text, vocab_size);
    println!(
        "\ntrained BPE with {} tokens in {:.1} s",
        bpe.vocab_size(),
        start.elapsed().as_secs_f64()
    );

    let sample =
        "The sum of the angles of a triangle is equal to two right angles.";
    let ids = bpe.encode(sample);
    let pieces: Vec<String> = ids
        .iter()
        .map(|&id| format!("{:?}", bpe.token_str(id)))
        .collect();
    println!(
        "\n{sample:?}\n  -> {} tokens: {}",
        ids.len(),
        pieces.join(" ")
    );
    assert_eq!(bpe.decode(&ids), sample, "decode(encode(x)) == x");

    println!("\nlast merges learned (rarer, longer tokens):");
    for id in bpe.vocab_size() - 8..bpe.vocab_size() {
        print!(" {:?}", bpe.token_str(id));
    }
    println!();

    let tokens = bpe.encode(&text);
    println!(
        "\ncorpus: {} characters -> {} tokens ({:.2} characters per token)",
        text.chars().count(),
        tokens.len(),
        text.chars().count() as Float / tokens.len() as Float
    );

    // --- 2. word2vec ---------------------------------------------------
    println!("\ntraining word2vec, {} dimensions:", config.dim);
    let start = Instant::now();
    let model =
        Word2Vec::train(&tokens, bpe.vocab_size(), &config, |epoch, loss| {
            println!(
                "  epoch {epoch}/{}  loss {loss:.4}  ({:.0} s)",
                config.epochs,
                start.elapsed().as_secs_f64()
            );
        });

    println!("\nnearest tokens by cosine similarity:");
    for word in queries.split(',') {
        // Words inside a sentence carry their leading space.
        let query = format!(" {}", word.trim());
        let Some(id) = bpe.token_id(&query) else {
            println!("  {query:?} is not a single token, skipped");
            continue;
        };
        let neighbours: Vec<String> = model
            .most_similar(id, 6)
            .iter()
            .map(|&(other, _)| format!("{:?}", bpe.token_str(other)))
            .collect();
        println!("  {:<14} {}", format!("{query:?}"), neighbours.join(" "));
    }

    std::fs::create_dir_all("data/models")?;
    bpe.save("data/models/bpe.json")?;
    model.save("data/models/word2vec.json")?;
    println!("\nsaved data/models/bpe.json and data/models/word2vec.json");

    Ok(())
}
