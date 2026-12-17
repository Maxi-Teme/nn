//! Step 3 of the roadmap: a BPE tokenizer and word2vec embeddings, learned
//! from raw text.
//!
//! cargo run --release --example embeddings [corpus]
//!
//! `corpus` is a text file or a folder of `.txt` files. Without it, the
//! example downloads Poincaré's "The Foundations of Science" (public
//! domain). Results are saved to data/models/.

mod common;

use std::time::Instant;

use nn::NNError;
use nn::text::{Bpe, load_corpus};
use nn::word2vec::{Word2Vec, Word2VecConfig};

/// Bytes plus merges. Large enough that most common words are one token.
const VOCAB_SIZE: usize = 4000;

/// Words to look up after training. Words that are not a single token in
/// the learned vocabulary are skipped.
const QUERIES: &[&str] = &[
    " geometry",
    " triangle",
    " space",
    " number",
    " theorem",
    " probability",
    " force",
    " light",
    " three",
    " Newton",
];

fn main() -> Result<(), NNError> {
    let path = common::corpus_path();
    let text = load_corpus(&path)?;
    println!(
        "corpus: {} ({:.1} MB)",
        path.display(),
        text.len() as f64 / 1e6
    );

    // --- 1. Tokenizer --------------------------------------------------
    let start = Instant::now();
    let bpe = Bpe::train(&text, VOCAB_SIZE);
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
        text.chars().count() as f64 / tokens.len() as f64
    );

    // --- 2. word2vec ---------------------------------------------------
    let config = Word2VecConfig::default();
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
    for query in QUERIES {
        let Some(id) = bpe.token_id(query) else {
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
