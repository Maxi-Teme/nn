//! Turns a cleaned text corpus into token files for `pretrain`.
//!
//! cargo run --release --example tokenize_corpus [dir] [--option value ...]
//!
//! Reads `train.txt` and `val.txt` from `dir` (default
//! `data/corpus/electronics`, as written by the `build_corpus` example).
//! Documents in them end with a line `<|endoftext|>`.
//!
//! 1. Learns a byte-level BPE vocabulary from an even sample of the training
//!    documents (BPE training looks at every pair of tokens for every merge,
//!    so it runs on a sample, not on gigabytes).
//! 2. Encodes every document, on all cores, and appends the end-of-text
//!    token after each one, so the model sees where documents stop.
//! 3. Writes `dir/tokens/`: `tokenizer.nn` (the BPE merges),
//!    `train.bin` and `val.bin` (`u16` ids, see `nn::text::TokenFile`) and
//!    `meta.json` (vocabulary size, end-of-text id, token counts).
//!
//! An existing `tokenizer.nn` is reused, so the vocabulary stays the same
//! when the corpus is rebuilt; delete it to learn a new one.
//!
//! Options: --vocab [4096] BPE tokens (the end-of-text token comes on top),
//! --sample-mb [20] text to learn the vocabulary from.

mod common;

use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use nn::NNError;
use nn::text::{Bpe, TokenWriter};
use rayon::prelude::*;
use serde::Serialize;

/// The line that ends every document in `train.txt` and `val.txt`.
const END_OF_TEXT: &str = "<|endoftext|>";
/// Documents encoded together on all cores before writing.
const DOCS_PER_BLOCK: usize = 20_000;

/// What `pretrain` needs to know about the token files.
#[derive(Serialize)]
struct Meta {
    /// BPE tokens plus the end-of-text token.
    vocab_size: usize,
    /// Id of the end-of-text token: the last one.
    end_of_text: usize,
    train_tokens: usize,
    val_tokens: usize,
    train_documents: usize,
    val_documents: usize,
    /// UTF-8 bytes per token in the training text: how well BPE compresses.
    bytes_per_token: f64,
}

fn main() -> Result<(), NNError> {
    let mut args = common::Args::parse();
    let vocab = args.get("vocab", 4096usize);
    let sample_mb = args.get("sample-mb", 20.0f64);
    args.finish();

    let dir = args
        .corpus_arg()
        .unwrap_or_else(|| PathBuf::from("data/corpus/electronics"));
    let train_txt = dir.join("train.txt");
    let val_txt = dir.join("val.txt");
    let out = dir.join("tokens");
    std::fs::create_dir_all(&out)?;

    let tokenizer_path = out.join("tokenizer.nn");
    let bpe = if tokenizer_path.exists() {
        let bpe = Bpe::load(&tokenizer_path)?;
        println!(
            "reusing {} ({} tokens); delete it to learn a new vocabulary",
            tokenizer_path.display(),
            bpe.vocab_size()
        );
        bpe
    } else {
        let start = Instant::now();
        let sample = sample_documents(&train_txt, sample_mb)?;
        println!(
            "learning {vocab} BPE tokens from a {:.1} MB sample ...",
            sample.len() as f64 / 1e6
        );
        let bpe = Bpe::train(&sample, vocab);
        bpe.save(&tokenizer_path)?;
        println!(
            "saved {} ({:.0} s)",
            tokenizer_path.display(),
            start.elapsed().as_secs_f64()
        );
        bpe
    };
    let end_of_text = bpe.vocab_size();

    let (train_tokens, train_documents, train_bytes) =
        encode_file(&bpe, &train_txt, &out.join("train.bin"), end_of_text)?;
    let (val_tokens, val_documents, _) =
        encode_file(&bpe, &val_txt, &out.join("val.bin"), end_of_text)?;

    let meta = Meta {
        vocab_size: bpe.vocab_size() + 1,
        end_of_text,
        train_tokens,
        val_tokens,
        train_documents,
        val_documents,
        bytes_per_token: train_bytes as f64 / train_tokens.max(1) as f64,
    };
    let meta_path = out.join("meta.json");
    serde_json::to_writer_pretty(File::create(&meta_path)?, &meta)
        .map_err(std::io::Error::from)?;
    println!(
        "\ntrain: {:.1} M tokens ({train_documents} documents)\n\
         val:   {:.2} M tokens ({val_documents} documents)\n\
         {:.2} bytes per token; wrote {}",
        train_tokens as f64 / 1e6,
        val_tokens as f64 / 1e6,
        meta.bytes_per_token,
        meta_path.display()
    );
    Ok(())
}

/// Calls `f` with blocks of up to `DOCS_PER_BLOCK` documents of `path`.
fn for_each_block(
    path: &Path,
    mut f: impl FnMut(Vec<String>) -> Result<(), NNError>,
) -> Result<(), NNError> {
    let reader = BufReader::with_capacity(1 << 22, File::open(path)?);
    let mut block = Vec::with_capacity(DOCS_PER_BLOCK);
    let mut doc = String::new();
    for line in reader.lines() {
        let line = line?;
        if line == END_OF_TEXT {
            block.push(std::mem::take(&mut doc));
            if block.len() == DOCS_PER_BLOCK {
                f(std::mem::take(&mut block))?;
            }
        } else {
            if !doc.is_empty() {
                doc.push('\n');
            }
            doc.push_str(&line);
        }
    }
    if !doc.trim().is_empty() {
        block.push(doc);
    }
    if !block.is_empty() {
        f(block)?;
    }
    Ok(())
}

/// About `mb` megabytes of whole documents, spread evenly over the file
/// (every n-th document), so every source is represented.
fn sample_documents(path: &Path, mb: f64) -> Result<String, NNError> {
    let file_bytes = std::fs::metadata(path)?.len() as f64;
    let every = (file_bytes / (mb * 1e6)).ceil().max(1.0) as usize;
    let mut sample = String::new();
    let mut i = 0;
    for_each_block(path, |docs| {
        for doc in docs {
            if i % every == 0 {
                sample.push_str(&doc);
                sample.push_str("\n\n");
            }
            i += 1;
        }
        Ok(())
    })?;
    Ok(sample)
}

/// Encodes every document of `text_path` into `bin_path`, each followed by
/// `end_of_text`. Returns tokens, documents and bytes of text.
fn encode_file(
    bpe: &Bpe,
    text_path: &Path,
    bin_path: &Path,
    end_of_text: usize,
) -> Result<(usize, usize, usize), NNError> {
    let start = Instant::now();
    let total_bytes = std::fs::metadata(text_path)?.len() as f64;
    let mut writer = TokenWriter::create(bin_path)?;
    let (mut documents, mut bytes) = (0, 0);
    for_each_block(text_path, |docs| {
        let encoded: Vec<Vec<usize>> = docs
            .par_iter()
            .map(|doc| {
                let mut ids = bpe.encode(doc);
                ids.push(end_of_text);
                ids
            })
            .collect();
        for ids in &encoded {
            writer.write(ids)?;
        }
        documents += docs.len();
        bytes += docs.iter().map(String::len).sum::<usize>();
        print!(
            "\r{}: {:.0} %, {:.1} M tokens, {:.0} s",
            bin_path.display(),
            100.0 * bytes as f64 / total_bytes,
            writer.written() as f64 / 1e6,
            start.elapsed().as_secs_f64()
        );
        std::io::stdout().flush()?;
        Ok(())
    })?;
    println!();
    Ok((writer.finish()?, documents, bytes))
}
