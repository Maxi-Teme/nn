//! Converts a model, tokenizer or checkpoint saved as JSON (nn before
//! December 2026) to nn's binary format. A one-off tool: delete it once
//! the old files are converted.
//!
//! ```text
//! cargo run --release --example convert_json -- <kind> <file.json> [out.nn]
//! ```
//!
//! `<kind>` is the type that wrote the file: `sequential`, `lm`, `bpe`,
//! `word2vec`, `retriever`, `reader` or `pretrain-checkpoint` (a
//! `checkpoint.json` of the pretrain example). The output defaults to the
//! input path with the extension `.nn`, the name the examples now look
//! for (`tokenizer.nn`, `checkpoint.nn`, ...).

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use nn::language_model::TransformerLm;
use nn::reader::Reader;
use nn::retrieval::Retriever;
use nn::text::Bpe;
use nn::word2vec::Word2Vec;
use nn::{Float, Optimizer, Sequential};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// A copy of the checkpoint struct in `examples/pretrain.rs`: the binary
/// format has no field names, so it must match field for field.
#[derive(Serialize, Deserialize)]
struct PretrainCheckpoint {
    run: RunConfig,
    model: TransformerLm,
    optimizer: Optimizer,
    step: usize,
    seconds: f64,
}

#[derive(Serialize, Deserialize)]
struct RunConfig {
    preset: String,
    total_steps: usize,
    batch_size: usize,
    peak_lr: Float,
    warmup_steps: usize,
    eval_every: usize,
}

fn convert<T: Serialize + DeserializeOwned>(
    input: &Path,
    output: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let value: T = serde_json::from_reader(BufReader::new(File::open(input)?))?;
    nn::format::save(&value, output)?;
    // Read it back, to be sure the new file loads.
    let _: T = nn::format::load(output)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (kind, input) = match args.as_slice() {
        [kind, input] | [kind, input, _] => {
            (kind.as_str(), PathBuf::from(input))
        }
        _ => {
            eprintln!(
                "usage: convert_json <sequential|lm|bpe|word2vec|retriever|\
                 reader|pretrain-checkpoint> <file.json> [out.nn]"
            );
            std::process::exit(2);
        }
    };
    let output = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| input.with_extension("nn"));

    match kind {
        "sequential" => convert::<Sequential>(&input, &output)?,
        "lm" => convert::<TransformerLm>(&input, &output)?,
        "bpe" => convert::<Bpe>(&input, &output)?,
        "word2vec" => convert::<Word2Vec>(&input, &output)?,
        "retriever" => convert::<Retriever>(&input, &output)?,
        "reader" => convert::<Reader>(&input, &output)?,
        "pretrain-checkpoint" => {
            convert::<PretrainCheckpoint>(&input, &output)?
        }
        other => return Err(format!("unknown kind {other:?}").into()),
    }

    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len() as f64 / 1e6);
    println!(
        "{} ({:.2} MB) -> {} ({:.2} MB)",
        input.display(),
        size(&input)?,
        output.display(),
        size(&output)?
    );
    Ok(())
}
