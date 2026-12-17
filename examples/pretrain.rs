//! Pretrains a GPT-style language model on a tokenized corpus, at one of
//! three preset sizes, for scaling runs.
//!
//! cargo run --release --features accelerate --example pretrain -- \
//!     --preset 10m [--option value ...]
//!
//! Reads `data/corpus/electronics/tokens/` (from the `tokenize_corpus`
//! example): `train.bin` and `val.bin` are memory-mapped, so the corpus
//! does not have to fit in RAM.
//!
//! # Presets
//!
//! | preset | dim | layers | heads | parameters | tokens (20 per parameter) |
//! |--------|-----|--------|-------|------------|---------------------------|
//! | `1m`   |  96 |      2 |     3 | about 1.0 M  | about 21 M  |
//! | `3m`   | 192 |      3 |     6 | about 3.0 M  | about 59 M  |
//! | `10m`  | 320 |      6 |    10 | about 10.1 M | about 202 M |
//!
//! All use a context of 256 tokens, batches of 16 sequences (4096 tokens
//! per step), AdamW with warmup and cosine decay, and the same fixed
//! validation windows, so their losses can be compared. 20 tokens per
//! parameter is the compute-optimal ratio found by Hoffmann et al. (2022,
//! "Chinchilla").
//!
//! # Files
//!
//! Everything goes to `data/runs/<preset>/`:
//!
//! - `checkpoint.json`: model, optimizer state and progress, written every
//!   `--checkpoint-minutes` and at the end. Starting the same command
//!   again resumes from it (its settings win over the options).
//! - `log.csv`: step, tokens seen, mean training loss since the last
//!   evaluation, validation loss, learning rate, hours of training.
//! - `samples.txt`: text the model writes at every evaluation (shown on
//!   the console too with `--show-samples true`; by default only the
//!   progress bar is, and a longer sample at the end).
//! - `summary.json`: written at the end, with the final validation loss on
//!   more windows; `scripts/scaling_report.py` compares the runs.
//!
//! Options (defaults in brackets): --preset [1m], --data
//! [data/corpus/electronics/tokens], --out [data/runs/<preset>],
//! --tokens-per-param [20], --tokens (a fixed budget instead, e.g. for a
//! smoke test), --batch [16], --lr (preset), --evals [50] evaluations per
//! run, --checkpoint-minutes [15], --prompt ["The resistor"],
//! --show-samples [false].

mod common;

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use indicatif::{ProgressBar, ProgressStyle};
use nn::Float;
use nn::autograd::no_grad;
use nn::language_model::{
    TransformerLm, TransformerLmConfig, sample_batch, windows_at,
};
use nn::optimizer::clip_grad_norm;
use nn::schedule::Schedule;
use nn::text::{Bpe, TokenFile};
use nn::{NNError, Optimizer};
use serde::{Deserialize, Serialize};

const CONTEXT: usize = 256;
/// Fixed validation windows checked at every evaluation (16 k tokens).
const VAL_WINDOWS: usize = 64;
/// Windows for the final validation loss in `summary.json` (131 k tokens).
const FINAL_VAL_WINDOWS: usize = 512;
/// Tokens written into `samples.txt` at every evaluation.
const SAMPLE_TOKENS: usize = 80;

/// Model shape and peak learning rate of a preset.
fn preset(name: &str) -> (usize, usize, usize, Float) {
    match name {
        "1m" => (96, 2, 3, 3e-3),
        "3m" => (192, 3, 6, 2e-3),
        "10m" => (320, 6, 10, 1e-3),
        other => panic!("--preset must be 1m, 3m or 10m, not {other}"),
    }
}

/// Written by `tokenize_corpus`.
#[derive(Deserialize)]
struct Meta {
    vocab_size: usize,
    end_of_text: usize,
}

/// Settings fixed at the start of a run and kept in the checkpoint.
#[derive(Clone, Serialize, Deserialize)]
struct RunConfig {
    preset: String,
    total_steps: usize,
    batch_size: usize,
    peak_lr: Float,
    warmup_steps: usize,
    eval_every: usize,
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    run: RunConfig,
    model: TransformerLm,
    optimizer: Optimizer,
    /// Steps done; training continues with this one.
    step: usize,
    /// Seconds spent training so far, over all sessions.
    seconds: f64,
}

#[derive(Serialize)]
struct Summary {
    preset: String,
    params: usize,
    /// Without the token and position embeddings and the output layer,
    /// the count Kaplan et al. (2020) use for scaling laws.
    non_embedding_params: usize,
    tokens: usize,
    steps: usize,
    final_val_loss: Float,
    hours: f64,
}

fn main() -> Result<(), NNError> {
    let mut args = common::Args::parse();
    let preset_name: String = args.get("preset", "1m".to_owned());
    let data: String =
        args.get("data", "data/corpus/electronics/tokens".to_owned());
    let out = args.get_opt("out");
    let tokens_per_param = args.get("tokens-per-param", 20.0f64);
    let fixed_tokens = args.get_opt("tokens");
    let batch_size = args.get("batch", 16usize);
    let lr = args.get_opt("lr");
    let n_evals = args.get("evals", 50usize).max(1);
    let checkpoint_minutes = args.get("checkpoint-minutes", 15.0f64);
    let prompt: String = args.get("prompt", "The resistor".to_owned());
    let show_samples = args.get("show-samples", false);
    args.finish();

    let data = PathBuf::from(data);
    let out = PathBuf::from(
        out.unwrap_or_else(|| format!("data/runs/{preset_name}")),
    );
    std::fs::create_dir_all(&out)?;
    let meta: Meta =
        serde_json::from_reader(File::open(data.join("meta.json"))?)?;
    let bpe = Bpe::load(data.join("tokenizer.json"))?;
    let train = TokenFile::open(data.join("train.bin"))?;
    let val = TokenFile::open(data.join("val.bin"))?;
    let (train, val) = (train.tokens(), val.tokens());
    let checkpoint_path = out.join("checkpoint.json");

    let Checkpoint {
        run,
        model,
        mut optimizer,
        step: first_step,
        seconds: seconds_before,
    } = if checkpoint_path.exists() {
        let checkpoint: Checkpoint = serde_json::from_reader(BufReader::new(
            File::open(&checkpoint_path)?,
        ))?;
        println!(
            "resuming {} at step {} of {} (its settings win over options)",
            checkpoint_path.display(),
            checkpoint.step,
            checkpoint.run.total_steps
        );
        truncate_log(&out.join("log.csv"), checkpoint.step)?;
        checkpoint
    } else {
        let (dim, n_layers, n_heads, preset_lr) = preset(&preset_name);
        let model = TransformerLm::new(TransformerLmConfig {
            vocab_size: meta.vocab_size,
            context_len: CONTEXT,
            dim,
            n_heads,
            n_layers,
        });
        let budget = match fixed_tokens {
            Some(tokens) => tokens.parse::<f64>().expect("--tokens number"),
            None => tokens_per_param * model.n_params() as f64,
        };
        let total_steps =
            ((budget / (batch_size * CONTEXT) as f64).ceil() as usize).max(1);
        let peak_lr = lr.map_or(preset_lr, |lr| lr.parse().expect("--lr"));
        let run = RunConfig {
            preset: preset_name.clone(),
            total_steps,
            batch_size,
            peak_lr,
            warmup_steps: (total_steps / 50).clamp(1, 1000),
            eval_every: (total_steps / n_evals).max(1),
        };
        // A new log for a new run.
        let mut log = File::create(out.join("log.csv"))?;
        writeln!(log, "step,tokens,train_loss,val_loss,learning_rate,hours")?;
        File::create(out.join("samples.txt"))?;
        Checkpoint {
            optimizer: Optimizer::adam_w(0.0, 0.01),
            run,
            model,
            step: 0,
            seconds: 0.0,
        }
    };

    let config = &model.config;
    assert_eq!(
        config.vocab_size, meta.vocab_size,
        "the checkpoint was trained on another vocabulary"
    );
    let tokens_per_step = run.batch_size * CONTEXT;
    let n_params = model.n_params();
    let non_embedding = n_params
        - model.token_embedding.params()[0].shape().0 * config.dim
        - CONTEXT * config.dim
        - (config.dim + 1) * config.vocab_size;
    println!(
        "data: {} M training tokens, {:.2} M validation tokens\n\
         model: {:.2} M parameters ({:.2} M without embeddings and output \
         layer); dim {}, {} layers, {} heads, context {CONTEXT}\n\
         run: {} steps of {tokens_per_step} tokens = {:.0} M tokens \
         ({:.2} passes over the training data), peak learning rate {}\n",
        train.len() / 1_000_000,
        val.len() as f64 / 1e6,
        n_params as f64 / 1e6,
        non_embedding as f64 / 1e6,
        config.dim,
        config.n_layers,
        config.n_heads,
        run.total_steps,
        (run.total_steps * tokens_per_step) as f64 / 1e6,
        (run.total_steps * tokens_per_step) as f64 / train.len() as f64,
        run.peak_lr
    );

    let val_starts = |n: usize| -> Vec<usize> {
        let last = val.len().checked_sub(CONTEXT + 1).expect("val too short");
        (0..n).map(|i| i * last / n.max(1)).collect()
    };
    let val_loss = |starts: &[usize]| -> Float {
        no_grad(|| {
            let losses: Vec<Float> = starts
                .chunks(run.batch_size)
                .map(|chunk| {
                    let (x, y) = windows_at(val, chunk, CONTEXT);
                    model.loss(&x, &y).item() * chunk.len() as Float
                })
                .collect();
            losses.iter().sum::<Float>() / starts.len() as Float
        })
    };
    let eval_starts = val_starts(VAL_WINDOWS);

    let params = model.params();
    let schedule = Schedule::warmup_cosine(
        run.peak_lr,
        run.warmup_steps,
        run.total_steps,
        run.peak_lr / 10.0,
    );
    let mut rng = ndarray_rand::rand::rng();
    let prompt_ids = bpe.encode(&prompt);
    let session_start = Instant::now();
    let mut last_save = Instant::now();
    let (mut loss_sum, mut loss_count): (Float, usize) = (0.0, 0);
    let seconds =
        |start: &Instant| seconds_before + start.elapsed().as_secs_f64();

    let bar = ProgressBar::new(run.total_steps as u64)
        .with_position(first_step as u64)
        .with_style(
            ProgressStyle::with_template(
                "{bar:30.cyan/blue} {percent:>3}%  step {pos}/{len}  {msg}",
            )
            .expect("valid template")
            .progress_chars("=> "),
        );
    let (mut last_train, mut last_val) = (String::from("-"), String::from("-"));
    for step in first_step..=run.total_steps {
        let finished = step == run.total_steps;
        if step % run.eval_every == 0 || finished {
            let loss = val_loss(&eval_starts);
            let train_loss = if loss_count > 0 {
                format!("{:.3}", loss_sum / loss_count as Float)
            } else {
                String::from("-")
            };
            let hours = seconds(&session_start) / 3600.0;
            let mut log =
                OpenOptions::new().append(true).open(out.join("log.csv"))?;
            writeln!(
                log,
                "{step},{},{},{loss:.4},{:.6},{hours:.4}",
                step * tokens_per_step,
                if loss_count > 0 {
                    format!("{:.4}", loss_sum / loss_count as Float)
                } else {
                    String::new()
                },
                schedule.at(step)
            )?;
            let text = decode(
                &bpe,
                meta.end_of_text,
                &model.generate(&prompt_ids, SAMPLE_TOKENS, 0.8, &mut rng),
            );
            let mut samples = OpenOptions::new()
                .append(true)
                .open(out.join("samples.txt"))?;
            writeln!(
                samples,
                "--- step {step}, validation loss {loss:.3}\n{text}\n"
            )?;
            if show_samples {
                bar.println(format!(
                    "step {step}: {:?}",
                    common::preview(&text, 120)
                ));
            }
            last_val = format!("{loss:.3}");
            last_train = train_loss;
            loss_sum = 0.0;
            loss_count = 0;
        }

        if step % 20 == 0 || finished {
            let per_step = if step > first_step {
                session_start.elapsed().as_secs_f64()
                    / (step - first_step) as f64
            } else {
                0.0
            };
            bar.set_position(step as u64);
            bar.set_message(format!(
                "train {last_train:>6}  val {last_val:>6}  lr {:.1e}  {:.0} ms/step  ETA {}",
                schedule.at(step),
                per_step * 1000.0,
                if per_step > 0.0 {
                    duration(per_step * (run.total_steps - step) as f64)
                } else {
                    "?".to_owned()
                }
            ));
        }

        let save_due =
            last_save.elapsed().as_secs_f64() > checkpoint_minutes * 60.0;
        if (save_due || finished) && step > first_step {
            save_checkpoint(
                &checkpoint_path,
                &CheckpointRef {
                    run: &run,
                    model: &model,
                    optimizer: &optimizer,
                    step,
                    seconds: seconds(&session_start),
                },
            )?;
            last_save = Instant::now();
        }
        if finished {
            break;
        }

        let (x, y) = sample_batch(train, run.batch_size, CONTEXT, &mut rng);
        let loss = model.loss(&x, &y);
        loss_sum += loss.item();
        loss_count += 1;
        for param in &params {
            param.zero_grad();
        }
        loss.backward();
        clip_grad_norm(&params, 1.0);
        optimizer.set_learning_rate(schedule.at(step));
        optimizer.step(&params);
    }

    println!("\nfinal validation loss on {FINAL_VAL_WINDOWS} windows ...");
    let summary = Summary {
        preset: run.preset.clone(),
        params: n_params,
        non_embedding_params: non_embedding,
        tokens: run.total_steps * tokens_per_step,
        steps: run.total_steps,
        final_val_loss: val_loss(&val_starts(FINAL_VAL_WINDOWS)),
        hours: seconds(&session_start) / 3600.0,
    };
    serde_json::to_writer_pretty(
        File::create(out.join("summary.json"))?,
        &summary,
    )?;
    println!(
        "final validation loss {:.3} after {} of training; wrote {}",
        summary.final_val_loss,
        duration(summary.hours * 3600.0),
        out.join("summary.json").display()
    );
    let text = decode(
        &bpe,
        meta.end_of_text,
        &model.generate(&prompt_ids, 200, 0.8, &mut rng),
    );
    println!("\n--- 200 tokens, temperature 0.8 ---\n{text}");
    Ok(())
}

/// The fields of [`Checkpoint`], borrowed, for saving.
#[derive(Serialize)]
struct CheckpointRef<'a> {
    run: &'a RunConfig,
    model: &'a TransformerLm,
    optimizer: &'a Optimizer,
    step: usize,
    seconds: f64,
}

/// Writes to a temporary file first, so stopping the program mid-write
/// never leaves a broken checkpoint.
fn save_checkpoint(
    path: &Path,
    checkpoint: &CheckpointRef,
) -> Result<(), NNError> {
    let tmp = path.with_extension("json.tmp");
    let mut writer = BufWriter::new(File::create(&tmp)?);
    serde_json::to_writer(&mut writer, checkpoint)?;
    writer.flush()?;
    drop(writer);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Token ids to text, with the end-of-text token shown as a marker.
fn decode(bpe: &Bpe, end_of_text: usize, ids: &[usize]) -> String {
    ids.split(|&id| id == end_of_text)
        .map(|part| bpe.decode(part))
        .collect::<Vec<_>>()
        .join("\n<|endoftext|>\n")
}

/// Drops the log rows from `first_step` on: they were written after the
/// checkpoint and are about to be written again.
fn truncate_log(path: &Path, first_step: usize) -> Result<(), NNError> {
    let log = std::fs::read_to_string(path)?;
    let kept: Vec<&str> = log
        .lines()
        .filter(|line| {
            line.split(',')
                .next()
                .and_then(|step| step.parse::<usize>().ok())
                .is_none_or(|step| step < first_step)
        })
        .collect();
    std::fs::write(path, kept.join("\n") + "\n")?;
    Ok(())
}

/// Seconds as "1 h 02 min", "4 min 05 s" or "12 s".
fn duration(seconds: f64) -> String {
    let s = seconds.round() as u64;
    let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
    if h > 0 {
        format!("{h} h {m:02} min")
    } else if m > 0 {
        format!("{m} min {s:02} s")
    } else {
        format!("{s} s")
    }
}
