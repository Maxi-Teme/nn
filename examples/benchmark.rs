//! Speed check: milliseconds per training step for the models of the
//! examples, on random data. Nothing is learned or saved.
//!
//! cargo run --release --example benchmark [--steps 10]
//! cargo run --release --features accelerate --example benchmark
//!
//! A step is a forward pass, the backward pass and an Adam update:
//!
//! - lm: the GPT-style language model of `char_transformer` with BPE
//!   (1.3M parameters), 16 sequences of 128 tokens
//! - encoder: the retrieval encoder, 32 query/passage pairs (queries 30
//!   tokens, passages 120)
//! - reader: the reader, 16 question/passage pairs of 176 tokens

mod common;

use std::time::Instant;

use ndarray_rand::rand::rngs::StdRng;
use ndarray_rand::rand::{Rng, SeedableRng};
use nn::Optimizer;
use nn::autograd::Tensor;
use nn::language_model::{TransformerLm, TransformerLmConfig};
use nn::reader::{Reader, ReaderConfig, SpanExample};
use nn::retrieval::{TextEncoder, TextEncoderConfig, contrastive_loss};
use nn::text::Bpe;

fn main() {
    let mut args = common::Args::parse();
    let steps = args.get("steps", 10usize).max(1);
    let only: String = args.get("only", "all".to_owned());
    args.finish();
    let mut rng = StdRng::seed_from_u64(0);
    let mut tokens = |n: usize, vocab: usize| -> Vec<usize> {
        (0..n).map(|_| rng.random_range(0..vocab)).collect()
    };

    println!("ms per training step (mean of {steps}, after 2 warm-up steps)");

    if only == "all" || only == "lm" {
        let model = TransformerLm::new(TransformerLmConfig {
            vocab_size: 2000,
            context_len: 128,
            dim: 128,
            n_heads: 4,
            n_layers: 4,
        });
        let inputs: Vec<Vec<usize>> =
            (0..16).map(|_| tokens(128, 2000)).collect();
        let targets: Vec<Vec<usize>> =
            (0..16).map(|_| tokens(128, 2000)).collect();
        let params = model.params();
        report("lm", model.n_params(), steps, &params, || {
            model.loss(&inputs, &targets)
        });
    }

    if only == "all" || only == "encoder" {
        let encoder = TextEncoder::new(TextEncoderConfig {
            vocab_size: 4000,
            max_len: 128,
            dim: 128,
            n_heads: 4,
            n_layers: 2,
        });
        let queries: Vec<Vec<usize>> =
            (0..32).map(|_| tokens(30, 4000)).collect();
        let passages: Vec<Vec<usize>> =
            (0..32).map(|_| tokens(120, 4000)).collect();
        let params = encoder.params();
        report("encoder", encoder.n_params(), steps, &params, || {
            contrastive_loss(
                &encoder.forward(&queries),
                &encoder.forward(&passages),
                0.05,
            )
        });
    }

    if only == "all" || only == "reader" {
        // A byte-level tokenizer: the vocabulary size barely matters here.
        let bpe = Bpe::train("", 256);
        let reader = Reader::new(
            ReaderConfig {
                max_question: 48,
                max_len: 176,
                dim: 128,
                n_heads: 4,
                n_layers: 2,
            },
            &bpe,
        );
        let mask = reader.mask_token();
        // Bytes 33..48 are punctuation: every position is a word boundary.
        let examples: Vec<SpanExample> = (0..16)
            .map(|_| {
                let mut question: Vec<usize> =
                    tokens(47, 15).into_iter().map(|t| t + 33).collect();
                question.push(mask);
                SpanExample {
                    question,
                    passage: tokens(127, 15)
                        .into_iter()
                        .map(|t| t + 33)
                        .collect(),
                    start: 10,
                    end: 12,
                }
            })
            .collect();
        let params = reader.params();
        report("reader", reader.n_params(), steps, &params, || {
            reader.loss(&examples)
        });
    }
}

/// Times `steps` training steps of `loss` and prints the mean.
fn report(
    name: &str,
    n_params: usize,
    steps: usize,
    params: &[Tensor],
    loss: impl Fn() -> Tensor,
) {
    let mut optimizer = Optimizer::adam(1e-4);
    let mut step = || {
        let loss = loss();
        for p in params {
            p.zero_grad();
        }
        loss.backward();
        optimizer.step(params);
    };
    step();
    step();
    let start = Instant::now();
    for _ in 0..steps {
        step();
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / steps as f64;
    println!("{name:8} {:>9} parameters  {ms:8.1} ms", n_params);
}
