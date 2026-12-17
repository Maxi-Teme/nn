//! Step 6 of the roadmap: answer a question with a span of the corpus.
//!
//! cargo run --release --example reader [--option value ...]
//!
//! Builds on the retrieval example (step 5); run that first, it saves
//! `data/models/retrieval.json` with the tokenizer, the encoder and the
//! passages.
//!
//! 1. Makes question-answer pairs out of the passages themselves, with
//!    recurring span selection: a phrase that occurs in two neighbouring
//!    passages is masked in one ("the question") and must be found in the
//!    other ("the answer"). No labels, only the raw text.
//! 2. Trains a reader on them: a bidirectional transformer that reads
//!    `question [MASK] [SEP] passage` and scores where the answer starts
//!    and ends.
//! 3. Answers questions: the retriever (encoder and BM25) finds candidate
//!    passages, the reader marks the best span in each, and the span with
//!    the highest score wins, shown with its source. Answers start and
//!    end on whole words, and an answer made only of words from the
//!    question is skipped.
//!
//! Options (defaults in brackets):
//!
//! - input: --retrieval [data/models/retrieval.json]
//! - model: --dim [128] --layers [2] --heads [4] --max-question [48]
//!   --max-len [176] tokens (question, separator and passage)
//! - training: --steps [2000] --batch [16] --lr [0.0005]
//!   --eval-every [250] --max-span [4] tokens
//! - files: --save [data/models/reader.json]; --load PATH skips training
//! - questions: --question "first?|second?" (default: a few about the
//!   maths books), --passages [5] per search method, --max-answer [8]
//!   tokens, --interactive [false] to type questions
//!
//! Ask your own questions about a trained reader:
//! `--load data/models/reader.json --interactive true`.

mod common;

use nn::Float;
use std::collections::BTreeSet;
use std::io::{BufRead, Write};
use std::time::Instant;

use ndarray_rand::rand::SeedableRng;
use ndarray_rand::rand::rngs::StdRng;
use ndarray_rand::rand::seq::{IndexedRandom, SliceRandom};
use nn::reader::{
    Reader, ReaderConfig, SpanExample, SpanSettings, recurring_span_examples,
};
use nn::retrieval::{Bm25, Retriever};
use nn::schedule::Schedule;
use nn::{NNError, Optimizer};

const QUESTIONS: &str = "Is Euclidean geometry true?|\
How did the Hindus write the number zero?|\
What is the probability of an event?|\
What is a syllogism?|\
How do the inhabitants of Flatland see each other?|\
Who discovered non-Euclidean geometry?";

fn main() -> Result<(), NNError> {
    let mut args = common::Args::parse();
    let retrieval_path: String =
        args.get("retrieval", "data/models/retrieval.json".to_owned());
    let dim = args.get("dim", 128);
    let n_layers = args.get("layers", 2);
    let n_heads = args.get("heads", 4);
    let max_question = args.get("max-question", 48);
    let max_len = args.get("max-len", 176);
    let steps = args.get("steps", 2000);
    let batch_size = args.get("batch", 16);
    let peak_lr = args.get("lr", 5e-4);
    let eval_every = args.get("eval-every", 250).max(1);
    let max_span = args.get("max-span", 4);
    let save_path: String =
        args.get("save", "data/models/reader.json".to_owned());
    let load_path = args.get_opt("load");
    let questions: String = args.get("question", QUESTIONS.to_owned());
    let n_passages = args.get("passages", 5);
    let max_answer = args.get("max-answer", 8);
    let interactive = args.get("interactive", false);
    args.finish();

    if !std::path::Path::new(&retrieval_path).exists() {
        eprintln!(
            "{retrieval_path} not found. Train the retriever first:\n  \
             cargo run --release --example retrieval"
        );
        std::process::exit(1);
    }
    let retriever = Retriever::load(&retrieval_path)?;
    println!(
        "loaded {retrieval_path}: {} passages",
        retriever.passages.len()
    );

    let reader = match load_path {
        Some(path) => {
            let reader = Reader::load(&path)?;
            println!("loaded {path}");
            reader
        }
        None => {
            let reader = train(
                &retriever,
                &TrainSettings {
                    config: ReaderConfig {
                        max_question,
                        max_len,
                        dim,
                        n_heads,
                        n_layers,
                    },
                    steps,
                    batch_size,
                    peak_lr,
                    eval_every,
                    max_span,
                },
            )?;
            if let Some(dir) = std::path::Path::new(&save_path).parent() {
                std::fs::create_dir_all(dir)?;
            }
            reader.save(&save_path)?;
            println!("saved {save_path}");
            reader
        }
    };

    let texts: Vec<&str> =
        retriever.passages.iter().map(|p| p.text.as_str()).collect();
    let bm25 = Bm25::new(&texts);
    let qa = Qa {
        retriever: &retriever,
        bm25: &bm25,
        reader: &reader,
        n_passages,
        max_answer,
    };

    for question in questions.split('|').filter(|q| !q.trim().is_empty()) {
        qa.answer(question.trim());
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
            qa.answer(line.trim());
        }
    }
    Ok(())
}

/// Retriever and reader together: question in, answer span out.
struct Qa<'a> {
    retriever: &'a Retriever,
    bm25: &'a Bm25,
    reader: &'a Reader,
    n_passages: usize,
    max_answer: usize,
}

impl Qa<'_> {
    fn answer(&self, question: &str) {
        let tokenizer = &self.retriever.tokenizer;
        // Candidates from both search methods: they miss different things.
        let candidates: BTreeSet<usize> = self
            .retriever
            .search(question, self.n_passages)
            .into_iter()
            .chain(self.bm25.search(question, self.n_passages))
            .map(|(i, _)| i)
            .collect();

        let question_tokens = tokenizer.encode(question);
        let mut answers: Vec<(usize, Vec<usize>, nn::reader::SpanAnswer)> =
            candidates
                .into_iter()
                .filter_map(|i| {
                    let tokens =
                        tokenizer.encode(&self.retriever.passages[i].text);
                    let span = self.reader.answer(
                        &question_tokens,
                        &tokens,
                        self.max_answer,
                        tokenizer,
                    )?;
                    Some((i, tokens, span))
                })
                .collect();
        answers.sort_by(|a, b| b.2.score.total_cmp(&a.2.score));

        println!("\n=== {question}");
        for (rank, (i, tokens, span)) in answers.iter().take(3).enumerate() {
            let passage = &self.retriever.passages[*i];
            let answer = tokenizer.decode(&tokens[span.start..=span.end]);
            println!(
                "{}. {:?}  [{} #{}, score {:.2}]",
                rank + 1,
                answer.trim(),
                passage.source,
                passage.number,
                span.score
            );
            if rank == 0 {
                // The span in its context, marked with [[ ]].
                let from = span.start.saturating_sub(30);
                let to = (span.end + 31).min(tokens.len());
                println!(
                    "   ...{}[[{}]]{}...",
                    tokenizer.decode(&tokens[from..span.start]),
                    answer,
                    tokenizer.decode(&tokens[span.end + 1..to])
                );
            }
        }
    }
}

struct TrainSettings {
    config: ReaderConfig,
    steps: usize,
    batch_size: usize,
    peak_lr: Float,
    eval_every: usize,
    max_span: usize,
}

fn train(retriever: &Retriever, s: &TrainSettings) -> Result<Reader, NNError> {
    let reader = Reader::new(s.config.clone(), &retriever.tokenizer);

    // --- 1. Recurring spans -------------------------------------------
    // Passages grouped by document, in reading order, so that neighbours
    // are neighbours in the book.
    let start = Instant::now();
    let mut documents: Vec<Vec<Vec<usize>>> = Vec::new();
    let mut last_source: Option<&str> = None;
    for passage in &retriever.passages {
        if last_source != Some(passage.source.as_str()) {
            documents.push(Vec::new());
            last_source = Some(&passage.source);
        }
        if let Some(document) = documents.last_mut() {
            document.push(retriever.tokenizer.encode(&passage.text));
        }
    }
    let settings = SpanSettings {
        max_span: s.max_span,
        max_question: s.config.max_question,
        max_passage: s.config.max_len - s.config.max_question - 1,
        neighbours: 2,
        per_pair: 2,
        mask_token: reader.mask_token(),
    };
    let mut rng = StdRng::seed_from_u64(0);
    let mut examples = recurring_span_examples(
        &documents,
        &retriever.tokenizer,
        &settings,
        &mut rng,
    );
    examples.shuffle(&mut rng);
    let n_eval = (examples.len() / 20).clamp(1, 300);
    let eval_set = examples.split_off(examples.len().saturating_sub(n_eval));
    let train_set = examples;
    assert!(
        train_set.len() >= s.batch_size,
        "only {} training examples; use a larger corpus",
        train_set.len()
    );
    println!(
        "recurring spans: {} training examples, {} held out ({:.0} s)",
        train_set.len(),
        eval_set.len(),
        start.elapsed().as_secs_f64()
    );
    let show = &eval_set[0];
    let decode = |tokens: &[usize]| {
        tokens
            .iter()
            .map(|&t| {
                if t == reader.mask_token() {
                    " [MASK]".to_owned()
                } else {
                    retriever.tokenizer.decode(&[t])
                }
            })
            .collect::<String>()
    };
    println!(
        "for example:\n  question: {}\n  passage:  {}\n  answer:   {:?}\n",
        common::preview(&decode(&show.question), 300),
        common::preview(&decode(&show.passage), 300),
        decode(&show.passage[show.start..=show.end]).trim()
    );

    // --- 2. Training ----------------------------------------------------
    let params = reader.params();
    println!(
        "reader: {} parameters; {} steps of {} examples\n",
        reader.n_params(),
        s.steps,
        s.batch_size
    );
    println!(
        "Held-out check: exact match = predicted span equals the masked \
         phrase.\nGuessing the start at random would be right about \
         {:.1} % of the time.\n",
        100.0
            * eval_set
                .iter()
                .map(|e| 1.0 / e.passage.len() as Float)
                .sum::<Float>()
            / eval_set.len() as Float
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
            let (exact, start_right) = evaluate(&reader, &eval_set, s.max_span);
            let left = start.elapsed().as_secs_f64() / step.max(1) as f64
                * (s.steps - step) as f64
                / 60.0;
            println!(
                "step {step:5}  train loss {recent_loss:.3}  held-out exact match \
                 {:5.1} %  start right {:5.1} %  ({:.0} s, ~{left:.0} min left)",
                100.0 * exact,
                100.0 * start_right,
                start.elapsed().as_secs_f64()
            );
        }
        if step == s.steps {
            break;
        }

        let batch: Vec<SpanExample> = train_set
            .choose_multiple(&mut train_rng, s.batch_size)
            .cloned()
            .collect();
        let loss = reader.loss(&batch);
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
    Ok(reader)
}

/// Share of examples where the predicted span is exactly the answer, and
/// where at least its start is.
fn evaluate(
    reader: &Reader,
    examples: &[SpanExample],
    max_span: usize,
) -> (Float, Float) {
    let mut exact = 0;
    let mut start_right = 0;
    for e in examples {
        if let Some(span) = reader.best_span(&e.question, &e.passage, max_span)
        {
            start_right += usize::from(span.start == e.start);
            exact += usize::from(span.start == e.start && span.end == e.end);
        }
    }
    let n = examples.len().max(1) as Float;
    (exact as Float / n, start_right as Float / n)
}
