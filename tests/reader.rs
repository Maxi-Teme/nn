mod common;

use ndarray_rand::rand::rngs::StdRng;
use ndarray_rand::rand::seq::SliceRandom;
use ndarray_rand::rand::{Rng, SeedableRng};
use nn::Optimizer;
use nn::autograd::check_gradients;
use nn::reader::{
    Reader, ReaderConfig, SpanExample, SpanSettings, recurring_span_examples,
};
use nn::text::Bpe;

fn tiny_reader(vocab_size: usize) -> Reader {
    Reader::new(ReaderConfig {
        vocab_size,
        max_question: 4,
        max_len: 12,
        dim: 8,
        n_heads: 2,
        n_layers: 1,
    })
}

// ------------------------------------------------------------ spans

fn settings(mask_token: usize) -> SpanSettings {
    SpanSettings {
        max_span: 4,
        max_question: 64,
        max_passage: 64,
        neighbours: 1,
        per_pair: 3,
        mask_token,
    }
}

#[test]
fn recurring_span_is_masked_in_question_and_found_in_passage() {
    let a = "The parallel postulate cannot be proved.";
    let b = "Euclid stated the parallel postulate as an axiom.";
    let bpe = Bpe::train(&format!("{a}\n{b}"), 300);
    let mask = bpe.vocab_size() + 1;
    let documents = vec![vec![bpe.encode(a), bpe.encode(b)]];
    let mut rng = StdRng::seed_from_u64(0);

    let examples =
        recurring_span_examples(&documents, &bpe, &settings(mask), &mut rng);
    assert_eq!(examples.len(), 1, "{examples:?}");
    let e = &examples[0];
    let answer = bpe.decode(&e.passage[e.start..=e.end]);
    assert_eq!(answer, " parallel postulate");
    assert_eq!(e.passage, bpe.encode(b));
    // The phrase is gone from the question, the mask stands in its place.
    let words: Vec<usize> =
        e.question.iter().copied().filter(|&t| t != mask).collect();
    assert_eq!(bpe.decode(&words), "The cannot be proved.");
    assert_eq!(e.question.iter().filter(|&&t| t == mask).count(), 1);
}

#[test]
fn common_words_partial_words_and_ambiguous_phrases_are_skipped() {
    // "which" is a stopword, "theorem" only occurs inside "theorems" in
    // B, and "circle" occurs twice in B, so nothing qualifies.
    let a = "which theorem about the circle";
    let b = "which theorems, a circle and another circle";
    let bpe = Bpe::train(&format!("{a}\n{b}"), 300);
    let documents = vec![vec![
        bpe.encode(&format!(" {a}")),
        bpe.encode(&format!(" {b}")),
    ]];
    let mut rng = StdRng::seed_from_u64(0);
    let examples = recurring_span_examples(
        &documents,
        &bpe,
        &settings(bpe.vocab_size() + 1),
        &mut rng,
    );
    assert!(examples.is_empty(), "{examples:?}");
}

#[test]
fn long_passages_are_cut_around_the_answer() {
    let filler = |n: usize| " and so on".repeat(n);
    let a = format!("We meet Lobachevski here.{}", filler(30));
    let b = format!("{} Lobachevski again.{}", filler(30), filler(30));
    let bpe = Bpe::train(&format!("{a}\n{b}"), 300);
    let documents = vec![vec![bpe.encode(&a), bpe.encode(&b)]];
    let mut s = settings(bpe.vocab_size() + 1);
    s.max_question = 10;
    s.max_passage = 20;
    let mut rng = StdRng::seed_from_u64(0);
    let examples = recurring_span_examples(&documents, &bpe, &s, &mut rng);
    assert_eq!(examples.len(), 1, "{examples:?}");
    let e = &examples[0];
    assert!(e.question.len() <= 10 && e.passage.len() <= 20);
    assert_eq!(bpe.decode(&e.passage[e.start..=e.end]), " Lobachevski");
}

// ------------------------------------------------------------ model

#[test]
fn reader_loss_gradients_match_numeric() {
    let reader = tiny_reader(10);
    let mask = reader.mask_token();
    let examples = vec![
        SpanExample {
            question: vec![1, mask, 2],
            passage: vec![3, 4, 5, 6],
            start: 1,
            end: 2,
        },
        SpanExample {
            question: vec![mask],
            passage: vec![7, 8],
            start: 0,
            end: 0,
        },
    ];
    let params = reader.params();
    let error = check_gradients(&params, || reader.loss(&examples));
    assert!(error < 1e-6, "{error}");
}

#[test]
fn best_span_stays_inside_the_passage_and_length_limit() {
    let reader = tiny_reader(10);
    let passage = [3, 4, 5, 6, 7];
    for max_answer in 1..4 {
        let span = reader.answer(&[1, 2], &passage, max_answer).unwrap();
        assert!(span.start <= span.end && span.end < passage.len());
        assert!(span.end - span.start < max_answer);
        assert!(span.score.is_finite());
    }
    assert!(reader.answer(&[1], &[], 3).is_none());
}

#[test]
fn reader_save_load_round_trip() {
    let reader = tiny_reader(10);
    let path = common::temp_path("reader.json");
    reader.save(&path).unwrap();
    let loaded = Reader::load(&path).unwrap();
    assert_eq!(
        reader.answer(&[1, 2], &[3, 4, 5], 2),
        loaded.answer(&[1, 2], &[3, 4, 5], 2)
    );
}

/// The question names one token; the answer is where that token sits in
/// the passage. The reader must learn to match question and passage.
#[test]
fn reader_learns_to_find_the_question_token() {
    let vocab = 12;
    let reader = Reader::new(ReaderConfig {
        vocab_size: vocab,
        max_question: 2,
        max_len: 10,
        dim: 16,
        n_heads: 2,
        n_layers: 1,
    });
    let mask = reader.mask_token();
    let mut rng = StdRng::seed_from_u64(3);
    let example = |rng: &mut StdRng| {
        let mut tokens: Vec<usize> = (0..vocab).collect();
        tokens.shuffle(rng);
        let passage = tokens[..6].to_vec();
        let at = rng.random_range(0..6);
        SpanExample {
            question: vec![passage[at], mask],
            passage,
            start: at,
            end: at,
        }
    };
    let params = reader.params();
    let mut optimizer = Optimizer::adam(0.01);
    for _ in 0..300 {
        let batch: Vec<SpanExample> =
            (0..16).map(|_| example(&mut rng)).collect();
        let loss = reader.loss(&batch);
        for p in &params {
            p.zero_grad();
        }
        loss.backward();
        optimizer.step(&params);
    }
    let correct = (0..100)
        .filter(|_| {
            let e = example(&mut rng);
            let span = reader.best_span(&e.question, &e.passage, 1).unwrap();
            span.start == e.start
        })
        .count();
    assert!(correct >= 90, "{correct} of 100 correct");
}
