mod common;

use ndarray_rand::rand::rngs::StdRng;
use ndarray_rand::rand::seq::SliceRandom;
use ndarray_rand::rand::{Rng, SeedableRng};
use nn::Optimizer;
use nn::autograd::GRADIENT_TOLERANCE;
use nn::autograd::check_gradients;
use nn::reader::{
    Reader, ReaderConfig, SpanExample, SpanSettings, WordBoundaries,
    recurring_span_examples,
};
use nn::text::Bpe;

/// A tokenizer without merges: every byte is a token, id = byte value.
fn byte_tokenizer() -> Bpe {
    let bpe = Bpe::train("", 256);
    assert_eq!(bpe.vocab_size(), 256);
    assert_eq!(bpe.token_bytes(b'a' as usize), b"a");
    bpe
}

fn bytes(text: &str) -> Vec<usize> {
    text.bytes().map(usize::from).collect()
}

fn tiny_reader(bpe: &Bpe) -> Reader {
    Reader::new(
        ReaderConfig {
            max_question: 8,
            max_len: 40,
            dim: 8,
            n_heads: 2,
            n_layers: 1,
        },
        bpe,
    )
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
fn word_boundaries_never_split_a_word() {
    let words = WordBoundaries::new(&byte_tokenizer());
    let tokens = bytes("Rus sell.");
    let flags = |v: Vec<bool>| -> String {
        v.into_iter().map(|b| if b { '1' } else { '0' }).collect()
    };
    // R u s _ s e l l .
    assert_eq!(flags(words.starts(&tokens)), "100110001");
    assert_eq!(flags(words.ends(&tokens)), "001100011");
}

#[test]
// ReLU kinks and f32 rounding make finite differences over a whole
// network unreliable; this check needs f64.
#[cfg_attr(
    not(feature = "f64"),
    ignore = "needs f64: cargo test --features f64"
)]
fn reader_loss_gradients_match_numeric() {
    let reader = tiny_reader(&byte_tokenizer());
    let mask = reader.mask_token();
    let examples = vec![
        SpanExample {
            question: vec![b'q' as usize, mask],
            passage: bytes(" ab cd"),
            start: 0,
            end: 2,
        },
        SpanExample {
            question: vec![mask],
            passage: bytes("xy"),
            start: 0,
            end: 1,
        },
    ];
    let params = reader.params();
    let error = check_gradients(&params, || reader.loss(&examples));
    assert!(error < GRADIENT_TOLERANCE, "{error}");
}

#[test]
#[should_panic(expected = "word boundaries")]
fn reader_loss_rejects_answers_inside_words() {
    let reader = tiny_reader(&byte_tokenizer());
    reader.loss(&[SpanExample {
        question: vec![reader.mask_token()],
        passage: bytes("Aryans"),
        start: 2,
        end: 2,
    }]);
}

#[test]
fn answers_are_whole_words_and_not_question_words() {
    let bpe = byte_tokenizer();
    let words = WordBoundaries::new(&bpe);
    // Random weights: whatever it picks must follow the rules.
    for seed in 0..5 {
        let reader = tiny_reader(&bpe);
        let passage = bytes("Flatland is a land of Aryans");
        let (starts, ends) = (words.starts(&passage), words.ends(&passage));
        for max_answer in 1..10 {
            let span = reader
                .answer(&bytes("Flatland?"), &passage, max_answer, &bpe)
                .unwrap_or_else(|| panic!("seed {seed}: no answer"));
            assert!(span.end - span.start < max_answer);
            assert!(starts[span.start] && ends[span.end]);
            let text = bpe.decode(&passage[span.start..=span.end]);
            assert!(
                nn::retrieval::words(&text).iter().any(|w| w != "flatland"),
                "{text:?}"
            );
        }
    }
    assert!(tiny_reader(&bpe).answer(&[1], &[], 3, &bpe).is_none());
}

#[test]
fn reader_save_load_round_trip() {
    let bpe = byte_tokenizer();
    let reader = tiny_reader(&bpe);
    let path = common::temp_path("reader.json");
    reader.save(&path).unwrap();
    let loaded = Reader::load(&path).unwrap();
    let (q, p) = (bytes("who?"), bytes("an answer here"));
    assert_eq!(
        reader.answer(&q, &p, 4, &bpe),
        loaded.answer(&q, &p, 4, &bpe)
    );
}

/// The question names one symbol; the answer is where that symbol sits
/// in the passage. The reader must learn to match question and passage.
/// Punctuation bytes are used so that every token is a word of its own.
#[test]
fn reader_learns_to_find_the_question_token() {
    let bpe = byte_tokenizer();
    let reader = Reader::new(
        ReaderConfig {
            max_question: 2,
            max_len: 10,
            dim: 32,
            n_heads: 4,
            n_layers: 1,
        },
        &bpe,
    );
    let mask = reader.mask_token();
    let mut rng = StdRng::seed_from_u64(3);
    let example = |rng: &mut StdRng| {
        // "!" to ",": twelve symbols.
        let mut symbols: Vec<usize> = (b'!'..=b',').map(usize::from).collect();
        symbols.shuffle(rng);
        let passage = symbols[..6].to_vec();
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
    for _ in 0..400 {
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
