mod common;

use common::{TINY, random};
use ndarray::{Array2, array};
use ndarray_rand::rand::SeedableRng;
use ndarray_rand::rand::rngs::StdRng;
use nn::Optimizer;
use nn::autograd::{GRADIENT_TOLERANCE, Tensor, check_gradients};
use nn::modules::MultiHeadAttention;
use nn::retrieval::{
    Bm25, TextEncoder, TextEncoderConfig, VectorIndex, contrastive_loss,
    ict_batch, recall_at_k, words,
};
use nn::text::{Document, split_passages, split_sentences};

// ---------------------------------------------------------------- passages

#[test]
fn split_sentences_handles_quotes_and_lowercase_continuations() {
    assert_eq!(
        split_sentences(
            "He said \"stop.\" Then he left. e.g. this stays. Done!"
        ),
        [
            "He said \"stop.\"",
            "Then he left. e.g. this stays.",
            "Done!"
        ]
    );
    assert_eq!(split_sentences("no end"), ["no end"]);
    assert!(split_sentences("   ").is_empty());
}

fn document(text: &str) -> Document {
    Document {
        source: "book.txt".into(),
        text: text.into(),
    }
}

#[test]
fn passages_join_short_paragraphs_and_cut_long_ones() {
    let short = "A short paragraph about lines and points in the plane.";
    let long =
        "This sentence is about geometry and has some length. ".repeat(20);
    let text = format!("{short}\n\n{short}\n\n{short}\n\n{long}");
    let passages = split_passages(&document(&text), 200);

    // The three short paragraphs fit in one or two passages.
    assert!(passages[0].text.starts_with(short));
    assert!(passages[0].text.len() > short.len());
    // No passage is much longer than the target.
    assert!(
        passages.iter().all(|p| p.text.len() <= 260),
        "{passages:#?}"
    );
    // Numbered from 1 with the source.
    assert_eq!(passages[0].number, 1);
    assert_eq!(passages[0].source, "book.txt");
}

#[test]
fn passages_drop_tables_and_index_lines() {
    let text = "Index: 12, 45, 78, 101, 202, 303, 404, 505, 606, 707, 808.\n\n\
                A real paragraph that talks about numbers in plain words, at length.";
    let passages = split_passages(&document(text), 50);
    assert_eq!(passages.len(), 1);
    assert!(passages[0].text.starts_with("A real paragraph"));
}

#[test]
fn passages_join_lines_within_a_paragraph() {
    let text = "One line of prose about the circle\nand the next line of the same paragraph.";
    let passages = split_passages(&document(text), 500);
    assert_eq!(
        passages[0].text,
        "One line of prose about the circle and the next line of the same paragraph."
    );
}

// ---------------------------------------------------------------- BM25 and index

#[test]
fn words_lowercases_and_splits_on_punctuation() {
    assert_eq!(
        words("Euclid's 5th Postulate!"),
        ["euclid", "s", "5th", "postulate"]
    );
}

#[test]
fn bm25_prefers_rare_matching_words() {
    let texts = [
        "the circle and the line",
        "the triangle has three angles",
        "the the the the the",
    ];
    let bm25 = Bm25::new(&texts);
    let hits = bm25.search("what is a triangle", 3);
    assert_eq!(hits[0].0, 1);
    // "the" is everywhere, so it barely matters.
    assert_eq!(bm25.search("the triangle", 1)[0].0, 1);
    assert_eq!(bm25.search("zebra", 1)[0].1, 0.0);
}

#[test]
fn vector_index_returns_best_dot_products_first() {
    let index = VectorIndex::new(array![[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]);
    let hits = index.search(array![0.0, 1.0].view(), 2);
    assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), [1, 2]);
}

#[test]
fn recall_counts_own_row_in_top_k() {
    let q = array![[1.0, 0.0], [1.0, 0.0]];
    let p = array![[1.0, 0.0], [0.9, 0.1]];
    // Query 0 finds passage 0 first; query 1 ranks its passage second.
    assert_eq!(recall_at_k(&q, &p, 1), 0.5);
    assert_eq!(recall_at_k(&q, &p, 2), 1.0);
}

// ---------------------------------------------------------------- training

#[test]
fn ict_batch_takes_one_sentence_out() {
    let passages: Vec<Vec<Vec<usize>>> = (0..4)
        .map(|p| {
            vec![
                vec![p * 100 + 1, p * 100 + 2],
                vec![p * 100 + 3],
                vec![p * 100 + 4],
            ]
        })
        .collect();
    let mut rng = StdRng::seed_from_u64(3);
    let (queries, contexts) = ict_batch(&passages, 4, 10, 10, 0.0, &mut rng);

    let mut seen = Vec::new();
    for (query, context) in queries.iter().zip(&contexts) {
        let passage = query[0] / 100;
        seen.push(passage);
        // The context is the rest of the same passage, in order.
        assert!(context.iter().all(|t| t / 100 == passage));
        assert!(!context.contains(&query[0]));
        assert_eq!(query.len() + context.len(), 4);
    }
    seen.sort_unstable();
    assert_eq!(seen, [0, 1, 2, 3], "distinct passages");
}

#[test]
fn ict_batch_cuts_long_contexts_around_the_gap() {
    let long: Vec<Vec<usize>> = (0..20).map(|i| vec![i]).collect();
    let mut rng = StdRng::seed_from_u64(1);
    let (queries, contexts) = ict_batch(&[long], 1, 5, 6, 0.0, &mut rng);
    let taken = queries[0][0];
    assert_eq!(contexts[0].len(), 6);
    // The window holds a neighbour of the removed sentence.
    assert!(
        contexts[0]
            .iter()
            .any(|&t| t + 1 == taken || t == taken + 1)
    );
}

#[test]
fn contrastive_loss_is_low_for_matching_pairs() {
    let identity = Tensor::new(Array2::eye(4));
    let matched = contrastive_loss(&identity, &identity, 0.05).item();
    let shifted = Tensor::new(array![
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0]
    ]);
    let mismatched = contrastive_loss(&identity, &shifted, 0.05).item();
    assert!(matched < 1e-6, "{matched}");
    assert!(mismatched > 10.0, "{mismatched}");
}

#[test]
fn contrastive_loss_gradients_match_numeric() {
    let q = Tensor::param(random(3, 4, -1.0, 1.0));
    let p = Tensor::param(random(3, 4, -1.0, 1.0));
    let error = check_gradients(&[q.clone(), p.clone()], || {
        contrastive_loss(&q, &p, 0.5)
    });
    assert!(error < GRADIENT_TOLERANCE, "{error}");
}

// ---------------------------------------------------------------- encoder

fn tiny_encoder() -> TextEncoder {
    TextEncoder::new(TextEncoderConfig {
        vocab_size: 12,
        max_len: 6,
        dim: 8,
        n_heads: 2,
        n_layers: 1,
    })
}

#[test]
fn encoder_outputs_unit_vectors_for_ragged_input() {
    let encoder = tiny_encoder();
    let out =
        encoder.forward(&[vec![1, 2, 3], vec![4], vec![5, 6, 7, 8, 9, 10, 11]]);
    assert_eq!(out.shape2(), (3, 8));
    for row in out.value().rows() {
        assert!((row.dot(&row) - 1.0).abs() < TINY);
    }
}

#[test]
fn encoder_result_does_not_depend_on_batch_neighbours() {
    let encoder = tiny_encoder();
    let alone = encoder.encode(&[vec![1, 2, 3]], 1);
    let together = encoder.encode(&[vec![9, 9], vec![1, 2, 3], vec![4]], 8);
    for (a, b) in alone.row(0).iter().zip(together.row(1)) {
        assert!((a - b).abs() < TINY);
    }
    // Empty sequences get a zero vector instead of a panic.
    let with_empty = encoder.encode(&[vec![], vec![1]], 8);
    assert!(with_empty.row(0).iter().all(|&v| v == 0.0));
}

#[test]
fn attention_with_ragged_lengths_gradients_match_numeric() {
    let attention = MultiHeadAttention::new(4, 2);
    let x = Tensor::param(random(5, 4, -1.0, 1.0));
    let w = Tensor::new(random(5, 4, -1.0, 1.0));
    let mut params = attention.params();
    params.push(x.clone());
    let error = check_gradients(&params, || {
        attention.forward(&x, &[2, 3], false).mul(&w).sum()
    });
    assert!(error < GRADIENT_TOLERANCE, "{error}");
}

/// Ten "topics", each a passage of tokens from its own range. The encoder
/// must learn to match a sentence to its passage.
#[test]
fn encoder_learns_the_inverse_cloze_task() {
    let mut rng = StdRng::seed_from_u64(5);
    let passages: Vec<Vec<Vec<usize>>> = (0..10)
        .map(|topic| {
            (0..3)
                .map(|s| {
                    (0..3).map(|t| 1 + topic + 10 * ((s + t) % 2)).collect()
                })
                .collect()
        })
        .collect();
    let encoder = TextEncoder::new(TextEncoderConfig {
        vocab_size: 21,
        max_len: 12,
        dim: 16,
        n_heads: 2,
        n_layers: 1,
    });
    let params = encoder.params();
    let mut optimizer = Optimizer::adam(0.01);

    let (eval_q, eval_c) = ict_batch(&passages, 10, 12, 12, 0.0, &mut rng);
    for _ in 0..60 {
        let (q, c) = ict_batch(&passages, 10, 12, 12, 0.0, &mut rng);
        let loss =
            contrastive_loss(&encoder.forward(&q), &encoder.forward(&c), 0.1);
        for p in &params {
            p.zero_grad();
        }
        loss.backward();
        optimizer.step(&params);
    }
    let recall = recall_at_k(
        &encoder.encode(&eval_q, 10),
        &encoder.encode(&eval_c, 10),
        1,
    );
    assert!(recall >= 0.9, "top-1 recall {recall}");
}
