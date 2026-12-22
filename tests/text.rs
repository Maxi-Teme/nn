mod common;

use common::temp_path;
use nn::autograd::GRADIENT_TOLERANCE;
use nn::autograd::check_gradients;
use nn::text::{Bpe, clean_text, load_corpus, pre_tokenize};
use nn::word2vec::{Word2Vec, Word2VecConfig, cosine_similarity};

const TEXT: &str = "the cat sat on the mat. the cat ate the rat. \
                    a cat, a mat, a rat: that is all.\n\nThe end, 2024.";

// ---------------------------------------------------------------- pre_tokenize

#[test]
fn pre_tokenize_is_lossless() {
    for text in [TEXT, "  two  spaces\n\n\tand tabs ", "Ünïcödé — ok?", ""]
    {
        assert_eq!(pre_tokenize(text).concat(), text);
    }
}

#[test]
fn pre_tokenize_attaches_one_leading_space() {
    assert_eq!(pre_tokenize("a  b"), ["a", " ", " b"]);
    assert_eq!(pre_tokenize("x, (y)"), ["x", ",", " (", "y", ")"]);
    assert_eq!(pre_tokenize("don't"), ["don't"]);
}

// ---------------------------------------------------------------- BPE

#[test]
fn bpe_round_trips_any_text() {
    let bpe = Bpe::train(TEXT, 300);
    for text in [TEXT, "unseen words: zebra, 42, Ünïcödé ✓", ""] {
        assert_eq!(bpe.decode(&bpe.encode(text)), text);
    }
}

#[test]
fn bpe_learns_frequent_words_as_single_tokens() {
    let bpe = Bpe::train(TEXT, 300);
    assert!(bpe.vocab_size() > 256);
    let cat = bpe.token_id(" cat").expect("' cat' is frequent");
    assert_eq!(bpe.encode(" cat"), [cat]);
    // Merges shorten the text.
    assert!(bpe.encode(TEXT).len() < TEXT.len() * 2 / 3);
}

#[test]
fn bpe_first_merge_is_the_most_frequent_pair() {
    // "ab" occurs 3 times, every other pair at most once.
    let bpe = Bpe::train("ab ab ab", 257);
    assert_eq!(bpe.vocab_size(), 257);
    assert_eq!(bpe.token_bytes(256), b"ab");
}

#[test]
fn bpe_stops_when_no_pair_repeats() {
    let bpe = Bpe::train("abc", 1000);
    assert_eq!(bpe.vocab_size(), 256);
}

#[test]
fn bpe_save_load_encodes_identically() {
    let bpe = Bpe::train(TEXT, 300);
    let path = temp_path("bpe_save_load");
    bpe.save(&path).unwrap();
    let loaded = Bpe::load(&path).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(loaded.encode(TEXT), bpe.encode(TEXT));
    assert_eq!(loaded.vocab_size(), bpe.vocab_size());
}

#[test]
fn bpe_rejects_merges_with_unknown_tokens() {
    /// The fields a `Bpe` is saved as.
    #[derive(serde::Serialize)]
    struct Saved {
        merges: Vec<(usize, usize)>,
    }
    let path = temp_path("bpe_unknown_token");
    // Token 300 does not exist yet when the first merge is made.
    nn::format::save(
        &Saved {
            merges: vec![(1, 300)],
        },
        &path,
    )
    .unwrap();
    let result = Bpe::load(&path);
    std::fs::remove_file(&path).ok();
    assert!(result.is_err());
}

// ---------------------------------------------------------------- corpus

#[test]
fn clean_text_strips_gutenberg_boilerplate() {
    let raw = "License stuff\r\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n\
               Chapter 1\r\nText.\r\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\nMore license";
    assert_eq!(clean_text(raw), "Chapter 1\nText.");
    assert_eq!(clean_text("plain text\r\n"), "plain text");
}

#[test]
fn load_corpus_reads_folders_and_latin1() {
    let dir =
        std::env::temp_dir().join(format!("nn-corpus-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::fs::write(dir.join("a.txt"), "first").unwrap();
    // "café" in Latin-1: é is the single byte 0xE9.
    std::fs::write(dir.join("sub/b.txt"), b"caf\xe9").unwrap();
    std::fs::write(dir.join("ignored.md"), "not text").unwrap();

    let corpus = load_corpus(&dir).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(corpus, "first\n\ncafé");
}

// ---------------------------------------------------------------- word2vec

#[test]
fn word2vec_loss_gradients_match_numeric() {
    let model = Word2Vec::new(6, 4);
    // Give the context vectors non-zero values so every term matters.
    model.context.table.value_mut().mapv_inplace(|_| 0.3);
    model.context.table.value_mut()[[2, 1]] = -0.5;

    let error = check_gradients(&model.params(), || {
        model.loss(&[0, 1, 0], &[2, 3, 4], &[5, 1, 2, 2, 3, 0])
    });
    assert!(
        error < GRADIENT_TOLERANCE,
        "relative gradient error {error}"
    );
}

/// Tokens 0-4 only ever appear next to each other, and so do 5-9. After
/// training, tokens of the same group must be closer than tokens of
/// different groups.
#[test]
fn word2vec_groups_tokens_that_share_contexts() {
    let mut rng_state = 12345u64;
    let mut next = || {
        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (rng_state >> 33) as usize
    };
    let mut tokens = Vec::new();
    for _ in 0..400 {
        let group = 5 * (next() % 2);
        for _ in 0..8 {
            tokens.push(group + next() % 5);
        }
    }

    let config = Word2VecConfig {
        dim: 8,
        window: 2,
        negatives: 3,
        subsample: 0.0,
        epochs: 5,
        batch_size: 256,
        learning_rate: 0.01,
    };
    let model = Word2Vec::train(&tokens, 10, &config, |_, _| {});

    let similarity = |a, b| {
        cosine_similarity(model.vector(a).view(), model.vector(b).view())
    };
    let same = similarity(0, 1) + similarity(5, 6);
    let different = similarity(0, 5) + similarity(1, 6);
    assert!(same > different + 0.5, "same {same}, different {different}");
    assert_eq!(
        model
            .most_similar(0, 4)
            .iter()
            .filter(|(id, _)| *id < 5)
            .count(),
        4
    );
}
