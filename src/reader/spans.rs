//! Question-answer pairs from raw text: recurring span selection.

use std::collections::HashMap;

use ndarray_rand::rand::Rng;
use ndarray_rand::rand::seq::SliceRandom;

use crate::text::Bpe;

/// One training example for the reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanExample {
    /// Token ids of the question, with the asked-for phrase replaced by
    /// one `[MASK]` token.
    pub question: Vec<usize>,
    /// Token ids of the passage that contains the answer.
    pub passage: Vec<usize>,
    /// First token of the answer in `passage`.
    pub start: usize,
    /// Last token of the answer in `passage` (inclusive).
    pub end: usize,
}

/// Settings for [`recurring_span_examples`].
#[derive(Debug, Clone)]
pub struct SpanSettings {
    /// Longest phrase, in tokens.
    pub max_span: usize,
    /// Questions are cut to a window of this many tokens around the mask.
    pub max_question: usize,
    /// Passages are cut to a window of this many tokens around the answer.
    pub max_passage: usize,
    /// Pair every passage with this many following passages of the same
    /// document.
    pub neighbours: usize,
    /// At most this many examples per pair of passages.
    pub per_pair: usize,
    /// The id of the `[MASK]` token ([`Reader::mask_token`](super::Reader::mask_token)).
    pub mask_token: usize,
}

/// Words too common to make a phrase worth asking for.
const STOPWORDS: &[&str] = &[
    "about",
    "above",
    "after",
    "again",
    "against",
    "also",
    "because",
    "been",
    "before",
    "being",
    "between",
    "both",
    "but",
    "cannot",
    "could",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "even",
    "every",
    "from",
    "further",
    "have",
    "having",
    "here",
    "into",
    "itself",
    "just",
    "less",
    "like",
    "made",
    "make",
    "many",
    "more",
    "most",
    "much",
    "must",
    "never",
    "only",
    "other",
    "ought",
    "over",
    "same",
    "shall",
    "should",
    "since",
    "some",
    "such",
    "than",
    "that",
    "their",
    "them",
    "themselves",
    "then",
    "there",
    "therefore",
    "these",
    "they",
    "this",
    "those",
    "through",
    "thus",
    "under",
    "until",
    "upon",
    "very",
    "were",
    "what",
    "when",
    "where",
    "whether",
    "which",
    "while",
    "will",
    "with",
    "without",
    "would",
    "your",
];

/// Builds reader training examples from raw text, following Splinter
/// (Ram et al., 2021).
///
/// `documents[d][p]` holds the token ids of passage `p` of document `d`,
/// in reading order. Every passage `A` is paired with the next
/// `neighbours` passages `B` of the same document. A phrase that occurs in
/// both becomes an example: `A` with the phrase replaced by `[MASK]` is
/// the question, `B` is the passage, and the phrase's place in `B` is the
/// answer.
///
/// A phrase qualifies if it
///
/// - is 1 to `max_span` tokens of whole words (letters, spaces,
///   apostrophes and hyphens only, starting and ending at word
///   boundaries),
/// - contains a content word: four or more letters, not a common word
///   like "which",
/// - occurs exactly once in `B`, so the answer is not ambiguous, and no
///   longer in the question once masked, so it cannot simply be copied.
///
/// Longer phrases are preferred ("the parallel postulate" over
/// "postulate"), and the phrases chosen from one pair do not overlap.
pub fn recurring_span_examples(
    documents: &[Vec<Vec<usize>>],
    bpe: &Bpe,
    settings: &SpanSettings,
    rng: &mut impl Rng,
) -> Vec<SpanExample> {
    let classes = TokenClasses::new(bpe);
    let mut examples = Vec::new();

    for passages in documents {
        for (i, a) in passages.iter().enumerate() {
            for b in passages.iter().skip(i + 1).take(settings.neighbours) {
                examples.extend(pair_examples(a, b, &classes, settings, rng));
            }
        }
    }
    examples
}

/// What the span rules need to know about every token.
struct TokenClasses {
    /// Starts a word: a space followed by a letter.
    word_start: Vec<bool>,
    /// Only letters, spaces, apostrophes and hyphens.
    wordy: Vec<bool>,
    /// Starts with a letter, digit or apostrophe: continues the word
    /// before it. Matches [`WordBoundaries`](super::WordBoundaries), so
    /// every phrase found here is a valid reader answer.
    continues: Vec<bool>,
    bpe_vocab: Vec<Vec<u8>>,
}

impl TokenClasses {
    fn new(bpe: &Bpe) -> Self {
        let vocab: Vec<Vec<u8>> = (0..bpe.vocab_size())
            .map(|id| bpe.token_bytes(id).to_vec())
            .collect();
        let letter = |b: u8| b.is_ascii_alphabetic() || b >= 0x80;
        Self {
            word_start: vocab
                .iter()
                .map(|t| t.len() >= 2 && t[0] == b' ' && letter(t[1]))
                .collect(),
            wordy: vocab
                .iter()
                .map(|t| {
                    !t.is_empty()
                        && t.iter().all(|&b| {
                            letter(b) || matches!(b, b' ' | b'\'' | b'-')
                        })
                })
                .collect(),
            continues: vocab
                .iter()
                .map(|t| {
                    t.first().is_some_and(|&b| {
                        letter(b) || b.is_ascii_digit() || b == b'\''
                    })
                })
                .collect(),
            bpe_vocab: vocab,
        }
    }

    /// Ids outside the tokenizer's vocabulary (special tokens) never
    /// qualify.
    fn get(v: &[bool], id: usize) -> bool {
        v.get(id).copied().unwrap_or(false)
    }

    /// `tokens[start..end]` is a run of whole words.
    fn is_phrase(&self, tokens: &[usize], start: usize, end: usize) -> bool {
        Self::get(&self.word_start, tokens[start])
            && tokens[start..end]
                .iter()
                .all(|&t| Self::get(&self.wordy, t))
            && tokens
                .get(end)
                .is_none_or(|&t| !Self::get(&self.continues, t))
    }

    /// The phrase contains a word worth asking for.
    fn has_content_word(&self, tokens: &[usize]) -> bool {
        let bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|&t| self.bpe_vocab[t].iter().copied())
            .collect();
        String::from_utf8_lossy(&bytes)
            .split(|c: char| !c.is_alphabetic())
            .any(|word| {
                word.chars().count() >= 4
                    && !STOPWORDS.contains(&word.to_lowercase().as_str())
            })
    }

    /// Every phrase of `tokens` as `(start, end)` (end exclusive).
    fn phrases(
        &self,
        tokens: &[usize],
        max_span: usize,
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for start in 0..tokens.len() {
            for end in start + 1..=tokens.len().min(start + max_span) {
                if self.is_phrase(tokens, start, end) {
                    out.push((start, end));
                }
            }
        }
        out
    }
}

fn pair_examples(
    a: &[usize],
    b: &[usize],
    classes: &TokenClasses,
    s: &SpanSettings,
    rng: &mut impl Rng,
) -> Vec<SpanExample> {
    // Phrases of B, with how often each occurs and where it first does.
    let mut in_b: HashMap<&[usize], (usize, usize)> = HashMap::new();
    for (start, end) in classes.phrases(b, s.max_span) {
        in_b.entry(&b[start..end])
            .and_modify(|(count, _)| *count += 1)
            .or_insert((1, start));
    }

    let mut candidates: Vec<(usize, usize, usize)> = classes
        .phrases(a, s.max_span)
        .into_iter()
        .filter_map(|(start, end)| {
            let phrase = &a[start..end];
            match in_b.get(phrase) {
                Some(&(1, b_start)) if classes.has_content_word(phrase) => {
                    Some((start, end, b_start))
                }
                _ => None,
            }
        })
        .collect();
    // Random order among equally long phrases, longest first.
    candidates.shuffle(rng);
    candidates.sort_by_key(|&(start, end, _)| std::cmp::Reverse(end - start));

    let mut examples = Vec::new();
    let mut used: Vec<(usize, usize)> = Vec::new();
    for (start, end, b_start) in candidates {
        if examples.len() == s.per_pair {
            break;
        }
        if used.iter().any(|&(u0, u1)| start < u1 && u0 < end) {
            continue;
        }
        let phrase = &a[start..end];

        // Question: a window of A around the phrase, phrase masked.
        let mut masked: Vec<usize> = a[..start].to_vec();
        masked.push(s.mask_token);
        masked.extend_from_slice(&a[end..]);
        let question = window(&masked, start, 1, s.max_question).to_vec();
        if contains(&question, phrase) {
            continue;
        }

        // Passage: a window of B around the answer.
        let len = end - start;
        let from = window_start(b.len(), b_start, len, s.max_passage);
        let passage = b[from..b.len().min(from + s.max_passage)].to_vec();

        used.push((start, end));
        examples.push(SpanExample {
            question,
            passage,
            start: b_start - from,
            end: b_start - from + len - 1,
        });
    }
    examples
}

/// Where a window of `size` tokens starts so that it holds
/// `at..at + len` roughly in its middle.
fn window_start(total: usize, at: usize, len: usize, size: usize) -> usize {
    if total <= size {
        return 0;
    }
    let before = size.saturating_sub(len) / 2;
    at.saturating_sub(before).min(total - size)
}

fn window(tokens: &[usize], at: usize, len: usize, size: usize) -> &[usize] {
    let from = window_start(tokens.len(), at, len, size);
    &tokens[from..tokens.len().min(from + size)]
}

fn contains(haystack: &[usize], needle: &[usize]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}
