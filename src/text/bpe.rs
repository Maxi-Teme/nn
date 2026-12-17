//! Byte-pair encoding (BPE): a tokenizer learned from the corpus itself.
//!
//! # Why tokens?
//!
//! A model works on numbers, so text has to become a sequence of ids.
//! Characters give short vocabularies but long sequences in which every
//! word has to be reassembled from letters. Whole words give short
//! sequences but huge vocabularies, and every unseen word is unknown.
//! BPE sits in between: frequent words become one token, rare words are
//! split into frequent pieces (" geometr" + "ical"), and anything at all can
//! still be written byte by byte.
//!
//! # Training
//!
//! 1. Start with the 256 possible bytes as the vocabulary. Any text is a
//!    sequence of these.
//! 2. Count every pair of neighbouring tokens in the corpus.
//! 3. Make the most frequent pair a new token and replace it everywhere.
//! 4. Repeat until the vocabulary has the requested size.
//!
//! The list of merges, in order, *is* the tokenizer.
//!
//! # Pre-tokenization
//!
//! Before counting, text is split into chunks (see [`pre_tokenize`]):
//! words with their leading space, runs of punctuation, single digits,
//! whitespace. Merges never cross chunk boundaries, so no token glues the
//! end of one word to the start of the next. It also makes training fast:
//! each distinct chunk is processed once, weighted by how often it occurs.
//!
//! This is the scheme of GPT-2 (Radford et al., 2019), on bytes so that
//! every input can be encoded.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::NNError;

/// Number of byte tokens every vocabulary starts with.
const N_BYTES: usize = 256;

/// A trained byte-level BPE tokenizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "SavedBpe", into = "SavedBpe")]
pub struct Bpe {
    /// Merge `i` creates token `256 + i` from the pair `merges[i]`.
    merges: Vec<(usize, usize)>,
    /// Bytes of every token, indexed by token id.
    vocab: Vec<Vec<u8>>,
    /// Pair to the token it merges into; a lower id was learned earlier.
    ranks: HashMap<(usize, usize), usize>,
}

impl Bpe {
    /// Learns merges from `text` until the vocabulary has `vocab_size`
    /// tokens (at least the 256 bytes), or until no pair occurs twice.
    pub fn train(text: &str, vocab_size: usize) -> Self {
        // Count distinct chunks once; train on (bytes, count) pairs.
        let mut chunk_counts: HashMap<&str, usize> = HashMap::new();
        for chunk in pre_tokenize(text) {
            *chunk_counts.entry(chunk).or_default() += 1;
        }
        let mut words: Vec<(Vec<usize>, usize)> = chunk_counts
            .into_iter()
            .map(|(chunk, count)| {
                (chunk.bytes().map(usize::from).collect::<Vec<_>>(), count)
            })
            .filter(|(tokens, _)| tokens.len() > 1)
            .collect();

        let mut bpe = Self::from_merges(Vec::new());
        while bpe.vocab_size() < vocab_size {
            // Steps 2 and 3 of the algorithm: count pairs, pick the top.
            let mut pair_counts: HashMap<(usize, usize), usize> =
                HashMap::new();
            for (tokens, count) in &words {
                for pair in tokens.windows(2) {
                    *pair_counts.entry((pair[0], pair[1])).or_default() +=
                        count;
                }
            }
            // Ties go to the smaller pair, so training is deterministic.
            let Some((&pair, &count)) = pair_counts
                .iter()
                .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
            else {
                break;
            };
            if count < 2 {
                break;
            }

            let new_token = bpe.add_merge(pair);
            for (tokens, _) in &mut words {
                merge_pair(tokens, pair, new_token);
            }
            // Single tokens have no pairs left to count.
            words.retain(|(tokens, _)| tokens.len() > 1);
        }

        bpe
    }

    fn from_merges(merges: Vec<(usize, usize)>) -> Self {
        let mut bpe = Self {
            merges: Vec::new(),
            vocab: (0..=255u8).map(|b| vec![b]).collect(),
            ranks: HashMap::new(),
        };
        for pair in merges {
            bpe.add_merge(pair);
        }
        bpe
    }

    /// Records a merge and returns the new token's id.
    fn add_merge(&mut self, pair: (usize, usize)) -> usize {
        let id = self.vocab.len();
        let bytes =
            [self.vocab[pair.0].as_slice(), &self.vocab[pair.1]].concat();
        self.merges.push(pair);
        self.vocab.push(bytes);
        self.ranks.insert(pair, id);
        id
    }

    /// Number of tokens: 256 bytes plus one per merge.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Text to token ids.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        // The same chunk is encoded many times in a book; remember it.
        let mut cache: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut ids = Vec::new();
        for chunk in pre_tokenize(text) {
            let tokens = cache
                .entry(chunk)
                .or_insert_with(|| self.encode_chunk(chunk));
            ids.extend_from_slice(tokens);
        }
        ids
    }

    /// Applies the merges to one chunk in the order they were learned:
    /// repeatedly merge the pair that was learned first, until no pair in
    /// the chunk is a known merge.
    fn encode_chunk(&self, chunk: &str) -> Vec<usize> {
        let mut tokens: Vec<usize> = chunk.bytes().map(usize::from).collect();
        while tokens.len() > 1 {
            let best = tokens
                .windows(2)
                .filter_map(|pair| self.ranks.get(&(pair[0], pair[1])))
                .min();
            let Some(&new_token) = best else { break };
            let pair = self.merges[new_token - N_BYTES];
            merge_pair(&mut tokens, pair, new_token);
        }
        tokens
    }

    /// Token ids back to text. Bytes that do not form valid UTF-8 (a token
    /// sequence cut in the middle of a character) become `�`.
    pub fn decode(&self, ids: &[usize]) -> String {
        let bytes: Vec<u8> = ids
            .iter()
            .flat_map(|&id| self.vocab[id].iter().copied())
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The bytes of token `id`.
    pub fn token_bytes(&self, id: usize) -> &[u8] {
        &self.vocab[id]
    }

    /// The text of token `id`, for display.
    pub fn token_str(&self, id: usize) -> String {
        String::from_utf8_lossy(&self.vocab[id]).into_owned()
    }

    /// The id of the token whose text is exactly `text`, if there is one.
    pub fn token_id(&self, text: &str) -> Option<usize> {
        self.vocab.iter().position(|bytes| bytes == text.as_bytes())
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), NNError> {
        let writer = BufWriter::new(File::create(path)?);
        Ok(serde_json::to_writer(writer, self)?)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, NNError> {
        let reader = BufReader::new(File::open(path)?);
        Ok(serde_json::from_reader(reader)?)
    }
}

/// Replaces every non-overlapping occurrence of `pair` in `tokens` with
/// `new_token`, scanning left to right.
fn merge_pair(tokens: &mut Vec<usize>, pair: (usize, usize), new_token: usize) {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        if i + 1 < tokens.len() && (tokens[i], tokens[i + 1]) == pair {
            out.push(new_token);
            i += 2;
        } else {
            out.push(tokens[i]);
            i += 1;
        }
    }
    *tokens = out;
}

/// Kinds of characters that stay together in a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CharKind {
    Letter,
    Digit,
    Whitespace,
    Other,
}

fn char_kind(c: char) -> CharKind {
    if c.is_alphabetic() || c == '\'' {
        CharKind::Letter
    } else if c.is_numeric() {
        CharKind::Digit
    } else if c.is_whitespace() {
        CharKind::Whitespace
    } else {
        CharKind::Other
    }
}

/// Splits text into the chunks BPE works within.
///
/// - a word, with the single space before it: `" theorem"`
/// - a run of punctuation, with the single space before it: `" (--"`
/// - one digit, so numbers are always spelled digit by digit: `"1"`, `"9"`
/// - a run of whitespace, minus a last space that belongs to the next word
///
/// Joining the chunks gives back the text exactly.
///
/// ```
/// use nn::text::pre_tokenize;
///
/// assert_eq!(
///     pre_tokenize("Let x = 12.\n\nThen"),
///     ["Let", " x", " =", " ", "1", "2", ".", "\n\n", "Then"]
/// );
/// ```
pub fn pre_tokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let byte_at = |i: usize| chars.get(i).map_or(text.len(), |&(b, _)| b);
    let mut chunks = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        let start = i;
        // A single space joins the word or punctuation that follows it.
        let joins_next = |j: usize| {
            chars[j].1 == ' '
                && chars.get(j + 1).is_some_and(|&(_, c)| {
                    matches!(char_kind(c), CharKind::Letter | CharKind::Other)
                })
        };
        if joins_next(i) {
            i += 1;
        }

        let kind = char_kind(chars[i].1);
        i += 1;
        match kind {
            CharKind::Digit => {}
            CharKind::Whitespace => {
                while i < chars.len()
                    && char_kind(chars[i].1) == CharKind::Whitespace
                    && !joins_next(i)
                {
                    i += 1;
                }
            }
            CharKind::Letter | CharKind::Other => {
                while i < chars.len() && char_kind(chars[i].1) == kind {
                    i += 1;
                }
            }
        }

        chunks.push(&text[byte_at(start)..byte_at(i)]);
    }

    chunks
}

/// What is saved: only the merges, the rest is rebuilt on load.
#[derive(Serialize, Deserialize)]
struct SavedBpe {
    merges: Vec<(usize, usize)>,
}

impl TryFrom<SavedBpe> for Bpe {
    type Error = String;

    /// Every merge may only use tokens that exist before it.
    fn try_from(saved: SavedBpe) -> Result<Self, String> {
        for (i, &(a, b)) in saved.merges.iter().enumerate() {
            if a.max(b) >= N_BYTES + i {
                return Err(format!("merge {i} uses unknown token"));
            }
        }
        Ok(Self::from_merges(saved.merges))
    }
}

impl From<Bpe> for SavedBpe {
    fn from(bpe: Bpe) -> Self {
        Self { merges: bpe.merges }
    }
}
