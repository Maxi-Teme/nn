//! Where words begin and end in a sequence of BPE tokens.

use serde::{Deserialize, Serialize};

use crate::text::Bpe;

/// Tells which token positions are word boundaries, so that an answer
/// never cuts a word apart ("ry" out of "Aryans", "sell" out of
/// "Russell").
///
/// BPE splits rare words into pieces: " Aryans" may be `" Ar"`, `"y"`,
/// `"ans"`. A span may only start where a word starts and end where a word
/// ends. A token continues the word before it when the previous token
/// ends in a letter or digit and this one starts with one.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordBoundaries {
    /// Token `t` starts with a letter or digit.
    starts_alnum: Vec<bool>,
    /// Token `t` ends with a letter or digit.
    ends_alnum: Vec<bool>,
}

fn alnum(b: u8) -> bool {
    // Bytes from 0x80 are parts of non-ASCII characters (é, ∴, ...):
    // counted as letters so that a word like "Poincaré" is not cut.
    b.is_ascii_alphanumeric() || b >= 0x80
}

impl WordBoundaries {
    pub fn new(bpe: &Bpe) -> Self {
        let tokens: Vec<&[u8]> =
            (0..bpe.vocab_size()).map(|t| bpe.token_bytes(t)).collect();
        Self {
            starts_alnum: tokens
                .iter()
                .map(|t| t.first().is_some_and(|&b| alnum(b)))
                .collect(),
            ends_alnum: tokens
                .iter()
                .map(|t| t.last().is_some_and(|&b| alnum(b)))
                .collect(),
        }
    }

    /// Special tokens (ids past the vocabulary) are boundaries.
    fn get(v: &[bool], token: usize) -> bool {
        v.get(token).copied().unwrap_or(false)
    }

    /// `tokens[i - 1]` and `tokens[i]` are parts of the same word.
    fn joined(&self, tokens: &[usize], i: usize) -> bool {
        i > 0
            && i < tokens.len()
            && Self::get(&self.ends_alnum, tokens[i - 1])
            && Self::get(&self.starts_alnum, tokens[i])
    }

    /// For every position: may an answer start here?
    pub fn starts(&self, tokens: &[usize]) -> Vec<bool> {
        (0..tokens.len()).map(|i| !self.joined(tokens, i)).collect()
    }

    /// For every position: may an answer end here (inclusive)?
    pub fn ends(&self, tokens: &[usize]) -> Vec<bool> {
        (0..tokens.len())
            .map(|i| !self.joined(tokens, i + 1))
            .collect()
    }
}
