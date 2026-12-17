use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

/// The simplest tokenizer: every distinct character is one token.
///
/// Good for small experiments: the vocabulary is tiny (around 100 for
/// English prose) and nothing is ever unknown within the training text.
/// The price is long sequences, since every word takes several tokens.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharVocab {
    /// Token id to character, sorted.
    chars: Vec<char>,
}

impl CharVocab {
    /// One token per distinct character of `text`.
    pub fn new(text: &str) -> Self {
        let chars: BTreeSet<char> = text.chars().collect();
        Self {
            chars: chars.into_iter().collect(),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.chars.len()
    }

    /// Characters to ids. Characters not in the vocabulary are skipped.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .filter_map(|c| self.chars.binary_search(&c).ok())
            .collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|&id| self.chars[id]).collect()
    }
}
