use crate::Float;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{TextEncoder, VectorIndex};
use crate::NNError;
use crate::text::{Bpe, Passage};

/// Everything needed to search a corpus: the tokenizer, the trained
/// encoder, the passages and their vectors. Saved and loaded as one file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Retriever {
    pub tokenizer: Bpe,
    pub encoder: TextEncoder,
    pub passages: Vec<Passage>,
    /// Row `i` is the vector of `passages[i]`.
    pub index: VectorIndex,
}

impl Retriever {
    /// Encodes every passage and builds the index.
    pub fn build(
        tokenizer: Bpe,
        encoder: TextEncoder,
        passages: Vec<Passage>,
    ) -> Self {
        let tokens: Vec<Vec<usize>> =
            passages.iter().map(|p| tokenizer.encode(&p.text)).collect();
        let index = VectorIndex::new(encoder.encode(&tokens, 64));
        Self {
            tokenizer,
            encoder,
            passages,
            index,
        }
    }

    /// The `k` passages closest to `question`, best first:
    /// `(passage index, cosine similarity)`.
    pub fn search(&self, question: &str, k: usize) -> Vec<(usize, Float)> {
        let tokens = self.tokenizer.encode(question);
        if tokens.is_empty() {
            return Vec::new();
        }
        let query = self.encoder.encode(&[tokens], 1);
        self.index.search(query.row(0), k)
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
