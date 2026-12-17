//! Text: loading a corpus and turning it into tokens.

mod bpe;
mod corpus;

pub use bpe::{Bpe, pre_tokenize};
pub use corpus::{clean_text, load_corpus};
