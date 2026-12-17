//! Text: loading a corpus, cutting it into passages and turning it into
//! tokens.

mod bpe;
mod char_vocab;
mod corpus;
mod passages;
mod token_file;

pub use bpe::{Bpe, pre_tokenize};
pub use char_vocab::CharVocab;
pub use corpus::{Document, clean_text, load_corpus, load_documents};
pub use passages::{Passage, split_passages, split_sentences};
pub use token_file::{TokenFile, TokenWriter};
