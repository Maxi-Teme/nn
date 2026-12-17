//! Retrieval: find the passages of a corpus that answer a question.
//!
//! # The idea
//!
//! Instead of making a model *remember* a corpus (which small models do
//! badly), keep the corpus and learn to *find* things in it. An encoder
//! turns any text into one vector of unit length, such that a question and
//! a passage that answers it point in nearly the same direction. Then:
//!
//! 1. **Index**: encode every passage once and store the vectors.
//! 2. **Search**: encode the question and return the passages whose
//!    vectors have the largest dot product with it (for unit vectors that
//!    is the cosine similarity).
//!
//! The answer is always a real passage with its source, so the system
//! cannot make facts up, and adding a book only means encoding its
//! passages, no retraining.
//!
//! # Training without labels: the inverse cloze task
//!
//! We have no questions with known answers, only raw text. The inverse
//! cloze task (ICT, Lee et al., 2019) makes them up from the text itself:
//! take one sentence out of a passage and treat it as the "question"; the
//! rest of the passage is the "answer". A sentence and its surrounding
//! text share topic, names and terms, much like a question and the passage
//! that answers it. See [`ict_batch`].
//!
//! # Contrastive loss with in-batch negatives
//!
//! A batch holds `B` (sentence, passage) pairs. Every sentence is scored
//! against every passage in the batch, a `B x B` matrix of dot products.
//! The loss is cross-entropy with the true passage as the correct class:
//! the right pair must score higher than the `B - 1` wrong ones, which
//! come for free from the other pairs ("in-batch negatives"). This pulls
//! matching pairs together and pushes everything else apart. See
//! [`contrastive_loss`].
//!
//! # The baseline: BM25
//!
//! Classic keyword search ([`Bm25`]) needs no training and is hard to beat
//! on exact terms. The learned encoder should win when the question uses
//! different words than the passage; comparing both shows what learning
//! adds.

mod bm25;
mod encoder;
mod index;
mod retriever;
mod training;

pub use bm25::{Bm25, words};
pub use encoder::{TextEncoder, TextEncoderConfig};
pub use index::VectorIndex;
pub use retriever::Retriever;
pub use training::{contrastive_loss, ict_batch, recall_at_k};
