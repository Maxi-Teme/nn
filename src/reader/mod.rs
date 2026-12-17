//! The reader: point at the answer inside a passage.
//!
//! Retrieval (step 5) returns passages. The reader reads one passage
//! together with the question and marks the exact span that answers it:
//! "Who wrote *Flatland*?" → "Edwin A. Abbott".
//!
//! # The model
//!
//! Question and passage go in as one token sequence,
//!
//! ```text
//! question tokens  [MASK]  [SEP]  passage tokens
//! ```
//!
//! through a bidirectional transformer encoder (the retrieval encoder
//! without pooling), so every passage token can attend to the question and
//! every question token to the passage. Two small linear layers then give
//! every token two scores: how likely the answer *starts* here, and how
//! likely it *ends* here. A softmax over the passage positions turns each
//! into a distribution, and the loss is cross-entropy with the true start
//! and end: "classification over positions". At inference the answer is
//! the span `start..=end` with the highest `start score + end score`
//! (Seo et al., 2017; Devlin et al., 2019). See [`Reader`].
//!
//! # Training without question and answer pairs: recurring spans
//!
//! Splinter (Ram et al., 2021) makes question-answer pairs out of raw text.
//! Neighbouring passages of a book often repeat a phrase ("the parallel
//! postulate", "Lobachevski"). Take a passage, replace one such phrase by a
//! `[MASK]` token, and use it as the "question"; the "answer" is where the
//! phrase occurs in the neighbouring passage. To find it, the reader has to
//! understand what the masked sentence is about and match that context
//! against the other passage, which is the same skill as answering a
//! question. See [`recurring_span_examples`].
//!
//! # Rules for answers
//!
//! An answer starts and ends on word boundaries ([`WordBoundaries`]):
//! positions inside a word get a score of `-inf`, in training and at
//! inference, so the reader never answers "ry" out of "Aryans". At
//! inference, a span made only of words from the question is skipped: the
//! answer to "What is Flatland?" is not "Flatland".
//!
//! A real question has no masked phrase, so at inference a `[MASK]` is
//! appended to it, as Splinter does: it stands for "the thing being asked
//! for".

mod model;
mod spans;
mod words;

pub use model::{Reader, ReaderConfig, SpanAnswer};
pub use spans::{SpanExample, SpanSettings, recurring_span_examples};
pub use words::WordBoundaries;
