use crate::Float;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::autograd::{AsMatrix, Tensor, no_grad};
use crate::retrieval::{TextEncoder, TextEncoderConfig};
use crate::{Dense, NNError};

use super::{SpanExample, WordBoundaries};
use crate::retrieval::words;
use crate::text::Bpe;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReaderConfig {
    /// Questions are cut to this many tokens.
    pub max_question: usize,
    /// Longest input (question, `[SEP]` and passage) in tokens. Passages
    /// are cut to fit.
    pub max_len: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub n_layers: usize,
}

/// An extractive reader: scores where in a passage the answer starts and
/// ends. See the [module documentation](super).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reader {
    pub config: ReaderConfig,
    pub encoder: TextEncoder,
    /// `dim -> 1`: the start score of every token.
    pub start: Dense,
    /// `dim -> 1`: the end score of every token.
    pub end: Dense,
    /// Where answers may start and end.
    pub words: WordBoundaries,
    /// The tokenizer's vocabulary size. The reader adds two special tokens
    /// after it: `[SEP]` and `[MASK]`.
    pub vocab_size: usize,
}

/// The best span the reader found in one passage.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanAnswer {
    /// First token of the answer, as a position in the passage's tokens.
    pub start: usize,
    /// Last token of the answer (inclusive).
    pub end: usize,
    /// `start score + end score`; comparable across passages for the same
    /// question.
    pub score: Float,
}

impl Reader {
    /// A new reader for text tokenized with `tokenizer`.
    pub fn new(config: ReaderConfig, tokenizer: &Bpe) -> Self {
        let vocab_size = tokenizer.vocab_size();
        let encoder = TextEncoder::new(TextEncoderConfig {
            vocab_size: vocab_size + 2,
            max_len: config.max_len,
            dim: config.dim,
            n_heads: config.n_heads,
            n_layers: config.n_layers,
        });
        Self {
            start: Dense::new(config.dim, 1),
            end: Dense::new(config.dim, 1),
            encoder,
            words: WordBoundaries::new(tokenizer),
            vocab_size,
            config,
        }
    }

    /// Separates question and passage.
    pub fn sep_token(&self) -> usize {
        self.vocab_size
    }

    /// Stands for the phrase being asked for.
    pub fn mask_token(&self) -> usize {
        self.vocab_size + 1
    }

    pub fn params(&self) -> Vec<Tensor> {
        let mut params = self.encoder.params();
        params.extend(self.start.params());
        params.extend(self.end.params());
        params
    }

    pub fn n_params(&self) -> usize {
        self.params().iter().map(|p| p.len()).sum()
    }

    /// `question [SEP] passage`, cut to fit. Returns the sequence and the
    /// position where the passage starts in it.
    fn input(
        &self,
        question: &[usize],
        passage: &[usize],
    ) -> (Vec<usize>, usize) {
        let question =
            &question[..question.len().min(self.config.max_question)];
        let offset = question.len() + 1;
        let room = self.config.max_len.saturating_sub(offset);
        let mut input = question.to_vec();
        input.push(self.sep_token());
        input.extend_from_slice(&passage[..passage.len().min(room)]);
        (input, offset)
    }

    /// Start and end scores for every input, as `1 x len` rows. Positions
    /// outside the passage, and inside words (see [`WordBoundaries`]), are
    /// set to `-inf` so they can never be chosen.
    fn scores(&self, inputs: &[(Vec<usize>, usize)]) -> Vec<(Tensor, Tensor)> {
        let sequences: Vec<Vec<usize>> =
            inputs.iter().map(|(s, _)| s.clone()).collect();
        let (states, lengths) = self.encoder.token_states(&sequences);
        // One score per token: (total tokens) x 1.
        let start = self.start.forward(&states);
        let end = self.end.forward(&states);

        let mut out = Vec::with_capacity(inputs.len());
        let mut row = 0;
        for (&len, (input, offset)) in lengths.iter().zip(inputs) {
            let passage = &input[*offset..len];
            // 0 where allowed, -inf elsewhere: added to the scores.
            let mask = |allowed: Vec<bool>| {
                Tensor::new(ndarray::Array2::from_shape_fn(
                    (1, len),
                    |(_, j)| {
                        if j >= *offset && allowed[j - offset] {
                            0.0
                        } else {
                            Float::NEG_INFINITY
                        }
                    },
                ))
            };
            let start_row = start
                .slice_rows(row..row + len)
                .t()
                .add(&mask(self.words.starts(passage)));
            let end_row = end
                .slice_rows(row..row + len)
                .t()
                .add(&mask(self.words.ends(passage)));
            out.push((start_row, end_row));
            row += len;
        }
        out
    }

    /// Mean cross-entropy of the true start and end positions.
    ///
    /// # Panics
    ///
    /// Panics if an answer does not fit in the input after cutting, or
    /// does not start and end on word boundaries.
    pub fn loss(&self, examples: &[SpanExample]) -> Tensor {
        let inputs: Vec<(Vec<usize>, usize)> = examples
            .iter()
            .map(|e| self.input(&e.question, &e.passage))
            .collect();
        let scores = self.scores(&inputs);

        let mut total = Tensor::scalar(0.0);
        for ((start, end), (example, (input, offset))) in
            scores.iter().zip(examples.iter().zip(&inputs))
        {
            let (s, e) = (offset + example.start, offset + example.end);
            assert!(e < input.len(), "answer cut off; check max_len");
            let passage = &input[*offset..];
            assert!(
                self.words.starts(passage)[example.start]
                    && self.words.ends(passage)[example.end],
                "answer does not start and end on word boundaries"
            );
            total = total
                .add(&start.cross_entropy(&[s]))
                .add(&end.cross_entropy(&[e]));
        }
        total.scale(1.0 / (2 * examples.len()) as Float)
    }

    /// The best answer to `question` in `passage`: a span of at most
    /// `max_answer` tokens, on word boundaries, with at least one word
    /// that is not in the question. A `[MASK]` is appended to the
    /// question. Positions are in the passage's tokens; a passage longer
    /// than fits is only searched in its first part. `tokenizer` is the
    /// one the reader was made for; it turns tokens back into words.
    pub fn answer(
        &self,
        question: &[usize],
        passage: &[usize],
        max_answer: usize,
        tokenizer: &Bpe,
    ) -> Option<SpanAnswer> {
        let question_words = words(&tokenizer.decode(question));
        let mut question = question.to_vec();
        question.truncate(self.config.max_question.saturating_sub(1));
        question.push(self.mask_token());
        self.search(&question, passage, max_answer, |span| {
            // Skip spans without a word, or with only question words:
            // repeating the question is never the answer.
            words(&tokenizer.decode(span))
                .iter()
                .any(|w| !question_words.contains(w))
        })
    }

    /// The best span on word boundaries for a question that already
    /// contains its `[MASK]`, such as a training example. Unlike
    /// [`answer`](Self::answer), spans are not filtered by their words.
    pub fn best_span(
        &self,
        question: &[usize],
        passage: &[usize],
        max_answer: usize,
    ) -> Option<SpanAnswer> {
        self.search(question, passage, max_answer, |_| true)
    }

    /// Tries every span `start..=end` of at most `max_answer` tokens and
    /// keeps the best-scoring one that `keep` accepts: O(len · max_answer).
    fn search(
        &self,
        question: &[usize],
        passage: &[usize],
        max_answer: usize,
        keep: impl Fn(&[usize]) -> bool,
    ) -> Option<SpanAnswer> {
        if passage.is_empty() {
            return None;
        }
        let input = self.input(question, passage);
        let offset = input.1;
        let scores = no_grad(|| self.scores(&[input]));
        let (start, end) = (scores[0].0.value(), scores[0].1.value());
        let (start, end) = (start.matrix(), end.matrix());
        let len = start.ncols();

        let mut best: Option<SpanAnswer> = None;
        for s in offset..len {
            for e in s..len.min(s + max_answer) {
                // -inf marks positions inside words.
                let score = start[(0, s)] + end[(0, e)];
                if score.is_finite()
                    && best.as_ref().is_none_or(|b| score > b.score)
                    && keep(&passage[s - offset..=e - offset])
                {
                    best = Some(SpanAnswer {
                        start: s - offset,
                        end: e - offset,
                        score,
                    });
                }
            }
        }
        best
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
