use std::collections::HashMap;

use super::index::top_k;

/// BM25 keyword search (Robertson et al., 1994), the classic baseline.
///
/// A passage scores for every query word it contains:
///
/// ```text
/// score = sum over query words w of
///         idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))
/// idf(w) = ln(1 + (N - df + 0.5) / (df + 0.5))
/// ```
///
/// - `tf`: how often `w` occurs in the passage. More is better, but with
///   diminishing returns (`k1` sets how fast they diminish).
/// - `idf`: rare words count more. "the" is in every passage and says
///   nothing; "Lobachevski" is in few and says a lot. `df` is the number of
///   passages containing `w`, `N` the number of passages.
/// - `len / avg_len`: long passages contain more words by chance, so they
///   are discounted (`b` sets how much).
///
/// No training, no vectors, and exact on rare terms. Its weakness: it only
/// matches identical words, so "zero" never finds "nought".
#[derive(Debug, Clone)]
pub struct Bm25 {
    k1: f64,
    b: f64,
    /// Word counts of every passage.
    term_counts: Vec<HashMap<String, usize>>,
    lengths: Vec<usize>,
    average_length: f64,
    /// Number of passages containing each word.
    document_frequency: HashMap<String, usize>,
}

impl Bm25 {
    /// Indexes `texts` with the usual `k1 = 1.2`, `b = 0.75`.
    pub fn new(texts: &[&str]) -> Self {
        let mut term_counts = Vec::with_capacity(texts.len());
        let mut lengths = Vec::with_capacity(texts.len());
        let mut document_frequency: HashMap<String, usize> = HashMap::new();

        for text in texts {
            let mut counts: HashMap<String, usize> = HashMap::new();
            let tokens = words(text);
            lengths.push(tokens.len());
            for word in tokens {
                *counts.entry(word).or_default() += 1;
            }
            for word in counts.keys() {
                *document_frequency.entry(word.clone()).or_default() += 1;
            }
            term_counts.push(counts);
        }

        let average_length =
            lengths.iter().sum::<usize>() as f64 / lengths.len().max(1) as f64;
        Self {
            k1: 1.2,
            b: 0.75,
            term_counts,
            lengths,
            average_length,
            document_frequency,
        }
    }

    /// The `k` best passages for `query`, best first: `(index, score)`.
    pub fn search(&self, query: &str, k: usize) -> Vec<(usize, f64)> {
        let n = self.term_counts.len() as f64;
        let query_words = words(query);
        let scores =
            self.term_counts
                .iter()
                .zip(&self.lengths)
                .map(|(counts, &len)| {
                    let length_norm = 1.0 - self.b
                        + self.b * len as f64 / self.average_length;
                    query_words
                        .iter()
                        .filter_map(|word| {
                            let tf = *counts.get(word)? as f64;
                            let df = self.document_frequency[word] as f64;
                            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
                            Some(
                                idf * tf * (self.k1 + 1.0)
                                    / (tf + self.k1 * length_norm),
                            )
                        })
                        .sum::<f64>()
                });
        top_k(scores, k)
    }
}

/// Lowercase runs of letters and digits: the words BM25 matches on.
pub fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}
