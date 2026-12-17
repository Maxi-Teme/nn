//! Cutting documents into passages and sentences.
//!
//! Retrieval returns passages, so their size matters. Too short and a
//! passage lacks the context to answer anything; too long and it covers
//! several topics, so its single vector is a blur. A paragraph or two, a
//! few hundred characters, is the usual choice.

use super::Document;

/// A piece of a document, the unit that retrieval returns.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Passage {
    /// The document's file name.
    pub source: String,
    /// Position of the passage within its document, counting from 1.
    pub number: usize,
    pub text: String,
}

/// Splits a document into passages of roughly `target_chars` characters.
///
/// Paragraphs (separated by blank lines) are kept whole where possible:
/// short ones are joined with the following ones until the passage reaches
/// half the target, long ones are cut between sentences. Line breaks inside
/// a paragraph become spaces. Passages that are mostly not letters (tables,
/// index entries, lists of numbers) are dropped.
pub fn split_passages(
    document: &Document,
    target_chars: usize,
) -> Vec<Passage> {
    let mut texts: Vec<String> = Vec::new();
    let mut current = String::new();

    for paragraph in document.text.split("\n\n") {
        let paragraph =
            paragraph.split_whitespace().collect::<Vec<_>>().join(" ");
        if paragraph.is_empty() {
            continue;
        }

        if paragraph.chars().count() > 2 * target_chars {
            // Too long: cut between sentences.
            flush(&mut current, &mut texts);
            for sentence in split_sentences(&paragraph) {
                if !current.is_empty()
                    && current.chars().count() + sentence.chars().count()
                        > target_chars
                {
                    flush(&mut current, &mut texts);
                }
                append(&mut current, sentence);
            }
            flush(&mut current, &mut texts);
            continue;
        }

        if current.chars().count() + paragraph.chars().count() > target_chars {
            flush(&mut current, &mut texts);
        }
        append(&mut current, &paragraph);
        if current.chars().count() >= target_chars / 2 {
            flush(&mut current, &mut texts);
        }
    }
    flush(&mut current, &mut texts);

    texts
        .into_iter()
        .filter(|text| mostly_prose(text))
        .enumerate()
        .map(|(i, text)| Passage {
            source: document.source.clone(),
            number: i + 1,
            text,
        })
        .collect()
}

fn flush(current: &mut String, texts: &mut Vec<String>) {
    if !current.is_empty() {
        texts.push(std::mem::take(current));
    }
}

fn append(passage: &mut String, text: &str) {
    if !passage.is_empty() {
        passage.push(' ');
    }
    passage.push_str(text);
}

/// At least 40 characters, and at least 70 % letters among the
/// non-space characters.
fn mostly_prose(text: &str) -> bool {
    let chars: Vec<char> =
        text.chars().filter(|c| !c.is_whitespace()).collect();
    let letters = chars.iter().filter(|c| c.is_alphabetic()).count();
    chars.len() >= 40 && letters * 10 >= chars.len() * 7
}

/// Splits text into sentences: after `.`, `?` or `!` (optionally followed
/// by closing quotes or brackets) when a space and an uppercase letter,
/// digit or opening quote follow.
///
/// This is a heuristic: "e.g. The" or "Mr. Smith" split wrongly. Good
/// enough for picking training sentences.
///
/// ```
/// use nn::text::split_sentences;
///
/// assert_eq!(
///     split_sentences("A point has no parts. Is a line long? Yes."),
///     ["A point has no parts.", "Is a line long?", "Yes."]
/// );
/// ```
pub fn split_sentences(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut sentences = Vec::new();
    let mut start = 0;

    for i in 0..chars.len() {
        if !matches!(chars[i].1, '.' | '?' | '!') {
            continue;
        }
        // Include closing quotes and brackets in this sentence.
        let mut end = i + 1;
        while end < chars.len()
            && matches!(chars[end].1, '"' | '\'' | ')' | ']' | '”' | '’')
        {
            end += 1;
        }
        let next_starts_sentence =
            end + 1 < chars.len() && chars[end].1 == ' ' && {
                let c = chars[end + 1].1;
                c.is_uppercase()
                    || c.is_ascii_digit()
                    || matches!(c, '"' | '“' | '(' | '_')
            };
        if next_starts_sentence {
            let byte_end = chars[end].0;
            let sentence = text[start..byte_end].trim();
            if !sentence.is_empty() {
                sentences.push(sentence);
            }
            start = byte_end;
        }
    }
    let rest = text[start..].trim();
    if !rest.is_empty() {
        sentences.push(rest);
    }
    sentences
}
