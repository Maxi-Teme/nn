//! Loading raw text: one file or a whole folder of books.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// One text file of a corpus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Document {
    /// The file name, to show where a passage came from.
    pub source: String,
    /// The cleaned text (see [`clean_text`]).
    pub text: String,
}

/// Reads a text file, or every `.txt` file under a folder (recursively, in
/// path order), and joins them with blank lines.
///
/// Each file is cleaned with [`clean_text`]: Project Gutenberg license
/// headers and footers are removed, line endings become `\n`, and files that
/// are not valid UTF-8 are read as Latin-1, which older Gutenberg files use.
pub fn load_corpus(path: impl AsRef<Path>) -> io::Result<String> {
    let documents = load_documents(path)?;
    let texts: Vec<&str> = documents.iter().map(|d| d.text.as_str()).collect();
    Ok(texts.join("\n\n"))
}

/// Like [`load_corpus`], but keeps the files apart, each with its name.
pub fn load_documents(path: impl AsRef<Path>) -> io::Result<Vec<Document>> {
    let path = path.as_ref();
    let files = if path.is_dir() {
        let mut files = Vec::new();
        collect_txt_files(path, &mut files)?;
        files.sort();
        if files.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no .txt files in {}", path.display()),
            ));
        }
        files
    } else {
        vec![path.to_path_buf()]
    };

    files
        .into_iter()
        .map(|file| {
            let source = file.file_name().map_or_else(
                || file.display().to_string(),
                |name| name.to_string_lossy().into_owned(),
            );
            let text = clean_text(&decode(&fs::read(&file)?));
            Ok(Document { source, text })
        })
        .collect()
}

fn collect_txt_files(dir: &Path, files: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_txt_files(&path, files)?;
        } else if path.extension().is_some_and(|ext| ext == "txt") {
            files.push(path);
        }
    }
    Ok(())
}

/// UTF-8 if valid, Latin-1 otherwise (every byte is one character there,
/// so this never fails).
fn decode(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_owned(),
        Err(_) => bytes.iter().map(|&b| char::from(b)).collect(),
    }
}

/// Normalizes line endings and cuts a Project Gutenberg file down to the
/// book itself: the text between the `*** START OF ...` and `*** END OF
/// ...` marker lines. Text without those markers is returned as is.
pub fn clean_text(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let text = text.trim_start_matches('\u{feff}');

    let start = text
        .find("*** START OF")
        .and_then(|i| text[i..].find('\n').map(|end| i + end + 1))
        .unwrap_or(0);
    let end = text[start..]
        .find("*** END OF")
        .map_or(text.len(), |i| start + i);

    text[start..end].trim().to_owned()
}
