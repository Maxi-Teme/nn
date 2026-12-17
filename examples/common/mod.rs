//! Shared by the examples that train on a text corpus.
#![allow(dead_code)]

use std::path::PathBuf;
use std::process::Command;

/// The default corpus: Henri Poincaré, "The Foundations of Science"
/// (Science and Hypothesis, The Value of Science, Science and Method),
/// about 1 MB of public-domain prose on geometry, number, probability and
/// physics. Project Gutenberg ebook #39713.
const DEFAULT_URL: &str = "https://www.gutenberg.org/ebooks/39713.txt.utf-8";
const DEFAULT_PATH: &str = "data/corpus/foundations-of-science.txt";

/// The corpus to train on: the first command-line argument (a text file or
/// a folder of `.txt` files), or the default book, downloaded with `curl`
/// on first use.
pub fn corpus_path() -> PathBuf {
    if let Some(path) = std::env::args().nth(1) {
        return PathBuf::from(path);
    }

    let path = PathBuf::from(DEFAULT_PATH);
    if !path.exists() {
        println!("downloading the default corpus to {DEFAULT_PATH} ...");
        std::fs::create_dir_all(path.parent().unwrap())
            .expect("create data/corpus");
        let status = Command::new("curl")
            .args(["--fail", "--location", "--silent", "--show-error"])
            .arg("--output")
            .arg(&path)
            .arg(DEFAULT_URL)
            .status()
            .expect("run curl");
        if !status.success() {
            std::fs::remove_file(&path).ok();
            panic!(
                "download failed; fetch {DEFAULT_URL} yourself, or pass the \
                 path to any text file or folder of .txt files"
            );
        }
    }
    path
}

/// Truncates `s` to at most `max` characters, for printing.
pub fn preview(s: &str, max: usize) -> String {
    let short: String = s.chars().take(max).collect();
    if short.len() < s.len() {
        format!("{short}...")
    } else {
        short
    }
}
