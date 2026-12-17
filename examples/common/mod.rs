//! Shared by the examples that train on a text corpus.
#![allow(dead_code)]

use std::collections::HashMap;
use std::fmt::Debug;
use std::path::PathBuf;
use std::process::Command;
use std::str::FromStr;

/// The default corpus: Henri Poincaré, "The Foundations of Science"
/// (Science and Hypothesis, The Value of Science, Science and Method),
/// about 1 MB of public-domain prose on geometry, number, probability and
/// physics. Project Gutenberg ebook #39713.
const DEFAULT_URL: &str = "https://www.gutenberg.org/ebooks/39713.txt.utf-8";
const DEFAULT_PATH: &str = "data/corpus/foundations-of-science.txt";

/// Command-line arguments: an optional corpus path and `--name value`
/// options.
///
/// Read every option with [`Args::get`], then call [`Args::finish`], which
/// rejects options that were not read (most likely typos).
pub struct Args {
    corpus: Option<PathBuf>,
    options: HashMap<String, String>,
    used: Vec<String>,
    help: Vec<String>,
}

impl Args {
    pub fn parse() -> Self {
        let mut corpus = None;
        let mut options = HashMap::new();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if let Some(name) = arg.strip_prefix("--") {
                let value = args
                    .next()
                    .unwrap_or_else(|| panic!("--{name} needs a value"));
                options.insert(name.to_owned(), value);
            } else if corpus.is_none() {
                corpus = Some(PathBuf::from(arg));
            } else {
                panic!("unexpected argument {arg:?}");
            }
        }
        Self {
            corpus,
            options,
            used: Vec::new(),
            help: Vec::new(),
        }
    }

    /// The value of `--name`, or `default`.
    pub fn get<T>(&mut self, name: &str, default: T) -> T
    where
        T: FromStr + Debug,
        T::Err: Debug,
    {
        self.used.push(name.to_owned());
        self.help.push(format!("  --{name} (default {default:?})"));
        match self.options.get(name) {
            Some(value) => value
                .parse()
                .unwrap_or_else(|e| panic!("--{name} {value:?}: {e:?}")),
            None => default,
        }
    }

    /// The value of `--name`, if given.
    pub fn get_opt(&mut self, name: &str) -> Option<String> {
        self.used.push(name.to_owned());
        self.help.push(format!("  --{name} (optional)"));
        self.options.get(name).cloned()
    }

    /// Fails on options that no [`Args::get`] asked for, and lists the
    /// known ones.
    pub fn finish(&self) {
        let unknown: Vec<&String> = self
            .options
            .keys()
            .filter(|name| !self.used.contains(name))
            .collect();
        if !unknown.is_empty() {
            eprintln!("unknown options {unknown:?}; known options:");
            for line in &self.help {
                eprintln!("{line}");
            }
            std::process::exit(2);
        }
    }

    /// The corpus path argument, or the default book.
    pub fn corpus(&self) -> PathBuf {
        self.corpus.clone().unwrap_or_else(default_corpus)
    }
}

/// The default book, downloaded with `curl` on first use.
pub fn default_corpus() -> PathBuf {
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
