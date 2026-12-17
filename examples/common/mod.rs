//! Shared by the examples that train on a text corpus.
#![allow(dead_code)]

use std::collections::HashMap;
use std::fmt::Debug;
use std::path::PathBuf;
use std::process::Command;
use std::str::FromStr;

/// The default corpus: seven public-domain books of mathematical prose from
/// Project Gutenberg (about 4 MB), as `(ebook number, file name)`. Kept in
/// step with `scripts/download_maths_corpus.sh`.
const DEFAULT_BOOKS: &[(u32, &str)] = &[
    (39713, "poincare-foundations-of-science.txt"),
    (57359, "venn-logic-of-chance.txt"),
    (18440, "jevons-logic-deductive-and-inductive.txt"),
    (16449, "conant-number-concept.txt"),
    (22599, "smith-karpinski-hindu-arabic-numerals.txt"),
    (26481, "cutler-romance-of-mathematics.txt"),
    (201, "abbott-flatland.txt"),
];
const DEFAULT_DIR: &str = "data/corpus/maths";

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

    /// The positional path argument, if given.
    pub fn corpus_arg(&self) -> Option<PathBuf> {
        self.corpus.clone()
    }

    /// The corpus path argument, or the default book.
    pub fn corpus(&self) -> PathBuf {
        self.corpus.clone().unwrap_or_else(default_corpus)
    }
}

/// The default corpus folder, with any missing book downloaded with `curl`.
pub fn default_corpus() -> PathBuf {
    let dir = PathBuf::from(DEFAULT_DIR);
    std::fs::create_dir_all(&dir).expect("create data/corpus/maths");
    for &(id, name) in DEFAULT_BOOKS {
        let path = dir.join(name);
        if path.exists() {
            continue;
        }
        let url = format!("https://www.gutenberg.org/ebooks/{id}.txt.utf-8");
        println!("downloading {name} ...");
        let status = Command::new("curl")
            .args(["--fail", "--location", "--silent", "--show-error"])
            .arg("--output")
            .arg(&path)
            .arg(&url)
            .status()
            .expect("run curl");
        if !status.success() {
            std::fs::remove_file(&path).ok();
            panic!(
                "download of {url} failed; pass the path to any text file or \
                 folder of .txt files instead"
            );
        }
    }
    dir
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
