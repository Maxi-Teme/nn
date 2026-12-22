//! Filters, cleans, deduplicates and splits the downloaded corpus.
//!
//! cargo run --release --example build_corpus [--option value ...]
//!
//! Reads what `scripts/download_corpus.py` saved in `data/corpus/download/`
//! and writes `data/corpus/electronics/train.txt` and `val.txt`, documents
//! separated by a line `<|endoftext|>`, for the `tokenize_corpus` example.
//! Nothing is downloaded here, so the filters can be tuned and the corpus
//! rebuilt in minutes.
//!
//! Sources, in order (earlier ones win when text repeats):
//!
//! 1. `textbooks.jsonl` and `manuals.jsonl`: all of it.
//! 2. `stackexchange/`: each question with score at least
//!    `--se-min-score`, then its accepted and best-scored answers (up to
//!    `--se-max-answers`, score at least `--se-min-score`). HTML becomes
//!    plain text with all entities decoded; the CircuitLab note under
//!    schematics, image placeholders and "Edit:" markers go.
//! 3. `wikipedia/`: articles that pass the keyword filter (`wikipedia_topic`,
//!    up to `--wikipedia-topic-mb`), and an even random slice of the rest
//!    (`wikipedia_general`, up to `--wikipedia-general-mb`).
//! 4. `fineweb-edu/`: pages with educational score at least
//!    `--min-edu-score` that pass the keyword filter, up to `--fineweb-mb`.
//!
//! The keyword filter counts words about electricity (each counts double)
//! and physics per 100 words in the first 6000 bytes; a document passes
//! with a score of at least `--wikipedia-min-score` or
//! `--fineweb-min-score` and at least 5 different keywords.
//!
//! Cleaning: Windows line endings, control characters, trailing spaces and
//! runs of blank lines go. Deduplication drops a document whose text (case
//! and spacing ignored) was seen before, and every paragraph of 200 or more
//! characters seen before. The validation split takes the documents whose
//! id hashes below `--val-fraction`, so a document stays on its side when
//! the corpus is rebuilt.
//!
//! Megabyte limits count kept text; 0 means no limit.

mod common;

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Instant;

use nn::NNError;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::{Field, Row};
use parquet::schema::types::Type;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const END_OF_TEXT: &str = "<|endoftext|>";
/// Bytes of a document the keyword filter looks at.
const FILTER_BYTES: usize = 6000;
/// Paragraphs at least this long are deduplicated.
const MIN_DEDUP_PARAGRAPH: usize = 200;
/// About this much Wikipedia article text in the 2023-11 dump, to spread
/// the general slice over all of it.
const WIKIPEDIA_BYTES: f64 = 20e9;

/// Words about electricity and electronics; each counts double.
const ELECTRICAL: &str = "
voltage volts volt current amps ampere amperes ammeter resistor resistors
resistance ohm ohms capacitor capacitors capacitance inductor inductors
inductance transistor transistors mosfet bjt diode diodes led leds
semiconductor semiconductors circuit circuits schematic breadboard pcb
solder soldering multimeter oscilloscope wattage watt watts kilowatt kwh
transformer transformers rectifier inverter relay relays fuse fuses breaker
breakers rcd gfci gfi afci wiring wire wires cable conductor conductors
insulation earthing grounding grounded neutral mains outlet outlets socket
sockets plug switchgear electrician electrical electric electricity
electronics electronic amplifier op-amp opamp oscillator microcontroller
arduino voltmeter impedance reactance kirchhoff ohm's alternating
direct-current ac dc battery batteries charger charging electrode
electrolytic potentiometer thermistor photodiode solenoid motor motors
generator alternator dynamo coil coils winding windings ferrite
electromagnetic electromagnet magnetic induction emf";
/// Broader physics and engineering words; each counts once.
const PHYSICS: &str = "
physics physical energy force forces momentum velocity acceleration mass
newton joule joules kelvin thermodynamics thermodynamic entropy heat
temperature pressure wave waves frequency wavelength oscillation
resonance optics photon photons electron electrons proton neutron atom
atoms atomic nucleus quantum relativity gravitational gravity field fields
charge charges coulomb electrostatic potential kinetic friction torque
engineering engineer engineers signal signals sensor sensors heater
appliance appliances thermostat power efficiency";

static KEYWORDS: LazyLock<HashMap<&'static str, u32>> = LazyLock::new(|| {
    let mut words: HashMap<&str, u32> =
        PHYSICS.split_whitespace().map(|w| (w, 1)).collect();
    words.extend(ELECTRICAL.split_whitespace().map(|w| (w, 2)));
    words
});

/// Keyword hits per 100 words and the number of different keywords, over
/// the first [`FILTER_BYTES`] of `text`.
fn topic_score(text: &str) -> (f64, usize) {
    let head = &text[..floor_char_boundary(text, FILTER_BYTES)];
    let lower = head.to_lowercase();
    let mut words = 0usize;
    let mut hits = 0u32;
    let mut distinct = HashSet::new();
    let is_word_char =
        |c: char| c.is_ascii_lowercase() || c == '\'' || c == '-';
    for word in lower.split(|c: char| !is_word_char(c)) {
        let word = word.trim_matches(|c| c == '\'' || c == '-');
        if word.is_empty() {
            continue;
        }
        words += 1;
        if let Some((&keyword, &weight)) = KEYWORDS.get_key_value(word) {
            hits += weight;
            distinct.insert(keyword);
        }
    }
    if words == 0 {
        return (0.0, 0);
    }
    (100.0 * f64::from(hits) / words as f64, distinct.len())
}

fn on_topic(text: &str, min_score: f64) -> bool {
    let (score, distinct) = topic_score(text);
    score >= min_score && distinct >= 5
}

fn floor_char_boundary(text: &str, max: usize) -> usize {
    if max >= text.len() {
        return text.len();
    }
    (0..=max)
        .rev()
        .find(|&i| text.is_char_boundary(i))
        .unwrap_or(0)
}

fn hash<T: Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// A number in [0, 1) that depends only on `key`.
fn stable_fraction(key: &str) -> f64 {
    hash(key) as f64 / 2f64.powi(64)
}

/// One document on its way to the corpus.
#[derive(Deserialize)]
struct Doc {
    id: String,
    source: String,
    text: String,
}

#[derive(Default, Serialize)]
struct SourceStats {
    documents_seen: usize,
    over_limit: usize,
    duplicate_documents: usize,
    duplicate_paragraphs: usize,
    too_short: usize,
    train_documents: usize,
    train_bytes: usize,
    val_documents: usize,
    val_bytes: usize,
}

/// Cleans, deduplicates, splits and writes documents, keeping count.
struct Sink {
    train: BufWriter<File>,
    val: BufWriter<File>,
    seen_documents: HashSet<u64>,
    seen_paragraphs: HashSet<u64>,
    /// Kept-text limit per source in bytes; missing or 0 means none.
    limits: HashMap<String, usize>,
    stats: Vec<(String, SourceStats)>,
    val_fraction: f64,
    min_chars: usize,
}

impl Sink {
    fn stats(&mut self, source: &str) -> &mut SourceStats {
        if let Some(i) = self.stats.iter().position(|(s, _)| s == source) {
            return &mut self.stats[i].1;
        }
        self.stats.push((source.to_owned(), SourceStats::default()));
        &mut self.stats.last_mut().unwrap().1
    }

    fn full(&self, source: &str) -> bool {
        let limit = self.limits.get(source).copied().unwrap_or(0);
        limit > 0
            && self.stats.iter().any(|(s, st)| {
                s == source && st.train_bytes + st.val_bytes >= limit
            })
    }

    fn add(&mut self, doc: Doc) -> Result<(), NNError> {
        let full = self.full(&doc.source);
        let stats = self.stats(&doc.source);
        stats.documents_seen += 1;
        if full {
            stats.over_limit += 1;
            return Ok(());
        }
        let text = clean(&doc.text);
        let key = hash(&normalize(&text));
        if !self.seen_documents.insert(key) {
            self.stats(&doc.source).duplicate_documents += 1;
            return Ok(());
        }
        let mut kept = Vec::new();
        let mut duplicates = 0;
        for paragraph in text.split("\n\n") {
            if paragraph.len() >= MIN_DEDUP_PARAGRAPH
                && !self.seen_paragraphs.insert(hash(&normalize(paragraph)))
            {
                duplicates += 1;
                continue;
            }
            kept.push(paragraph);
        }
        let text = kept.join("\n\n");
        let text = text.trim();
        let min_chars = self.min_chars;
        let is_val = stable_fraction(&doc.id) < self.val_fraction;
        let stats = self.stats(&doc.source);
        stats.duplicate_paragraphs += duplicates;
        if text.chars().count() < min_chars {
            stats.too_short += 1;
            return Ok(());
        }
        let bytes = text.len() + 1;
        if is_val {
            stats.val_documents += 1;
            stats.val_bytes += bytes;
            writeln!(self.val, "{text}\n{END_OF_TEXT}")?;
        } else {
            stats.train_documents += 1;
            stats.train_bytes += bytes;
            writeln!(self.train, "{text}\n{END_OF_TEXT}")?;
        }
        Ok(())
    }
}

/// Lower case, single spaces: what counts as "the same text".
fn normalize(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn clean(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let text = text.replace(END_OF_TEXT, "").replace('\u{a0}', " ");
    let text: String = text
        .chars()
        .filter(|&c| {
            c == '\n'
                || c == '\t'
                || !(c.is_control() || c == '\u{200b}' || c == '\u{feff}')
        })
        .collect();
    let mut out = String::with_capacity(text.len());
    let mut blank_run = 0;
    for line in text.lines() {
        let line = line.trim_end_matches([' ', '\t', '\u{a0}']);
        if line.trim().is_empty() {
            blank_run += 1;
            if blank_run > 1 {
                continue;
            }
            out.push('\n');
        } else {
            blank_run = 0;
            out.push_str(line);
            out.push('\n');
        }
    }
    out.trim().to_owned()
}

/// Plain text of a Stack Exchange post body.
fn post_text(html: &str) -> String {
    strip_post_boilerplate(&html_to_text(html))
}

/// Visible text of a Stack Exchange post body (HTML): block tags become
/// line breaks, list items get a dash, other tags go, entities are decoded.
fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(start) = rest.find('<') {
        out.push_str(&decode_entities(&rest[..start]));
        let Some(end) = rest[start..].find('>') else {
            rest = &rest[start..];
            break;
        };
        let tag = rest[start + 1..start + end].trim().to_ascii_lowercase();
        let name: String = tag
            .trim_start_matches('/')
            .chars()
            .take_while(char::is_ascii_alphanumeric)
            .collect();
        match name.as_str() {
            "li" if !tag.starts_with('/') => out.push_str("\n- "),
            "p" | "br" | "div" | "pre" | "blockquote" | "ul" | "ol" | "tr"
            | "table" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "hr" => {
                out.push('\n');
            }
            "td" | "th" if tag.starts_with('/') => out.push_str(" | "),
            _ => {}
        }
        rest = &rest[start + end + 1..];
    }
    out.push_str(&decode_entities(rest));
    // One blank line at most between blocks.
    let mut text = String::with_capacity(out.len());
    let mut pending_blank = false;
    for line in out.lines().map(str::trim_end) {
        if line.trim().is_empty() {
            pending_blank = !text.is_empty();
            continue;
        }
        if !text.is_empty() {
            text.push('\n');
            if pending_blank {
                text.push('\n');
            }
        }
        text.push_str(line);
        pending_blank = false;
    }
    text.trim().to_owned()
}

/// `&amp;`, `&ndash;`, `&#937;` and every other HTML entity to its
/// character.
fn decode_entities(text: &str) -> String {
    html_escape::decode_html_entities(text).into_owned()
}

/// Drops Stack Exchange boilerplate from a post turned into text: the
/// CircuitLab note under every embedded schematic, image placeholders, and
/// "Edit:" / "Update:" markers (the text after them stays).
fn strip_post_boilerplate(text: &str) -> String {
    let mut lines = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        let lower = trimmed.to_lowercase();
        if lower.starts_with("simulate this circuit")
            || lower.contains("schematic created using circuitlab")
            || lower == "enter image description here"
        {
            continue;
        }
        let rest = strip_edit_marker(trimmed);
        if rest.len() != trimmed.len() {
            if !rest.is_empty() {
                lines.push(rest.to_owned());
            }
            continue;
        }
        lines.push(line.to_owned());
    }
    let mut text = lines.join("\n");
    while text.contains("\n\n\n") {
        text = text.replace("\n\n\n", "\n\n");
    }
    text.trim().to_owned()
}

/// `line` without a leading "Edit:", "EDIT 2:", "Update:" or "Edit -"
/// marker; unchanged if it has none.
fn strip_edit_marker(line: &str) -> &str {
    let lower = line.to_ascii_lowercase();
    for marker in ["edit", "update"] {
        let Some(rest) = lower.strip_prefix(marker) else {
            continue;
        };
        // An optional number, then ':' or '-'.
        let after_number =
            rest.trim_start_matches(|c: char| c.is_ascii_digit() || c == ' ');
        if let Some(after) = after_number
            .strip_prefix(':')
            .or_else(|| after_number.strip_prefix(" -"))
            .or_else(|| after_number.strip_prefix('-'))
        {
            let cut = line.len() - after.len();
            return line[cut..].trim_start_matches(['*', ' ']).trim();
        }
    }
    line
}

// ---------------------------------------------------------------------------
// Parquet

/// Fields of a row by column name.
struct Columns<'a>(HashMap<&'a str, &'a Field>);

impl<'a> Columns<'a> {
    fn of(row: &'a Row) -> Self {
        Self(
            row.get_column_iter()
                .map(|(name, field)| (name.as_str(), field))
                .collect(),
        )
    }

    fn str(&self, name: &str) -> &'a str {
        match self.0.get(name) {
            Some(Field::Str(s)) => s,
            _ => "",
        }
    }

    fn int(&self, name: &str) -> i64 {
        match self.0.get(name) {
            Some(field) => field_int(field),
            None => 0,
        }
    }

    /// An id column, whatever its type.
    fn id(&self, name: &str) -> String {
        match self.0.get(name) {
            Some(Field::Str(s)) => s.clone(),
            Some(field) => field_int(field).to_string(),
            None => String::new(),
        }
    }
}

fn field_int(field: &Field) -> i64 {
    match field {
        Field::Byte(v) => i64::from(*v),
        Field::Short(v) => i64::from(*v),
        Field::Int(v) => i64::from(*v),
        Field::Long(v) => *v,
        Field::UByte(v) => i64::from(*v),
        Field::UShort(v) => i64::from(*v),
        Field::UInt(v) => i64::from(*v),
        Field::ULong(v) => *v as i64,
        Field::Float(v) => *v as i64,
        Field::Double(v) => *v as i64,
        Field::Bool(v) => i64::from(*v),
        Field::Str(s) => s.trim().parse().unwrap_or(0),
        _ => 0,
    }
}

/// Every `.parquet` file under `dir`, sorted, with its row groups.
fn row_groups(dir: &Path) -> Result<Vec<(PathBuf, usize)>, NNError> {
    let mut files = Vec::new();
    collect_parquet(dir, &mut files)?;
    files.sort();
    let mut groups = Vec::new();
    for file in files {
        let reader = open_parquet(&file)?;
        for i in 0..reader.metadata().num_row_groups() {
            groups.push((file.clone(), i));
        }
    }
    Ok(groups)
}

fn collect_parquet(
    dir: &Path,
    files: &mut Vec<PathBuf>,
) -> Result<(), NNError> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_parquet(&path, files)?;
        } else if path.extension().is_some_and(|e| e == "parquet") {
            files.push(path);
        }
    }
    Ok(())
}

fn open_parquet(path: &Path) -> Result<SerializedFileReader<File>, NNError> {
    SerializedFileReader::new(File::open(path)?)
        .map_err(|e| parquet_error(path, e))
}

fn parquet_error(path: &Path, error: impl std::fmt::Display) -> NNError {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!("{}: {error}", path.display()),
    )
    .into()
}

/// Calls `convert` on every row of row group `group` of `path`, reading
/// only `columns`, and returns the documents it keeps.
fn scan_group(
    path: &Path,
    group: usize,
    columns: &[&str],
    convert: &(dyn Fn(&Columns) -> Option<Doc> + Sync),
) -> Result<Vec<Doc>, NNError> {
    let reader = open_parquet(path)?;
    let schema = reader.metadata().file_metadata().schema();
    let fields = schema
        .get_fields()
        .iter()
        .filter(|f| columns.contains(&f.name()))
        .cloned()
        .collect();
    let projection = Type::group_type_builder(schema.name())
        .with_fields(fields)
        .build()
        .map_err(|e| parquet_error(path, e))?;
    let row_group = reader
        .get_row_group(group)
        .map_err(|e| parquet_error(path, e))?;
    let rows = row_group
        .get_row_iter(Some(projection))
        .map_err(|e| parquet_error(path, e))?;
    let mut docs = Vec::new();
    for row in rows {
        let row = row.map_err(|e| parquet_error(path, e))?;
        if let Some(doc) = convert(&Columns::of(&row)) {
            docs.push(doc);
        }
    }
    Ok(docs)
}

/// Runs `convert` over every row group under `dir` on all cores, and hands
/// the documents to `sink` in file order. Stops early once every source in
/// `sources` has reached its limit.
fn scan(
    name: &str,
    dir: &Path,
    columns: &[&str],
    sources: &[&str],
    sink: &mut Sink,
    convert: &(dyn Fn(&Columns) -> Option<Doc> + Sync),
) -> Result<(), NNError> {
    let groups = row_groups(dir)?;
    if groups.is_empty() {
        println!(
            "{name}: nothing in {} (not downloaded?), skipped",
            dir.display()
        );
        return Ok(());
    }
    let start = Instant::now();
    let batch = rayon::current_num_threads() * 2;
    for (i, chunk) in groups.chunks(batch).enumerate() {
        let results: Vec<Result<Vec<Doc>, NNError>> = chunk
            .par_iter()
            .map(|(path, group)| scan_group(path, *group, columns, convert))
            .collect();
        for docs in results {
            for doc in docs? {
                sink.add(doc)?;
            }
        }
        let done = ((i + 1) * batch).min(groups.len());
        let kept: usize = sources
            .iter()
            .map(|s| {
                let st = sink.stats(s);
                st.train_bytes + st.val_bytes
            })
            .sum();
        print!(
            "\r{name}: {done} of {} row groups, kept {:.0} MB, {:.0} s",
            groups.len(),
            kept as f64 / 1e6,
            start.elapsed().as_secs_f64()
        );
        std::io::stdout().flush()?;
        if sources.iter().all(|s| sink.full(s)) {
            print!(" (limit reached)");
            break;
        }
    }
    println!();
    Ok(())
}

fn read_jsonl(path: &Path, sink: &mut Sink) -> Result<(), NNError> {
    if !path.exists() {
        println!("{}: not there, skipped", path.display());
        return Ok(());
    }
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            sink.add(
                serde_json::from_str(&line).map_err(std::io::Error::from)?,
            )?;
        }
    }
    println!("{}: read", path.display());
    Ok(())
}

fn main() -> Result<(), NNError> {
    let mut args = common::Args::parse();
    let download =
        PathBuf::from(args.get("download", "data/corpus/download".to_owned()));
    let out =
        PathBuf::from(args.get("out", "data/corpus/electronics".to_owned()));
    let wiki_topic_mb = args.get("wikipedia-topic-mb", 400.0f64);
    let wiki_general_mb = args.get("wikipedia-general-mb", 100.0f64);
    let fineweb_mb = args.get("fineweb-mb", 500.0f64);
    let se_mb = args.get("stackexchange-mb", 0.0f64);
    let wiki_min_score = args.get("wikipedia-min-score", 4.0f64);
    let fineweb_min_score = args.get("fineweb-min-score", 5.0f64);
    let min_edu_score = args.get("min-edu-score", 3i64);
    let se_min_score = args.get("se-min-score", 1i64);
    let se_max_answers = args.get("se-max-answers", 3usize);
    let val_fraction = args.get("val-fraction", 0.005f64);
    let min_chars = args.get("min-chars", 300usize);
    args.finish();

    std::fs::create_dir_all(&out)?;
    let mb = |m: f64| (m * 1e6) as usize;
    let mut sink = Sink {
        train: BufWriter::new(File::create(out.join("train.txt"))?),
        val: BufWriter::new(File::create(out.join("val.txt"))?),
        seen_documents: HashSet::new(),
        seen_paragraphs: HashSet::new(),
        limits: HashMap::from([
            ("stackexchange".to_owned(), mb(se_mb)),
            ("wikipedia_topic".to_owned(), mb(wiki_topic_mb)),
            ("wikipedia_general".to_owned(), mb(wiki_general_mb)),
            ("fineweb_edu".to_owned(), mb(fineweb_mb)),
        ]),
        stats: Vec::new(),
        val_fraction,
        min_chars,
    };
    let start = Instant::now();

    read_jsonl(&download.join("textbooks.jsonl"), &mut sink)?;
    read_jsonl(&download.join("manuals.jsonl"), &mut sink)?;

    scan(
        "stackexchange",
        &download.join("stackexchange"),
        &[
            "Id",
            "PostTypeId",
            "Title",
            "Body",
            "Score",
            "AcceptedAnswerId",
            "Answers",
        ],
        &["stackexchange"],
        &mut sink,
        &|row| stack_exchange_thread(row, se_min_score, se_max_answers),
    )?;

    // Sample the general slice at a rate that spreads it over the whole
    // dump; the limit stops it if the estimate is off.
    let general_rate = (1.5 * wiki_general_mb * 1e6 / WIKIPEDIA_BYTES).min(1.0);
    scan(
        "wikipedia",
        &download.join("wikipedia"),
        &["id", "title", "text"],
        &["wikipedia_topic", "wikipedia_general"],
        &mut sink,
        &|row| {
            let text = row.str("text");
            if text.len() < 1000 {
                return None;
            }
            let id = row.id("id");
            let source = if on_topic(text, wiki_min_score) {
                "wikipedia_topic"
            } else if stable_fraction(&format!("general:{id}")) < general_rate {
                "wikipedia_general"
            } else {
                return None;
            };
            Some(Doc {
                text: format!("{}\n\n{text}", row.str("title")),
                id: format!("wikipedia:{id}"),
                source: source.to_owned(),
            })
        },
    )?;

    scan(
        "fineweb-edu",
        &download.join("fineweb-edu"),
        &["id", "text", "int_score"],
        &["fineweb_edu"],
        &mut sink,
        &|row| {
            let text = row.str("text");
            (row.int("int_score") >= min_edu_score
                && on_topic(text, fineweb_min_score))
            .then(|| Doc {
                id: format!("fineweb:{}", row.id("id")),
                source: "fineweb_edu".to_owned(),
                text: text.to_owned(),
            })
        },
    )?;

    sink.train.flush()?;
    sink.val.flush()?;

    // About 4 bytes of English per BPE token; tokenize_corpus counts
    // exactly.
    let total: usize = sink
        .stats
        .iter()
        .map(|(_, s)| s.train_bytes)
        .sum::<usize>()
        .max(1);
    println!(
        "\n{:20} {:>9} {:>9} {:>10} {:>6} {:>8} {:>9} {:>9}",
        "source",
        "docs",
        "train MB",
        "~M tokens",
        "share",
        "val docs",
        "dup docs",
        "over lim"
    );
    for (source, s) in &sink.stats {
        println!(
            "{source:20} {:9} {:9.1} {:10.1} {:5.1}% {:8} {:9} {:9}",
            s.train_documents,
            s.train_bytes as f64 / 1e6,
            s.train_bytes as f64 / 4e6,
            100.0 * s.train_bytes as f64 / total as f64,
            s.val_documents,
            s.duplicate_documents,
            s.over_limit
        );
    }
    println!(
        "{:20} {:9} {:9.1} {:10.1}",
        "total",
        sink.stats
            .iter()
            .map(|(_, s)| s.train_documents)
            .sum::<usize>(),
        total as f64 / 1e6,
        total as f64 / 4e6
    );
    let stats: HashMap<&str, &SourceStats> =
        sink.stats.iter().map(|(n, s)| (n.as_str(), s)).collect();
    serde_json::to_writer_pretty(File::create(out.join("stats.json"))?, &stats)
        .map_err(std::io::Error::from)?;
    println!(
        "\nwrote {} and val.txt in {:.0} s; next: cargo run --release --example tokenize_corpus",
        out.join("train.txt").display(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// A question and its best answers as one document, or `None` if the
/// question scores too low or has no good answer.
fn stack_exchange_thread(
    row: &Columns,
    min_score: i64,
    max_answers: usize,
) -> Option<Doc> {
    // Some exports hold answers as separate rows; only questions start a
    // thread here.
    if row.0.contains_key("PostTypeId") && row.int("PostTypeId") != 1 {
        return None;
    }
    if row.int("Score") < min_score {
        return None;
    }
    let accepted = row.id("AcceptedAnswerId");
    let mut answers: Vec<(bool, i64, String)> = match row.0.get("Answers") {
        Some(Field::ListInternal(list)) => list
            .elements()
            .iter()
            .filter_map(|answer| match answer {
                Field::Group(answer) => {
                    let answer = Columns::of(answer);
                    let is_accepted = answer.int("IsAccepted") == 1
                        || (!accepted.is_empty()
                            && accepted != "0"
                            && answer.id("Id") == accepted);
                    let score = answer.int("Score");
                    (score >= min_score).then(|| {
                        (is_accepted, score, html_to_text(answer.str("Body")))
                    })
                }
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    if answers.is_empty() {
        return None;
    }
    answers.sort_by_key(|a| std::cmp::Reverse((a.0, a.1)));
    let mut text = format!(
        "Question: {}\n\n{}",
        decode_entities(row.str("Title")),
        post_text(row.str("Body"))
    );
    for (_, _, body) in answers.into_iter().take(max_answers) {
        text.push_str("\n\nAnswer:\n\n");
        text.push_str(&body);
    }
    Some(Doc {
        id: format!("stackexchange:{}", row.id("Id")),
        source: "stackexchange".to_owned(),
        text,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_exchange_posts_lose_markup_and_boilerplate() {
        let html = "<p>Use 5&nbsp;V &ndash; not 12&#160;V &plusmn;10&percnt;.</p>\
            <p><img src=x></p><p>simulate this circuit &ndash; Schematic created using \
            <a href=y>CircuitLab</a></p><p><strong>Edit:</strong> it works.</p>\
            <p>EDIT 2:</p><p>Update - fixed.</p><p>Editing is fine.</p>";
        assert_eq!(
            post_text(html),
            "Use 5\u{a0}V \u{2013} not 12\u{a0}V \u{b1}10%.\n\nit works.\n\nfixed.\n\nEditing is fine."
        );
    }
}
