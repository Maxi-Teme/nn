//! Token files: a tokenized corpus on disk, read without loading it.
//!
//! A corpus of a few hundred million tokens does not fit comfortably in RAM
//! as `Vec<usize>` (8 bytes per token). On disk it is stored as raw
//! little-endian `u16` (2 bytes per token, so vocabularies up to 65 536
//! tokens), and [`TokenFile`] memory-maps it: the operating system pages
//! in only the parts that training actually reads, and the file behaves
//! like a `&[u16]`.
//!
//! The files have no header; the vocabulary that produced them is kept
//! next to them (see the `tokenize_corpus` example).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use memmap2::Mmap;

use crate::Error;

// The bytes are reinterpreted as `u16` in place, which reads them as
// little-endian only on little-endian machines (x86 and Apple Silicon).
#[cfg(target_endian = "big")]
compile_error!("token files are little-endian; big-endian is not supported");

/// A read-only, memory-mapped file of `u16` token ids.
#[derive(Debug)]
pub struct TokenFile {
    map: Option<Mmap>,
}

impl TokenFile {
    /// Maps the file at `path`.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be opened or mapped, or if its length is
    /// odd (not a whole number of `u16`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let file = File::open(path.as_ref())?;
        let len = file.metadata()?.len();
        if len % 2 != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "{}: odd length, not a u16 token file",
                    path.as_ref().display()
                ),
            )
            .into());
        }
        // Mapping an empty file fails on some systems.
        if len == 0 {
            return Ok(Self { map: None });
        }
        // SAFETY: the file is only read. Changing it while it is mapped
        // would change the tokens under us, which the training scripts
        // never do.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Self { map: Some(map) })
    }

    /// The tokens, as a slice backed by the file.
    pub fn tokens(&self) -> &[u16] {
        match &self.map {
            None => &[],
            Some(map) => {
                // A mapping starts on a page boundary, so it is aligned for
                // u16; the length was checked to be even.
                let (prefix, tokens, suffix) = unsafe { map.align_to::<u16>() };
                assert!(prefix.is_empty() && suffix.is_empty());
                tokens
            }
        }
    }

    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.tokens().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Writes token ids to a file in the format [`TokenFile`] reads.
#[derive(Debug)]
pub struct TokenWriter {
    writer: BufWriter<File>,
    written: usize,
}

impl TokenWriter {
    pub fn create(path: impl AsRef<Path>) -> Result<Self, Error> {
        Ok(Self {
            writer: BufWriter::with_capacity(1 << 20, File::create(path)?),
            written: 0,
        })
    }

    /// Appends `ids`.
    ///
    /// # Errors
    ///
    /// Fails if writing fails or an id does not fit in `u16` (a
    /// vocabulary of more than 65 536 tokens). Nothing is written then.
    pub fn write(&mut self, ids: &[usize]) -> Result<(), Error> {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            let id = u16::try_from(id).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("token id {id} does not fit in a u16 token file"),
                )
            })?;
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        self.writer.write_all(&bytes)?;
        self.written += ids.len();
        Ok(())
    }

    /// Tokens written so far.
    pub fn written(&self) -> usize {
        self.written
    }

    /// Flushes the file and returns the number of tokens written.
    pub fn finish(mut self) -> Result<usize, Error> {
        self.writer.flush()?;
        Ok(self.written)
    }
}
