//! The binary file format of models, tokenizers and checkpoints.
//!
//! Every type with a `save` / `load` pair in nn goes through [`save`] and
//! [`load`], which also work for anything else that implements serde's
//! `Serialize` and `Deserialize` (an example's own checkpoint struct, for
//! instance).
//!
//! # Layout
//!
//! ```text
//! bytes 0..8    "nn-model"            magic, to recognize the file
//! byte  8       format version        currently 1
//! byte  9       bytes per number      4 (f32) or 8 (with the f64 feature)
//! bytes 10..    the value, encoded with postcard
//! ```
//!
//! [postcard](https://docs.rs/postcard) writes every field in order with
//! no names: integers as variable-length (1 byte for small values), floats
//! as their raw 4 or 8 little-endian bytes. A tensor is its shape followed
//! by its entries, so a model file is close to 4 bytes per parameter,
//! about a third of the JSON nn used before.
//!
//! The format has no field names, so a file only loads into the type that
//! wrote it, with the same fields in the same order. Changing a saved
//! struct makes older files unreadable; retrain or re-save them.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::{Float, NNError};

const MAGIC: &[u8; 8] = b"nn-model";
const VERSION: u8 = 1;
const HEADER_LEN: usize = MAGIC.len() + 2;

/// Writes `value` to `path` in nn's binary format.
///
/// The file is written under a temporary name and renamed when complete,
/// so an interrupted save never leaves a broken file behind.
pub fn save<T: Serialize + ?Sized>(
    value: &T,
    path: impl AsRef<Path>,
) -> Result<(), NNError> {
    let path = path.as_ref();
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(".tmp");
    let tmp = Path::new(&tmp_name);

    let mut writer = BufWriter::new(File::create(tmp)?);
    writer.write_all(MAGIC)?;
    writer.write_all(&[VERSION, size_of::<Float>() as u8])?;
    postcard::to_io(value, &mut writer).map_err(|e| NNError::Format {
        path: path.display().to_string(),
        message: e.to_string(),
    })?;
    writer.flush()?;
    drop(writer);
    std::fs::rename(tmp, path)?;
    Ok(())
}

/// Reads a value written by [`save`].
pub fn load<T: DeserializeOwned>(path: impl AsRef<Path>) -> Result<T, NNError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)?;
    let error = |message: String| NNError::Format {
        path: path.display().to_string(),
        message,
    };

    if bytes.len() < HEADER_LEN || &bytes[..MAGIC.len()] != MAGIC {
        let hint = if bytes.trim_ascii_start().starts_with(b"{") {
            "it looks like JSON, the format of older versions of nn; \
             convert it with the convert_json example or retrain"
        } else {
            "it is not an nn model file"
        };
        return Err(error(hint.to_owned()));
    }
    let (version, width) = (bytes[MAGIC.len()], bytes[MAGIC.len() + 1]);
    if version != VERSION {
        return Err(error(format!(
            "format version {version}, this build reads version {VERSION}"
        )));
    }
    if usize::from(width) != size_of::<Float>() {
        return Err(error(format!(
            "written with {}-bit numbers, this build uses {}-bit (the f64 \
             feature must match)",
            8 * width,
            8 * size_of::<Float>()
        )));
    }

    let (value, rest) = postcard::take_from_bytes(&bytes[HEADER_LEN..])
        .map_err(|e| {
            error(format!(
                "{e} (was it saved by another type or an older version of \
                 that type?)"
            ))
        })?;
    if !rest.is_empty() {
        return Err(error(format!(
            "{} bytes left over: the file was saved by another type",
            rest.len()
        )));
    }
    Ok(value)
}
