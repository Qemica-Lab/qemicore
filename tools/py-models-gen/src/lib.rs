//! The typed Python API, generated from the Rust JSON Schema.
//!
//! # One definition, three renderings
//!
//! `JobSpec`, `CalcResult` and the plan and graph documents are serde types,
//! and the serde attributes on them are the contract. This crate renders that
//! contract twice more, and never by hand:
//!
//! 1. **JSON Schema**, by `schemars` reading the same serde attributes
//!    (`rename`, `default`, `skip_serializing_if`, tagged and untagged enums,
//!    `flatten`, `deny_unknown_fields`). Two contracts are written, because a
//!    serde type has two: what the engine *accepts* (deserialize: a field with a
//!    default may be omitted) and what it *writes* (serialize: a field is absent
//!    only when `skip_serializing_if` says so). [`schema`] builds both.
//! 2. **Python dataclasses**, by [`python`] reading those two schema documents
//!    and nothing else — not the Rust source — so the models are exactly as
//!    good as the schema and a gap in one is a gap in the other.
//!
//! The JSON boundary underneath is unchanged: the bindings still take and
//! return JSON text, and a model is only a typed view built from and back into
//! that text.
//!
//! # Why committed, with a `--check`
//!
//! The schema files and the Python modules are checked into the tree and the
//! `--check` mode re-renders them and compares byte for byte, as `manual-gen`
//! does for the method reference: a schema change that did not regenerate the
//! models fails the gate instead of shipping a Python API that describes
//! yesterday's engine. Nothing volatile may enter the output — no timestamp,
//! no path, no hash of the build.

pub mod python;
pub mod schema;
pub mod validate;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use qemicore_common::{QError, Result};

/// Where the serialize-contract schema is written, relative to the workspace root.
pub const SERIALIZE_SCHEMA: &str = "bindings/qemicore-py/schema/qemicore.serialize.schema.json";

/// Where the deserialize-contract schema is written.
pub const DESERIALIZE_SCHEMA: &str = "bindings/qemicore-py/schema/qemicore.deserialize.schema.json";

/// The directory the generated Python modules are written into.
pub const PYTHON_MODELS: &str = "bindings/qemicore-py/python/qemicore/models";

/// The workspace root this crate was compiled in.
#[must_use]
pub fn default_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

/// Every generated file, keyed by its path relative to the workspace root.
///
/// # Errors
/// Returns [`QError::Unsupported`] when the schema uses a construct the Python
/// generator does not translate (it refuses rather than emitting a looser
/// type), and [`QError::Internal`] if a schema cannot be rendered as JSON.
pub fn render_all() -> Result<BTreeMap<String, String>> {
    let serialize = schema::document(schema::Contract::Serialize);
    let deserialize = schema::document(schema::Contract::Deserialize);
    let mut files = BTreeMap::new();
    files.insert(SERIALIZE_SCHEMA.to_string(), schema::to_text(&serialize)?);
    files.insert(
        DESERIALIZE_SCHEMA.to_string(),
        schema::to_text(&deserialize)?,
    );
    for (name, text) in python::generate(&serialize, &deserialize)? {
        files.insert(format!("{PYTHON_MODELS}/{name}"), text);
    }
    Ok(files)
}

/// The generated files whose committed copy under `root` differs from a fresh
/// rendering, or is missing.
///
/// # Errors
/// As [`render_all`].
pub fn stale(root: &Path) -> Result<Vec<String>> {
    let mut stale = Vec::new();
    for (path, text) in render_all()? {
        match std::fs::read_to_string(root.join(&path)) {
            Ok(committed) if committed == text => {}
            _ => stale.push(path),
        }
    }
    Ok(stale)
}

/// Write every generated file under `root`.
///
/// # Errors
/// As [`render_all`], and [`QError::Io`] when a file cannot be written.
pub fn write_all(root: &Path) -> Result<Vec<String>> {
    let files = render_all()?;
    let mut written = Vec::with_capacity(files.len());
    for (path, text) in files {
        let target = root.join(&path);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| io(&path, &e))?;
        }
        std::fs::write(&target, text).map_err(|e| io(&path, &e))?;
        written.push(path);
    }
    Ok(written)
}

fn io(path: &str, error: &std::io::Error) -> QError {
    QError::Io {
        path: path.to_string(),
        message: error.to_string(),
    }
}
