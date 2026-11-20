//! Native, integrity-checked semilocal model files (`.qecp`).
//!
//! One physical element per file, with an exact whole-basis-file hash binding.
//! The binding proves identity, NOT physical suitability. All files explicitly
//! say `validation unvalidated-model`; this version has no certified-data flag.
//! Provenance is hashed but not authenticated. No physical library, foreign
//! format importer, basis registration or SCF dispatch is enabled by this API.
//!
//! Headers are `key value` lines, followed by `element Z Ncore`, `local N`, N
//! rows of `actual_power exponent raw_coefficient`, `channel l N` blocks with
//! the same row shape (as many, and as high in l, as [`SemilocalEcp`] admits),
//! and `end`. Comments start with `#` on their
//! own line. All headers are required; unknown/duplicate data is refused.
//!
//! A multi-element set (`qemicore-ecp-set/0.1`, [`EcpSet`]) carries the same
//! header and one such block per element, bound to a basis file whose elements
//! are exactly the set's. The vendored def2 ECPs (`data/ecp/def2-*.qecp`) are
//! sets; [`crate::ecp_library`] pairs them with their valence orbitals.

use std::{collections::BTreeMap, fmt::Write as _};

use qemicore_common::{QError, Result, hash::content_hash};
use serde::Serialize;

use crate::{
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
    format::{self, BasisFile},
    loader,
};

/// Explicit column/convention version. Other versions are refused.
pub const FORMAT_VERSION: &str = "qemicore-ecp/0.1";
/// Version of the explicit canonical hash projection.
pub const HASH_SCHEMA: &str = "ecp-file/0.1";
/// Upper bound on input text, including comments, before parsing/allocating.
pub const MAX_FILE_BYTES: usize = 32 * 1024;
const MAX_VALUE_BYTES: usize = 1024;
/// Allocation bound on `channel` blocks per element (s through i); the
/// semilocal model's own, smaller ceiling is enforced by its constructor.
const MAX_CHANNEL_BLOCKS: usize = 7;
const HEADERS: [&str; 13] = [
    "format",
    "name",
    "upstream",
    "upstream_version",
    "citation",
    "license",
    "basis_name",
    "basis_hash",
    "units",
    "radial_power",
    "channels",
    "validation",
    "content_hash",
];
const CONVENTIONS: [(&str, &str); 4] = [
    ("units", "atomic"),
    ("radial_power", "actual"),
    ("channels", "delta-from-local"),
    ("validation", "unvalidated-model"),
];

/// Required attribution supplied by the data author, not externally verified.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Provenance {
    /// Publication or project from which the coefficients were taken.
    pub upstream: String,
    /// Version or retrieval date identifying that copy.
    pub upstream_version: String,
    /// Citation, or an explicit synthetic-model description for test data.
    pub citation: String,
    /// Licence statement for the supplied coefficients; not a licence audit.
    pub license: String,
}

/// Immutable validated model document. No unchecked deserialization path.
#[derive(Debug, Clone, PartialEq)]
pub struct EcpFile {
    name: String,
    provenance: Provenance,
    basis_name: String,
    basis_hash: String,
    model: SemilocalEcp,
}

#[derive(Serialize)]
struct HashedFile<'a> {
    format: &'a str,
    name: &'a str,
    provenance: &'a Provenance,
    basis_name: &'a str,
    basis_hash: &'a str,
    conventions: [(&'a str, &'a str); 4],
    atomic_number: u32,
    core_electrons: u32,
    local: Vec<(i32, f64, f64)>,
    channels: Vec<(u32, Vec<(i32, f64, f64)>)>,
}

fn invalid(source: &str, message: impl std::fmt::Display) -> QError {
    QError::InvalidInput {
        field: "ecp.file".into(),
        message: format!("{source}: {message}"),
    }
}

fn check_value(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_VALUE_BYTES
        && value.trim() == value
        && !value.chars().any(char::is_control)
}

fn check_hash(hash: &str) -> bool {
    hash.strip_prefix(format::HASH_PREFIX).is_some_and(|hex| {
        hex.len() == 64
            && hex
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

fn validate_metadata(
    source: &str,
    name: &str,
    provenance: &Provenance,
    basis_name: &str,
    basis_hash: &str,
) -> Result<()> {
    if [
        name,
        &provenance.upstream,
        &provenance.upstream_version,
        &provenance.citation,
        &provenance.license,
        basis_name,
    ]
    .iter()
    .any(|v| !check_value(v))
        || !check_hash(basis_hash)
    {
        return Err(invalid(
            source,
            "require single-line nonempty metadata (≤1024 bytes) and a lowercase blake3 basis hash",
        ));
    }
    Ok(())
}

// BasisFile has public mutable fields. Re-parse its rendered representation as
// well as checking its stamp, so an intentionally restamped malformed object
// cannot establish a binding. The existing basis parser owns its conventions.
fn checked_basis(source: &str, basis: &BasisFile, z: u32) -> Result<()> {
    basis.verify(source)?;
    let parsed = loader::load_str(source, &format::render(basis))?;
    if parsed.element(z).is_none() {
        return Err(invalid(source, format!("bound basis does not cover Z={z}")));
    }
    Ok(())
}

impl EcpFile {
    /// Construct a model document and bind it to a verified basis file.
    /// This records identity only; it does not approve a physical basis/ECP pair.
    ///
    /// # Errors
    /// Refuses blank/multiline/overlong metadata, corrupt or malformed basis
    /// files, or a basis not covering the model's physical atomic number.
    pub fn new(
        name: String,
        provenance: Provenance,
        model: SemilocalEcp,
        basis: &BasisFile,
    ) -> Result<Self> {
        checked_basis("ECP basis binding", basis, model.local().atomic_number())?;
        let file = Self {
            name,
            provenance,
            basis_name: basis.name.clone(),
            basis_hash: basis.stamp()?,
            model,
        };
        file.validate_metadata("ECP construction")?;
        Ok(file)
    }

    fn validate_metadata(&self, source: &str) -> Result<()> {
        validate_metadata(
            source,
            &self.name,
            &self.provenance,
            &self.basis_name,
            &self.basis_hash,
        )
    }

    /// Model label, part of its content identity.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Hashed attribution supplied by the author.
    #[must_use]
    pub fn provenance(&self) -> &Provenance {
        &self.provenance
    }
    /// Exact bound basis label, not an alias or a fuzzy family name.
    #[must_use]
    pub fn basis_name(&self) -> &str {
        &self.basis_name
    }
    /// Content hash of the entire bound basis file, including its provenance.
    #[must_use]
    pub fn basis_hash(&self) -> &str {
        &self.basis_hash
    }
    /// Complete model, retaining local and nonlocal terms together.
    #[must_use]
    pub fn model(&self) -> &SemilocalEcp {
        &self.model
    }

    /// Verify exact basis identity and physical-Z coverage, NOT suitability.
    /// No search, download, name substitution or basis instantiation occurs.
    ///
    /// # Errors
    /// Refuses malformed/corrupt/uncovered or differently hashed basis data.
    pub fn verify_basis(&self, source: &str, basis: &BasisFile) -> Result<()> {
        checked_basis(source, basis, self.model.local().atomic_number())?;
        if self.basis_name != basis.name || self.basis_hash != basis.stamp()? {
            return Err(invalid(
                source,
                "basis identity does not match the ECP binding",
            ));
        }
        Ok(())
    }

    /// Canonical hash of metadata, conventions, basis binding and model data.
    /// Channel order is canonical; radial term order is significant. Signed
    /// zero is normalized by Qemicore's shared hash convention.
    ///
    /// # Errors
    /// Propagates canonical serialization errors.
    pub fn stamp(&self) -> Result<String> {
        let rows = |terms: &[GaussianTerm]| {
            terms
                .iter()
                .map(|t| (t.power(), t.exponent(), t.coefficient()))
                .collect()
        };
        let hashed = HashedFile {
            format: FORMAT_VERSION,
            name: &self.name,
            provenance: &self.provenance,
            basis_name: &self.basis_name,
            basis_hash: &self.basis_hash,
            conventions: CONVENTIONS,
            atomic_number: self.model.local().atomic_number(),
            core_electrons: self.model.local().core_electrons(),
            local: rows(self.model.local().terms()),
            channels: self
                .model
                .channels()
                .iter()
                .map(|c| (c.l(), rows(c.corrections())))
                .collect(),
        };
        Ok(format!(
            "{}{}",
            format::HASH_PREFIX,
            content_hash(&hashed, HASH_SCHEMA)?.to_hex()
        ))
    }

    /// Canonical round-tripping text with a computed content stamp.
    /// Comments and original spacing are not preserved.
    ///
    /// # Errors
    /// Propagates canonical serialization errors.
    pub fn render(&self) -> Result<String> {
        let mut out = String::new();
        for (key, value) in [
            ("format", FORMAT_VERSION),
            ("name", &self.name),
            ("upstream", &self.provenance.upstream),
            ("upstream_version", &self.provenance.upstream_version),
            ("citation", &self.provenance.citation),
            ("license", &self.provenance.license),
            ("basis_name", &self.basis_name),
            ("basis_hash", &self.basis_hash),
        ]
        .into_iter()
        .chain(CONVENTIONS)
        {
            let _ = writeln!(out, "{key} {value}");
        }
        let _ = writeln!(
            out,
            "content_hash {}\n\nelement {} {}",
            self.stamp()?,
            self.model.local().atomic_number(),
            self.model.local().core_electrons()
        );
        let _ = writeln!(out, "local {}", self.model.local().terms().len());
        write_rows(&mut out, self.model.local().terms());
        for channel in self.model.channels() {
            let _ = writeln!(
                out,
                "channel {} {}",
                channel.l(),
                channel.corrections().len()
            );
            write_rows(&mut out, channel.corrections());
        }
        out.push_str("end\n");
        Ok(out)
    }
}

fn write_rows(out: &mut String, terms: &[GaussianTerm]) {
    for term in terms {
        let _ = writeln!(
            out,
            "  {} {} {}",
            term.power(),
            compact_float(term.exponent()),
            compact_float(term.coefficient())
        );
    }
}

// Display expands subnormals and large exponents into hundreds of digits.
// Keep canonical output below the parser's file cap even at model/metadata
// limits, without dropping a single bit of an otherwise valid finite input.
fn compact_float(value: f64) -> String {
    let plain = value.to_string();
    if plain.len() > 24 {
        format!("{value:e}")
    } else {
        plain
    }
}

/// Parse and verify a `.qecp` from caller-supplied text. No unchecked mode.
/// Basis binding is checked separately by [`EcpFile::verify_basis`].
///
/// # Errors
/// Returns `UNSUPPORTED` for unknown versions or conventions; `INVALID_INPUT`
/// for oversized, malformed, truncated, duplicate or hash-mismatched input.
/// Structural errors identify source and line; constructors validate every term.
pub fn load_str(source: &str, text: &str) -> Result<EcpFile> {
    if text.len() > MAX_FILE_BYTES {
        return Err(invalid(source, "ECP file exceeds 32 KiB"));
    }
    let mut input = Input {
        source,
        lines: text.lines().enumerate(),
        last: 0,
    };
    let (header, element) = read_header(&mut input, FORMAT_VERSION)?;
    let model = read_model(&mut input, element)?;
    if input.remaining().is_some() {
        return Err(input.error("unexpected data after end"));
    }
    let file = EcpFile {
        name: header["name"].into(),
        provenance: header_provenance(&header),
        basis_name: header["basis_name"].into(),
        basis_hash: header["basis_hash"].into(),
        model,
    };
    file.validate_metadata(source)?;
    if file.stamp()? != header["content_hash"] {
        return Err(invalid(
            source,
            "ECP content hash mismatch; data or provenance changed",
        ));
    }
    Ok(file)
}

fn header_provenance(header: &BTreeMap<&str, &str>) -> Provenance {
    Provenance {
        upstream: header["upstream"].into(),
        upstream_version: header["upstream_version"].into(),
        citation: header["citation"].into(),
        license: header["license"].into(),
    }
}

/// Every header line up to the first `element` line, which is returned.
/// `format` is the version this reader implements; any other is refused.
fn read_header<'a>(
    input: &mut Input<'a>,
    format: &str,
) -> Result<(BTreeMap<&'a str, &'a str>, &'a str)> {
    let source = input.source;
    let mut header = BTreeMap::new();
    let element = loop {
        let line = input.next()?;
        let (key, value) = line
            .split_once(char::is_whitespace)
            .map_or((line, ""), |(k, v)| (k, v.trim()));
        if key == "element" {
            break line;
        }
        if !HEADERS.contains(&key) || !check_value(value) || header.insert(key, value).is_some() {
            return Err(input.error("unknown, duplicate or invalid header"));
        }
    };
    for key in HEADERS {
        if !header.contains_key(key) {
            return Err(input.error(format!("missing header {key}")));
        }
    }
    for (key, expected) in [("format", format)].into_iter().chain(CONVENTIONS) {
        if header[key] != expected {
            return Err(QError::Unsupported {
                what: format!("{source}: ECP {key} {:?}", header[key]),
                hint: Some(format!("require {expected}; no implicit conversion")),
            });
        }
    }
    if !check_hash(header["content_hash"]) || !check_hash(header["basis_hash"]) {
        return Err(input.error("malformed content or basis hash"));
    }
    Ok((header, element))
}

/// One `element Z Ncore` block through its `end` line, validated by the
/// [`crate::ecp`] constructors (which own the channel and term limits).
fn read_model(input: &mut Input<'_>, element: &str) -> Result<SemilocalEcp> {
    let fields: Vec<_> = element.split_whitespace().collect();
    if fields.len() != 3 || fields[0] != "element" {
        return Err(input.error("require element Z Ncore"));
    }
    let z = input.integer(fields[1])?;
    let core = input.integer(fields[2])?;
    let line = input.next()?;
    let fields: Vec<_> = line.split_whitespace().collect();
    if fields.len() != 2 || fields[0] != "local" {
        return Err(input.error("require local N before channels"));
    }
    let count = input.integer(fields[1])?;
    let local_terms = input.rows(count)?;
    let local = LocalEcp::new(z, core, local_terms).map_err(|e| input.error(e))?;
    let mut channels = Vec::new();
    loop {
        let line = input.next()?;
        if line == "end" {
            break;
        }
        let fields: Vec<_> = line.split_whitespace().collect();
        // A structural bound on allocation only; the angular-channel ceiling
        // and uniqueness belong to `SemilocalEcp::new`, which owns them.
        if fields.len() != 3 || fields[0] != "channel" || channels.len() == MAX_CHANNEL_BLOCKS {
            return Err(input.error("require channel l N blocks (at most seven), then end"));
        }
        let l = input.integer(fields[1])?;
        let count = input.integer(fields[2])?;
        let terms = input.rows(count)?;
        channels.push(ProjectorChannel::new(l, terms).map_err(|e| input.error(e))?);
    }
    SemilocalEcp::new(local, channels).map_err(|e| input.error(e))
}

struct Input<'a> {
    source: &'a str,
    lines: std::iter::Enumerate<std::str::Lines<'a>>,
    last: usize,
}

impl<'a> Input<'a> {
    fn error(&self, message: impl std::fmt::Display) -> QError {
        invalid(self.source, format!("line {}: {message}", self.last))
    }
    fn remaining(&mut self) -> Option<&'a str> {
        for (index, raw) in self.lines.by_ref() {
            self.last = index + 1;
            let line = raw.trim();
            if !line.is_empty() && !line.starts_with('#') {
                return Some(line);
            }
        }
        None
    }
    fn next(&mut self) -> Result<&'a str> {
        self.remaining()
            .ok_or_else(|| self.error("unexpected end of ECP file"))
    }
    fn integer(&self, text: &str) -> Result<u32> {
        text.parse()
            .map_err(|_| self.error("expected unsigned integer"))
    }
    fn rows(&mut self, count: u32) -> Result<Vec<GaussianTerm>> {
        if count > 16 {
            return Err(self.error("at most 16 radial terms per block"));
        }
        let mut rows = Vec::new();
        for _ in 0..count {
            let line = self.next()?;
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields.len() != 3 {
                return Err(self.error("require actual_power exponent raw_coefficient"));
            }
            let power = fields[0]
                .parse()
                .map_err(|_| self.error("expected signed actual radial power"))?;
            let exponent = fields[1]
                .parse()
                .map_err(|_| self.error("expected finite Gaussian exponent"))?;
            let coefficient = fields[2]
                .parse()
                .map_err(|_| self.error("expected finite raw coefficient"))?;
            rows.push(GaussianTerm::new(power, exponent, coefficient).map_err(|e| self.error(e))?);
        }
        Ok(rows)
    }
}

pub use set::{
    EcpSet, MAX_SET_BYTES, MAX_SET_ELEMENTS, SET_FORMAT_VERSION, SET_HASH_SCHEMA, load_set_str,
};

/// Multi-element `.qecp` sets: one potential per element of one bound basis.
///
/// A published ECP family is one table per element, paired with a basis file
/// that covers the same elements; def2-SVP's valence part and its def2 ECP
/// (Stuttgart–Köln) are 51 such pairs. Fifty-one single-element files bound
/// to one basis would say the same thing less checkably, so a set is one file:
/// the single-element header, then one `element … end` block per element in
/// strictly ascending Z. The blocks use exactly the single-element grammar and
/// the [`crate::ecp`] constructors, so a set admits nothing a single file
/// would refuse (channels l ≤ 2, at most three, sixteen terms a block).
///
/// The binding is stricter than a single file's: the set's elements must be
/// EXACTLY the bound basis file's. A valence basis element without its
/// potential would be an all-electron Hamiltonian on a valence-only basis; a
/// potential without orbitals is a table nobody can use. Both are refused.
mod set {
    use super::{
        BTreeMap, BasisFile, CONVENTIONS, GaussianTerm, Input, Provenance, Result, SemilocalEcp,
        Serialize, content_hash, format, header_provenance, invalid, loader, read_header,
        read_model, validate_metadata, write_rows,
    };
    use std::fmt::Write as _;

    /// Format version of a multi-element set. Other versions are refused.
    pub const SET_FORMAT_VERSION: &str = "qemicore-ecp-set/0.1";
    /// Version of the set's canonical hash projection.
    pub const SET_HASH_SCHEMA: &str = "ecp-set/0.1";
    /// Upper bound on set text, including comments, before parsing.
    pub const MAX_SET_BYTES: usize = 256 * 1024;
    /// Upper bound on the number of element blocks.
    pub const MAX_SET_ELEMENTS: usize = 118;

    /// Immutable, validated multi-element model document bound to one basis.
    #[derive(Debug, Clone, PartialEq)]
    pub struct EcpSet {
        name: String,
        provenance: Provenance,
        basis_name: String,
        basis_hash: String,
        models: Vec<SemilocalEcp>,
    }

    type Rows = Vec<(i32, f64, f64)>;

    #[derive(Serialize)]
    struct HashedSet<'a> {
        format: &'a str,
        name: &'a str,
        provenance: &'a Provenance,
        basis_name: &'a str,
        basis_hash: &'a str,
        conventions: [(&'a str, &'a str); 4],
        elements: Vec<(u32, u32, Rows, Vec<(u32, Rows)>)>,
    }

    fn rows(terms: &[GaussianTerm]) -> Rows {
        terms
            .iter()
            .map(|t| (t.power(), t.exponent(), t.coefficient()))
            .collect()
    }

    /// Re-parse the rendered basis (as the single-file binding does) and
    /// require its elements to be exactly `zs`.
    fn checked_basis(source: &str, basis: &BasisFile, zs: &[u32]) -> Result<()> {
        basis.verify(source)?;
        let parsed = loader::load_str(source, &format::render(basis))?;
        if parsed.covered_elements() != zs {
            return Err(invalid(
                source,
                format!(
                    "bound basis covers Z={:?} but the set holds potentials for Z={zs:?}; \
                     every basis element needs its potential and every potential its orbitals",
                    parsed.covered_elements()
                ),
            ));
        }
        Ok(())
    }

    fn check_models(source: &str, models: &[SemilocalEcp]) -> Result<Vec<u32>> {
        if models.is_empty() || models.len() > MAX_SET_ELEMENTS {
            return Err(invalid(source, "a set holds 1..=118 element blocks"));
        }
        let zs: Vec<u32> = models.iter().map(|m| m.local().atomic_number()).collect();
        if zs.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid(
                source,
                "element blocks must be unique and in strictly ascending Z",
            ));
        }
        Ok(zs)
    }

    impl EcpSet {
        /// Construct a set and bind it to a verified basis file covering exactly
        /// its elements. Records identity only, not physical suitability.
        ///
        /// # Errors
        /// Refuses empty, unordered or duplicate element lists, invalid metadata,
        /// corrupt or malformed basis files and any element mismatch with the basis.
        pub fn new(
            name: String,
            provenance: Provenance,
            models: Vec<SemilocalEcp>,
            basis: &BasisFile,
        ) -> Result<Self> {
            let zs = check_models("ECP set construction", &models)?;
            checked_basis("ECP set basis binding", basis, &zs)?;
            let set = Self {
                name,
                provenance,
                basis_name: basis.name.clone(),
                basis_hash: basis.stamp()?,
                models,
            };
            validate_metadata(
                "ECP set construction",
                &set.name,
                &set.provenance,
                &set.basis_name,
                &set.basis_hash,
            )?;
            Ok(set)
        }

        /// Set label, part of its content identity.
        #[must_use]
        pub fn name(&self) -> &str {
            &self.name
        }
        /// Hashed attribution supplied by the author.
        #[must_use]
        pub fn provenance(&self) -> &Provenance {
            &self.provenance
        }
        /// Exact bound basis label.
        #[must_use]
        pub fn basis_name(&self) -> &str {
            &self.basis_name
        }
        /// Content hash of the entire bound basis file.
        #[must_use]
        pub fn basis_hash(&self) -> &str {
            &self.basis_hash
        }
        /// Every complete model, in ascending physical Z.
        #[must_use]
        pub fn models(&self) -> &[SemilocalEcp] {
            &self.models
        }
        /// The complete model for physical atomic number `z`, if the set has one.
        #[must_use]
        pub fn model(&self, z: u32) -> Option<&SemilocalEcp> {
            self.models.iter().find(|m| m.local().atomic_number() == z)
        }
        /// Elements with a potential, ascending.
        #[must_use]
        pub fn covered_elements(&self) -> Vec<u32> {
            self.models
                .iter()
                .map(|m| m.local().atomic_number())
                .collect()
        }

        /// Verify exact basis identity and exact element coverage, NOT suitability.
        ///
        /// # Errors
        /// Refuses malformed/corrupt or differently hashed basis data, and a basis
        /// whose elements are not exactly the set's.
        pub fn verify_basis(&self, source: &str, basis: &BasisFile) -> Result<()> {
            checked_basis(source, basis, &self.covered_elements())?;
            if self.basis_name != basis.name || self.basis_hash != basis.stamp()? {
                return Err(invalid(
                    source,
                    "basis identity does not match the ECP set binding",
                ));
            }
            Ok(())
        }

        /// Canonical hash of metadata, conventions, binding and every model.
        ///
        /// # Errors
        /// Propagates canonical serialization errors.
        pub fn stamp(&self) -> Result<String> {
            let hashed = HashedSet {
                format: SET_FORMAT_VERSION,
                name: &self.name,
                provenance: &self.provenance,
                basis_name: &self.basis_name,
                basis_hash: &self.basis_hash,
                conventions: CONVENTIONS,
                elements: self
                    .models
                    .iter()
                    .map(|m| {
                        (
                            m.local().atomic_number(),
                            m.local().core_electrons(),
                            rows(m.local().terms()),
                            m.channels()
                                .iter()
                                .map(|c| (c.l(), rows(c.corrections())))
                                .collect(),
                        )
                    })
                    .collect(),
            };
            Ok(format!(
                "{}{}",
                format::HASH_PREFIX,
                content_hash(&hashed, SET_HASH_SCHEMA)?.to_hex()
            ))
        }

        /// Canonical round-tripping text with a computed content stamp.
        ///
        /// # Errors
        /// Propagates canonical serialization errors.
        pub fn render(&self) -> Result<String> {
            let mut out = String::new();
            for (key, value) in [
                ("format", SET_FORMAT_VERSION),
                ("name", &self.name),
                ("upstream", &self.provenance.upstream),
                ("upstream_version", &self.provenance.upstream_version),
                ("citation", &self.provenance.citation),
                ("license", &self.provenance.license),
                ("basis_name", &self.basis_name),
                ("basis_hash", &self.basis_hash),
            ]
            .into_iter()
            .chain(CONVENTIONS)
            {
                let _ = writeln!(out, "{key} {value}");
            }
            let _ = writeln!(out, "content_hash {}", self.stamp()?);
            for model in &self.models {
                let _ = writeln!(
                    out,
                    "\nelement {} {}\nlocal {}",
                    model.local().atomic_number(),
                    model.local().core_electrons(),
                    model.local().terms().len()
                );
                write_rows(&mut out, model.local().terms());
                for channel in model.channels() {
                    let _ = writeln!(
                        out,
                        "channel {} {}",
                        channel.l(),
                        channel.corrections().len()
                    );
                    write_rows(&mut out, channel.corrections());
                }
                out.push_str("end\n");
            }
            Ok(out)
        }
    }

    /// Parse and verify a multi-element `.qecp` set. No unchecked mode; the
    /// basis binding is checked separately by [`EcpSet::verify_basis`].
    ///
    /// # Errors
    /// `UNSUPPORTED` for unknown versions or conventions (including a
    /// single-element file); `INVALID_INPUT` for oversized, malformed,
    /// truncated, unordered, duplicate or hash-mismatched input.
    pub fn load_set_str(source: &str, text: &str) -> Result<EcpSet> {
        if text.len() > MAX_SET_BYTES {
            return Err(invalid(source, "ECP set exceeds 256 KiB"));
        }
        let mut input = Input {
            source,
            lines: text.lines().enumerate(),
            last: 0,
        };
        let (header, mut element): (BTreeMap<&str, &str>, &str) =
            read_header(&mut input, SET_FORMAT_VERSION)?;
        let mut models = Vec::new();
        loop {
            if models.len() == MAX_SET_ELEMENTS {
                return Err(input.error("more than 118 element blocks"));
            }
            models.push(read_model(&mut input, element)?);
            match input.remaining() {
                None => break,
                Some(line) => element = line,
            }
        }
        check_models(source, &models).map_err(|e| input.error(e))?;
        let set = EcpSet {
            name: header["name"].into(),
            provenance: header_provenance(&header),
            basis_name: header["basis_name"].into(),
            basis_hash: header["basis_hash"].into(),
            models,
        };
        validate_metadata(
            source,
            &set.name,
            &set.provenance,
            &set.basis_name,
            &set.basis_hash,
        )?;
        if set.stamp()? != header["content_hash"] {
            return Err(invalid(
                source,
                "ECP set content hash mismatch; data or provenance changed",
            ));
        }
        Ok(set)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::ecp::{LocalEcp, ProjectorChannel};
        use crate::format::{ElementBlock, Harmonic, ShellSpec};
        use qemicore_common::QError;

        fn basis(zs: &[(u32, &str)]) -> BasisFile {
            let mut basis = BasisFile {
                name: "synthetic-valence".into(),
                harmonic: Harmonic::Spherical,
                provenance: format::Provenance {
                    upstream: "Qemicore synthetic tests".into(),
                    upstream_version: "1".into(),
                    citation: "not a physical basis".into(),
                    recorded_hash: String::new(),
                },
                elements: zs
                    .iter()
                    .map(|&(z, symbol)| ElementBlock {
                        symbol: symbol.into(),
                        z,
                        shells: vec![ShellSpec {
                            l: 0,
                            exponents: vec![0.6],
                            coefficients: vec![1.0],
                        }],
                    })
                    .collect(),
            };
            basis.provenance.recorded_hash = basis.stamp().unwrap();
            basis
        }

        fn provenance() -> Provenance {
            Provenance {
                upstream: "Qemicore synthetic tests".into(),
                upstream_version: "1".into(),
                citation: "synthetic set # no physical accuracy claim".into(),
                license: "MIT OR Apache-2.0".into(),
            }
        }

        fn model(z: u32, core: u32, scale: f64) -> SemilocalEcp {
            let term = |a: f64, c: f64| GaussianTerm::new(0, a, c * scale).unwrap();
            SemilocalEcp::new(
                LocalEcp::new(z, core, vec![term(1.0, 0.0)]).unwrap(),
                vec![
                    ProjectorChannel::new(0, vec![term(2.5, 30.0), term(1.1, -2.0)]).unwrap(),
                    ProjectorChannel::new(1, vec![term(1.9, 12.0)]).unwrap(),
                    ProjectorChannel::new(2, vec![term(1.4, 5.0)]).unwrap(),
                ],
            )
            .unwrap()
        }

        fn pair() -> (EcpSet, BasisFile) {
            let basis = basis(&[(10, "Ne"), (12, "Mg")]);
            let set = EcpSet::new(
                "synthetic set".into(),
                provenance(),
                vec![model(10, 2, 1.0), model(12, 10, 2.0)],
                &basis,
            )
            .unwrap();
            (set, basis)
        }

        fn refused(text: &str) {
            let error = load_set_str("set.qecp", text).unwrap_err();
            assert!(
                matches!(
                    error,
                    QError::InvalidInput { .. } | QError::Unsupported { .. }
                ),
                "{error}"
            );
            assert!(error.to_string().contains("set.qecp"), "{error}");
        }

        #[test]
        fn a_set_round_trips_every_element_bitwise_and_binds_its_basis() {
            let (set, basis) = pair();
            let text = set.render().unwrap();
            let parsed = load_set_str("set.qecp", &text).unwrap();
            assert_eq!(parsed, set);
            assert_eq!(parsed.render().unwrap(), text);
            assert_eq!(parsed.covered_elements(), [10, 12]);
            assert_eq!(parsed.model(12).unwrap().local().core_electrons(), 10);
            assert!(parsed.model(11).is_none());
            parsed.verify_basis("synthetic.qbas", &basis).unwrap();
            for (got, want) in parsed.models().iter().zip(set.models()) {
                assert_eq!(got, want);
            }
            // Comments, CRLF and blank lines do not change identity.
            let noisy = format!("# comment\r\n{}", text.replace('\n', "\r\n\r\n"));
            assert_eq!(load_set_str("set.qecp", &noisy).unwrap(), set);
        }

        #[test]
        fn tampering_reordering_and_dialects_are_refused() {
            let (set, _) = pair();
            let text = set.render().unwrap();
            for (from, to) in [
                ("name synthetic set", "name relabelled"),
                ("element 12 10", "element 12 8"),
                ("element 12 10", "element 11 10"),
                ("0 2.5 60", "0 2.5 61"),
                ("channel 2 1", "channel 3 1"),
                ("local 1", "local 2"),
            ] {
                assert!(text.contains(from), "missing test target {from}");
                refused(&text.replacen(from, to, 1));
            }
            // Blocks out of order, duplicated, or truncated.
            let (head, body) = text.split_once("\nelement 10").unwrap();
            let (ne, mg) = body.split_once("\nelement 12").unwrap();
            refused(&format!("{head}\nelement 12{mg}\nelement 10{ne}"));
            refused(&format!("{head}\nelement 10{ne}\nelement 10{ne}"));
            refused(text.trim_end().trim_end_matches("end"));
            refused(&format!("{text}garbage\n"));
            // A single-element file is a different format, refused by version.
            let error = load_set_str(
                "set.qecp",
                &text.replace(SET_FORMAT_VERSION, super::super::FORMAT_VERSION),
            )
            .unwrap_err();
            assert_eq!(error.code(), "UNSUPPORTED");
            assert_eq!(
                super::super::load_str("x.qecp", &text).unwrap_err().code(),
                "UNSUPPORTED"
            );
            refused(&"#".repeat(MAX_SET_BYTES + 1));
        }

        #[test]
        fn the_binding_requires_exactly_the_bound_basis_elements() {
            let (set, basis) = pair();
            // A basis with an extra element (orbitals without a potential).
            let wider = self::basis(&[(10, "Ne"), (11, "Na"), (12, "Mg")]);
            assert!(set.verify_basis("wider.qbas", &wider).is_err());
            let error = EcpSet::new(
                "x".into(),
                provenance(),
                vec![model(10, 2, 1.0), model(12, 10, 2.0)],
                &wider,
            )
            .unwrap_err();
            assert!(error.to_string().contains("every basis element"), "{error}");
            // A basis missing one (a potential without orbitals).
            let narrower = self::basis(&[(10, "Ne")]);
            assert!(set.verify_basis("narrow.qbas", &narrower).is_err());
            // Relabelled or restamped basis data.
            let mut other = basis.clone();
            other.provenance.citation = "different".into();
            other.provenance.recorded_hash = other.stamp().unwrap();
            assert!(set.verify_basis("other.qbas", &other).is_err());
            // Order and uniqueness are enforced at construction too.
            for models in [
                vec![model(12, 10, 2.0), model(10, 2, 1.0)],
                vec![model(10, 2, 1.0), model(10, 2, 1.0)],
                vec![],
            ] {
                assert!(EcpSet::new("x".into(), provenance(), models, &basis).is_err());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{ElementBlock, Harmonic, ShellSpec};

    fn basis() -> BasisFile {
        let mut basis = BasisFile {
            name: "synthetic-Ne".into(),
            harmonic: Harmonic::Spherical,
            provenance: format::Provenance {
                upstream: "Qemicore synthetic tests".into(),
                upstream_version: "1".into(),
                citation: "not a physical basis".into(),
                recorded_hash: String::new(),
            },
            elements: vec![ElementBlock {
                symbol: "Ne".into(),
                z: 10,
                shells: vec![ShellSpec {
                    l: 0,
                    exponents: vec![0.6],
                    coefficients: vec![1.0],
                }],
            }],
        };
        basis.provenance.recorded_hash = basis.stamp().unwrap();
        basis
    }

    fn provenance() -> Provenance {
        Provenance {
            upstream: "Qemicore synthetic tests".into(),
            upstream_version: "1".into(),
            citation: "synthetic model # no physical accuracy claim".into(),
            license: "MIT OR Apache-2.0".into(),
        }
    }

    fn model() -> SemilocalEcp {
        let terms: Vec<_> = [-2, -1, 0, 2]
            .iter()
            .map(|&power| GaussianTerm::new(power, 0.6, -0.3 + f64::from(power)).unwrap())
            .collect();
        SemilocalEcp::new(
            LocalEcp::new(10, 2, terms.clone()).unwrap(),
            vec![
                ProjectorChannel::new(2, terms).unwrap(),
                ProjectorChannel::new(0, vec![]).unwrap(),
            ],
        )
        .unwrap()
    }

    fn file() -> EcpFile {
        EcpFile::new("synthetic ECP".into(), provenance(), model(), &basis()).unwrap()
    }

    fn refused(text: &str) {
        let error = load_str("test.qecp", text).unwrap_err();
        assert!(
            matches!(
                error,
                QError::InvalidInput { .. } | QError::Unsupported { .. }
            ),
            "{error}"
        );
        assert!(error.to_string().contains("test.qecp"), "{error}");
    }

    #[test]
    fn round_trip_preserves_every_term_and_provenance() {
        let file = file();
        let text = file.render().unwrap();
        let parsed = load_str("test.qecp", &text).unwrap();
        assert_eq!(parsed, file);
        assert_eq!(parsed.render().unwrap(), text);
        assert_eq!(parsed.name(), "synthetic ECP");
        assert_eq!(parsed.provenance(), &provenance());
        assert_eq!(parsed.basis_name(), "synthetic-Ne");
        assert_eq!(parsed.basis_hash(), basis().stamp().unwrap());
        parsed.verify_basis("synthetic.qbas", &basis()).unwrap();
        assert_eq!(parsed.model().local().core_electrons(), 2);
        assert_eq!(parsed.model().local().effective_charge(), 8);
        for (got, want) in parsed
            .model()
            .local()
            .terms()
            .iter()
            .zip(model().local().terms())
        {
            assert_eq!(got.power(), want.power());
            assert_eq!(got.exponent().to_bits(), want.exponent().to_bits());
            assert_eq!(got.coefficient().to_bits(), want.coefficient().to_bits());
        }
        // Pin the first format's hash projection: intentional changes require
        // reviewing HASH_SCHEMA, not silently restamping existing documents.
        assert_eq!(
            file.stamp().unwrap(),
            "blake3:1bda0eff257e316531fd411c731b5efdbd09baf271df8ff5575f35e46abf5b06"
        );
    }

    #[test]
    fn comments_crlf_spacing_and_header_order_do_not_change_identity() {
        let original = file();
        let text = original.render().unwrap();
        let (header, body) = text.split_once("\n\n").unwrap();
        let mut lines: Vec<_> = header.lines().collect();
        lines.reverse();
        let text = format!(
            "# ignored comment\r\n{}\r\n\r\n{}\r\n# trailing comment\r\n",
            lines.join("\r\n"),
            body.replace('\n', "\r\n")
        );
        let text = text
            .replace("element 10 2", "  element\t10  2")
            .replace("local 4", "\tlocal  4");
        assert_eq!(load_str("test.qecp", &text).unwrap(), original);
    }

    #[test]
    fn tampering_with_any_hashed_identity_is_detected() {
        let original = file().render().unwrap();
        for (from, to) in [
            ("name synthetic ECP", "name relabelled"),
            ("upstream Qemicore synthetic tests", "upstream someone else"),
            ("upstream_version 1", "upstream_version 2"),
            ("citation synthetic model", "citation real model"),
            ("license MIT OR Apache-2.0", "license different"),
            ("basis_name synthetic-Ne", "basis_name other"),
            ("element 10 2", "element 10 4"),
            ("element 10 2", "element 12 2"),
            ("-2 0.6 -2.3", "-2 0.7 -2.3"),
            ("-2 0.6 -2.3", "-2 0.6 -2.4"),
            ("channel 2 4", "channel 1 4"),
        ] {
            assert!(original.contains(from), "missing test target {from}");
            refused(&original.replacen(from, to, 1));
        }
        let altered = original.replace(file().basis_hash(), &format!("blake3:{}", "0".repeat(64)));
        refused(&altered);
        let altered = original.replace(
            &file().stamp().unwrap(),
            &format!("blake3:{}", "0".repeat(64)),
        );
        refused(&altered);
    }

    #[test]
    fn version_units_power_channel_and_validation_conventions_are_explicit() {
        let text = file().render().unwrap();
        for (from, to) in [
            (FORMAT_VERSION, "qemicore-ecp/9.0"),
            ("units atomic", "units angstrom"),
            ("radial_power actual", "radial_power shifted-n-minus-two"),
            ("channels delta-from-local", "channels absolute"),
            ("validation unvalidated-model", "validation certified"),
        ] {
            let error = load_str("test.qecp", &text.replace(from, to)).unwrap_err();
            assert_eq!(error.code(), "UNSUPPORTED");
        }
    }

    #[test]
    fn missing_duplicate_unknown_headers_and_hash_dialects_are_refused() {
        let text = file().render().unwrap();
        for key in HEADERS {
            let header = text
                .lines()
                .find(|l| l.starts_with(&format!("{key} ")))
                .unwrap();
            refused(&text.replace(&format!("{header}\n"), ""));
            refused(&format!("{header}\n{text}"));
        }
        for prefix in ["spin_orbit true\n", "basis_alias synthetic-Ne\n", "name \n"] {
            refused(&format!("{prefix}{text}"));
        }
        for hash in [
            "sha256:123",
            "blake3:123",
            &format!("blake3:{}", "A".repeat(64)),
        ] {
            refused(&text.replace(file().basis_hash(), hash));
        }
    }

    #[test]
    fn malformed_truncated_duplicate_or_unsupported_body_never_drops_terms() {
        let text = file().render().unwrap();
        for (from, to) in [
            ("local 4", "local 3"),
            ("local 4", "local 5"),
            ("local 4", "local 4294967295"),
            ("local 4", "local -1"),
            ("local 4", "channel 0 4"),
            ("element 10 2", "element Ne 10 2"),
            ("element 10 2", "element 10 3"),
            ("element 10 2", "element 10 10"),
            ("element 10 2", "element 119 2"),
            ("channel 2 4", "channel 0 4"),
            ("channel 2 4", "channel 3 4"),
            ("channel 2 4", "local 4"),
            ("channel 2 4", "spin_orbit 2 4"),
            ("-2 0.6 -2.3", "-3 0.6 -2.3"),
            ("-2 0.6 -2.3", "1 0.6 -2.3"),
            ("-2 0.6 -2.3", "-2 nan -2.3"),
            ("-2 0.6 -2.3", "-2 0.6 inf"),
            ("-2 0.6 -2.3", "-2 -0.6 -2.3"),
            ("-2 0.6 -2.3", "-2 0.0 -2.3"),
            ("-2 0.6 -2.3", "-2 6D-1 -2.3"),
            ("-2 0.6 -2.3", "-2 0.6 -2.3 extra"),
            ("end\n", ""),
            ("end\n", "end extra\n"),
        ] {
            refused(&text.replacen(from, to, 1));
        }
        for extra in ["end\n", "0 0.6 0.2\n", "channel 1 0\n", "element 10 2\n"] {
            refused(&format!("{text}{extra}"));
        }
        let error = load_str("test.qecp", &text.replace("local 4", "local -1")).unwrap_err();
        assert!(error.to_string().contains("line "));
    }

    #[test]
    fn basis_binding_rejects_relabelled_changed_uncovered_and_restamped_malformed_data() {
        let file = file();
        for change in 0..5 {
            let mut basis = basis();
            match change {
                0 => basis.name = "other".into(),
                1 => basis.harmonic = Harmonic::Cartesian,
                2 => basis.provenance.citation = "different".into(),
                3 => basis.elements[0].shells[0].exponents[0] = 0.7,
                _ => basis.elements.clear(),
            }
            basis.provenance.recorded_hash = basis.stamp().unwrap();
            assert!(file.verify_basis("test.qbas", &basis).is_err());
        }
        let mut corrupt = basis();
        corrupt.elements[0].shells[0].coefficients[0] = 0.5;
        assert!(file.verify_basis("test.qbas", &corrupt).is_err());
        assert!(EcpFile::new("test".into(), provenance(), model(), &corrupt).is_err());
        for change in 0..3 {
            let mut malformed = basis();
            match change {
                0 => malformed.elements.push(malformed.elements[0].clone()),
                1 => malformed.elements[0].shells[0].exponents[0] = -0.6,
                _ => malformed.elements[0].shells[0].coefficients.clear(),
            }
            malformed.provenance.recorded_hash = malformed.stamp().unwrap();
            assert!(EcpFile::new("test".into(), provenance(), model(), &malformed).is_err());
        }
        let uncovered = SemilocalEcp::new(LocalEcp::new(12, 2, vec![]).unwrap(), vec![]).unwrap();
        assert!(EcpFile::new("test".into(), provenance(), uncovered, &basis()).is_err());
    }

    #[test]
    fn metadata_injection_and_oversized_input_are_refused() {
        for bad in [
            "",
            " ",
            " bad",
            "bad ",
            "bad\nunits other",
            "bad\rname other",
            "bad\0value",
            &"x".repeat(1025),
        ] {
            assert!(EcpFile::new(bad.into(), provenance(), model(), &basis()).is_err());
            let mut provenance = provenance();
            provenance.license = bad.into();
            assert!(EcpFile::new("test".into(), provenance, model(), &basis()).is_err());
        }
        refused(&"#".repeat(MAX_FILE_BYTES + 1));
        refused("");
    }

    #[test]
    fn channel_order_is_canonical_but_radial_order_changes_identity() {
        let original = file();
        let text = original.render().unwrap();
        let reordered = text
            .replace("channel 0 0\n", "")
            .replace("end\n", "channel 0 0\nend\n");
        assert_eq!(load_str("test.qecp", &reordered).unwrap(), original);
        let local = original.model().local();
        let mut terms = local.terms().to_vec();
        terms.reverse();
        let model = SemilocalEcp::new(
            LocalEcp::new(10, 2, terms).unwrap(),
            original.model().channels().to_vec(),
        )
        .unwrap();
        let reordered =
            EcpFile::new(original.name().into(), provenance(), model, &basis()).unwrap();
        assert_ne!(reordered.stamp().unwrap(), original.stamp().unwrap());
    }

    #[test]
    fn empty_channels_and_signed_zero_round_trip_without_normalizing_amplitudes() {
        let make = |coefficient| {
            let model = SemilocalEcp::new(
                LocalEcp::new(
                    10,
                    0,
                    vec![GaussianTerm::new(-2, 0.6, coefficient).unwrap()],
                )
                .unwrap(),
                vec![],
            )
            .unwrap();
            EcpFile::new("zero model".into(), provenance(), model, &basis()).unwrap()
        };
        let negative = make(-0.0);
        let parsed = load_str("test.qecp", &negative.render().unwrap()).unwrap();
        assert!(parsed.model().channels().is_empty());
        assert_eq!(
            parsed.model().local().terms()[0].coefficient().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(negative.stamp().unwrap(), make(0.0).stamp().unwrap());
    }

    #[test]
    fn maximal_models_and_extreme_finite_floats_fit_and_round_trip_bitwise() {
        let terms: Vec<_> = (0..16)
            .map(|i| {
                GaussianTerm::new(
                    [-2, -1, 0, 2][i % 4],
                    if i % 2 == 0 {
                        f64::from_bits(1)
                    } else {
                        f64::MAX
                    },
                    if i % 2 == 0 {
                        -f64::MAX
                    } else {
                        f64::from_bits(1)
                    },
                )
                .unwrap()
            })
            .collect();
        let model = SemilocalEcp::new(
            LocalEcp::new(10, 2, terms.clone()).unwrap(),
            (0..=2)
                .map(|l| ProjectorChannel::new(l, terms.clone()).unwrap())
                .collect(),
        )
        .unwrap();
        let full = "x".repeat(MAX_VALUE_BYTES);
        let mut basis = basis();
        basis.name.clone_from(&full);
        basis.provenance.recorded_hash = basis.stamp().unwrap();
        let file = EcpFile::new(
            full.clone(),
            Provenance {
                upstream: full.clone(),
                upstream_version: full.clone(),
                citation: full.clone(),
                license: full,
            },
            model,
            &basis,
        )
        .unwrap();
        let text = file.render().unwrap();
        assert!(text.len() <= MAX_FILE_BYTES);
        let restored = load_str("maximal.qecp", &text).unwrap();
        assert_eq!(restored, file);
        for (got, want) in restored.model().local().terms().iter().zip(terms) {
            assert_eq!(got.exponent().to_bits(), want.exponent().to_bits());
            assert_eq!(got.coefficient().to_bits(), want.coefficient().to_bits());
        }
    }
}
