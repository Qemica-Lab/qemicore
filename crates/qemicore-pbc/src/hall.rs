//! Embedded, integrity-checked ordinary Hall reference catalogue.
//!
//! All 530 settings are decoded and checked using native integer arithmetic.
//! This is reference lookup, not assignment of a space group to a crystal.
//! The catalogue contains no Wyckoff positions, magnetic groups or layer groups.
//! No file access, external symmetry engine, subprocess or download is used.

pub mod crystal;
pub mod fit;
pub mod matching;
mod parse;
#[cfg(test)]
mod tests;

use crate::{conventional::Centering, crystal::admit, lattice::invalid, symmetry::Operation};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

/// Native catalogue format and validation convention.
pub const METHOD: &str = "native-hall-reference/1";
/// Immutable source revision; the Hall indices belong to this source catalogue.
pub const SOURCE_COMMIT: &str = "12355c77fb7c505a55f52cae36341d73b781a065";
/// BLAKE3 of the exact LF-terminated embedded table, including its header.
pub const DATA_BLAKE3: &str = "c20fc6c8c38ef5fce3715d9ae97271298eae35d209db73f4b3593e56dadc5341";
/// Full retained source license, also available without a filesystem.
pub const LICENSE: &str = include_str!("../../../data/symmetry/LICENSE.spglib");
/// Source, extraction, licensing and checksum manifest, embedded at build time.
pub const MANIFEST: &str = include_str!("../../../data/symmetry/manifest.json");
const DATA: &str = include_str!("../../../data/symmetry/hall-v1.tsv");
const LICENSE_BLAKE3: &str = "48c3baea6e14029aca49639b9cad7487b9ca9005f85d9cbea93cb87e0fc67690";
const MANIFEST_BLAKE3: &str = "e10da0ae0f57c0b0e04b8f3c45b0340bb472b6ca9a9702fbfcad63b121bc1563";
const ENTRY_COUNT: usize = 530;
const OPERATION_COUNT: usize = 7_388;
const PRODUCT_COUNT: usize = 398_298;

/// Exact reference affine operation. Field assignment alone is not validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ExactOperation {
    /// Integer rotation acting on a fractional-coordinate column.
    pub rotation: [[i32; 3]; 3],
    /// Translation numerators over 12; loaded values lie in 0 through 11.
    pub translation_twelfths: [i32; 3],
}

impl ExactOperation {
    /// Convert the exact reference to the existing floating fractional type.
    /// This does not validate a lattice metric, crystal motif or supplied fields.
    pub fn fractional(self) -> Operation {
        Operation {
            rotation: self.rotation,
            translation: self.translation_twelfths.map(|x| f64::from(x) / 12.),
        }
    }
}

/// Source labels of a reference setting, not labels assigned to an input crystal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Metadata<'data> {
    /// Source-specific setting index, 1–530. Not the international group number.
    pub hall_index: u16,
    /// International space-group number, 1–230.
    pub international_number: u16,
    /// Hall symbol, with the source's double-quote convention restored.
    pub hall_symbol: &'data str,
    /// Source axis/origin/cell-choice label; empty when no choice label is given.
    pub choice: &'data str,
    /// Short international symbol, with source underscore notation preserved.
    pub international_short: &'data str,
    /// Full international symbol in this reference setting.
    pub international_full: &'data str,
    /// Translation centering derived from exact operations and checked against
    /// the Hall lattice symbol, not inferred from the upstream enum field.
    pub centering: Centering,
    /// Unmodified upstream enum field. In this source, B-centered settings use
    /// `PRIMITIVE` here; use `centering` for the actual translation centering.
    pub source_centering: &'data str,
    /// Source-specific geometric point-group index, 1–32.
    pub point_group_index: u8,
}

/// Immutable reference entry with exact operations in upstream order.
#[derive(Debug, PartialEq, Eq)]
pub struct Entry<'data> {
    metadata: Metadata<'data>,
    operations: Vec<ExactOperation>,
}

impl<'data> Entry<'data> {
    /// Reference labels. These describe the stored group, not a detected crystal.
    pub fn metadata(&self) -> Metadata<'data> {
        self.metadata
    }
    /// Exact complete affine group in source order, including centering copies.
    pub fn operations(&self) -> &[ExactOperation] {
        &self.operations
    }
}

/// Fully validated reference catalogue, with retained allocation admission.
/// Labels borrow embedded bytes; no global mutable cache hides allocations.
#[derive(Debug)]
pub struct Catalogue<'ctx> {
    entries: Vec<Entry<'static>>,
    _storage: Reservation<'ctx>,
}

impl Catalogue<'_> {
    /// Entries in ascending source Hall-index order, covering 1 through 530.
    pub fn entries(&self) -> &[Entry<'static>] {
        &self.entries
    }
    /// Look up one source-specific setting index in constant time.
    ///
    /// # Errors
    /// Refuses zero and indices beyond 530; never interprets an international
    /// number as a request for a preferred setting.
    pub fn entry(&self, hall_index: u16) -> Result<&Entry<'static>> {
        hall_index
            .checked_sub(1)
            .and_then(|i| self.entries.get(usize::from(i)))
            .ok_or_else(|| {
                invalid(
                    "hall.index",
                    "expected a Hall setting index from 1 through 530",
                )
            })
    }
    /// Number of exact ordered operation products checked by the loader.
    pub fn products_checked(&self) -> usize {
        PRODUCT_COUNT
    }
}

/// Load and validate all bundled ordinary settings without external resources.
///
/// Hashes the table, manifest and license before parsing. Validates all indices,
/// integer decoding, unimodularity, duplicates, identity, exact affine closure,
/// centering translations and coverage of all 230 international numbers.
/// The fixed reference has 7,388 operations and 398,298 ordered group products;
/// cancellation is checked during hashing, parsing and each product test.
///
/// The conservative retained reservation is 949,760 bytes. This is below the
/// shared 1 MiB tracking threshold and intentionally uncharged under that policy;
/// no large untracked allocation, global cache or dynamically sized input exists.
/// No source symbol, origin or setting is assigned to a supplied crystal here.
///
/// # Errors
/// Refuses modified embedded bytes, inconsistent labels/counts, malformed packed
/// operators or invalid groups. Propagates context admission and cancellation.
pub fn run(ctx: &Ctx) -> Result<Catalogue<'_>> {
    ctx.check_cancelled()?;
    verify_hash(ctx, DATA, DATA_BLAKE3)?;
    verify_hash(ctx, LICENSE, LICENSE_BLAKE3)?;
    verify_hash(ctx, MANIFEST, MANIFEST_BLAKE3)?;
    let storage = admit(ctx, OPERATION_COUNT, 128)?;
    let entries = parse::entries(&ctx.child("hall-reference"), DATA)?;
    ctx.check_cancelled()?;
    Ok(Catalogue {
        entries,
        _storage: storage,
    })
}

fn verify_hash(ctx: &Ctx, text: &str, expected: &str) -> Result<()> {
    let mut hash = blake3::Hasher::new();
    for chunk in text.as_bytes().chunks(16_384) {
        ctx.check_cancelled()?;
        hash.update(chunk);
    }
    if hash.finalize().to_hex().as_str() != expected {
        return Err(invalid(
            "hall.integrity",
            "embedded reference checksum mismatch",
        ));
    }
    Ok(())
}
