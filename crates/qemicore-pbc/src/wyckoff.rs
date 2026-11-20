//! Embedded ordinary Wyckoff reference positions, not crystal-site assignment.
//!
//! Data is derived from the explicitly BSD-3-Clause Spglib reference tables.
//! Coordinate maps may be singular: they are affine projectors, not symmetry
//! rotations. Every symbolic orbit is checked against the native Hall catalogue.

pub mod parameters;
mod parse;
pub mod site;
#[cfg(test)]
mod tests;

use crate::{crystal::admit, hall, lattice::invalid};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

/// Native reference format and validation convention.
pub const METHOD: &str = "native-wyckoff-reference/1";
/// Source revision shared with the separate Hall catalogue.
pub const SOURCE_COMMIT: &str = hall::SOURCE_COMMIT;
/// Exact LF-terminated reference table fingerprint.
pub const DATA_BLAKE3: &str = "5df0bb57b35085bd14525c81d7749ab6210729112c7d6dcfcd4d2744923a30e3";
/// Retained upstream redistribution conditions, available without a filesystem.
pub const LICENSE: &str = hall::LICENSE;
/// Pinned data provenance, licensing review and extraction evidence.
pub const MANIFEST: &str = include_str!("../../../data/symmetry/wyckoff-manifest.json");
const DATA: &str = include_str!("../../../data/symmetry/wyckoff-v1.tsv");
const LICENSE_BLAKE3: &str = "48c3baea6e14029aca49639b9cad7487b9ca9005f85d9cbea93cb87e0fc67690";
const MANIFEST_BLAKE3: &str = "5ff2800cd5d7b897277ab39682470000d31d3a6a53aacd06448d95f74eea004e";
const POSITION_COUNT: usize = 3_467;
const SETTING_COUNT: usize = 530;
const PRODUCT_COUNT: usize = 60_675;

/// Reference coordinate map `f = coefficients * parameters + translation/24`.
/// These labels apply only in the corresponding Hall reference basis/origin.
/// Public field assignment by itself does not perform reference validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position<'data> {
    /// Source-specific Hall setting index, not the international group number.
    pub hall_index: u16,
    /// Case-sensitive source letter: a through z, and uppercase A for index 26.
    pub letter: char,
    /// Generic orbit size in the reference cell, including centering copies.
    /// Special parameter values can reduce this orbit and need reclassification.
    pub multiplicity: u16,
    /// Source site-symmetry symbol; no inference from a supplied crystal.
    pub site_symmetry: &'data str,
    /// Integer coordinate projector; singular matrices are valid and required.
    pub coefficients: [[i32; 3]; 3],
    /// Translation numerators in 0 through 23.
    pub translation_twenty_fourths: [i32; 3],
    /// Exact projector rank, the number of free coordinate parameters.
    pub rank: u8,
}

/// Immutable complete reference with retained output/scratch admission.
#[derive(Debug)]
pub struct Catalogue<'ctx> {
    positions: Vec<Position<'static>>,
    offsets: [usize; SETTING_COUNT + 1],
    _storage: Reservation<'ctx>,
}

impl Catalogue<'_> {
    /// All positions in Hall-index and original general-to-special source order.
    pub fn positions(&self) -> &[Position<'static>] {
        &self.positions
    }
    /// Positions for exactly one Hall setting in constant time.
    ///
    /// # Errors
    /// Refuses indices outside 1 through 530; no preferred setting is inferred.
    pub fn setting(&self, hall_index: u16) -> Result<&[Position<'static>]> {
        if !(1..=530).contains(&hall_index) {
            return Err(invalid(
                "wyckoff.index",
                "expected a Hall index from 1 through 530",
            ));
        }
        let i = usize::from(hall_index - 1);
        Ok(&self.positions[self.offsets[i]..self.offsets[i + 1]])
    }
    /// Number of exact group-action products checked across all symbolic orbits.
    pub fn products_checked(&self) -> usize {
        PRODUCT_COUNT
    }
}

/// Load all 3,467 ordinary reference positions for the 530 native Hall settings.
///
/// Hashes embedded data, manifest and license. Checks source ordering, letters,
/// exact affine-projector idempotence, rank and each generic symbolic orbit's
/// size against the supplied validated Hall group. Dummy/layer/magnetic entries
/// are excluded. No filesystem, external process, network or global cache is used.
///
/// The retained conservative reservation is 936,704 bytes, below the shared
/// 1 MiB tracking threshold and intentionally uncharged under that policy.
/// Cancellation is checked during hashing, parsing and every orbit product;
/// progress is emitted once per reference position, including a final check.
///
/// This is reference lookup only. It does not identify a crystal's Hall setting,
/// solve free parameters, assign Wyckoff letters to sites or certify a physical
/// site symmetry. Orbit multiplicity is generic, not valid at all parameter values.
///
/// # Errors
/// Refuses modified embedded bytes, malformed indices/labels/projectors, wrong
/// generic orbit sizes, incomplete coverage, admission failure and cancellation.
pub fn run<'ctx>(ctx: &'ctx Ctx, hall: &hall::Catalogue<'_>) -> Result<Catalogue<'ctx>> {
    ctx.check_cancelled()?;
    for (text, hash) in [
        (DATA, DATA_BLAKE3),
        (LICENSE, LICENSE_BLAKE3),
        (MANIFEST, MANIFEST_BLAKE3),
    ] {
        verify_hash(ctx, text, hash)?;
    }
    let storage = admit(ctx, POSITION_COUNT + 192, 256)?;
    let (positions, offsets) = parse::positions(&ctx.child("wyckoff-reference"), hall, DATA)?;
    ctx.check_cancelled()?;
    Ok(Catalogue {
        positions,
        offsets,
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
            "wyckoff.integrity",
            "embedded reference checksum mismatch",
        ));
    }
    Ok(())
}
