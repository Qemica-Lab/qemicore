//! Offline norm-conserving pseudopotential data, not a periodic electronic engine.
//!
//! `.qpp` retains every supported UPF array and its original attributes. Only
//! `PP_LOCAL` and `PP_DIJ` samples are divided by two (Rydberg to Hartree).
//! Projectors retain UPF's **r beta** samples and normalization gauge: the
//! nonlocal operator is beta D beta, not a separately normalized projector.
//! `PP_NLCC` is a three-dimensional core density; `PP_RHOATOM` is 4 pi r² rho.
//! `PP_CHI.*` contains r chi. Radii and radial integration factors are in Bohr.
//! Original attributes (including energy attributes) remain in **UPF units**.
//!
//! Integrity hashes detect changes, not authenticity or physical accuracy.
//! Published upstream validation belongs to provenance, never a job error bound.

mod format;
pub mod library;
#[cfg(test)]
mod tests;
pub mod upf;

pub use format::{Array, Document, Loaded, Payload, Provenance, SCHEMA, Validation};

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

/// Maximum uncompressed source or native document size (32 MiB).
pub const MAX_BYTES: usize = 32 * 1024 * 1024;

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "pseudo".into(),
        message: message.into(),
    }
}

fn admit(ctx: &Ctx, bytes: usize) -> Result<Reservation<'_>> {
    ctx.check_cancelled()?;
    if bytes > MAX_BYTES {
        return Err(invalid("pseudopotential exceeds the 32 MiB input limit"));
    }
    // Covers parsed arrays, bounded XML nodes, strings, canonical hash tree,
    // and a round-trip serialization. Retained until Loaded is dropped.
    let charge = (bytes as u64 * 64 + 4096).max(1_048_576);
    Reservation::new(ctx, charge)
}

/// BLAKE3 of the exact uncompressed UPF bytes (not the canonical native hash).
///
/// # Errors
/// Returns an input-limit or cancellation error.
pub fn source_hash(ctx: &Ctx, text: &str) -> Result<String> {
    ctx.check_cancelled()?;
    if text.len() > MAX_BYTES {
        return Err(invalid("source exceeds the input limit"));
    }
    let mut hash = blake3::Hasher::new();
    for chunk in text.as_bytes().chunks(65_536) {
        ctx.check_cancelled()?;
        hash.update(chunk);
    }
    Ok(hash.finalize().to_hex().to_string())
}
