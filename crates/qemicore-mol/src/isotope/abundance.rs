//! Source-preserving lookup of 38 NUBASE2020 H–Ar abundance entries.
//!
//! Values are raw percentages, not normalized probabilities or a universal
//! natural-material composition. No isotope-mixture spectrum, uncertainty
//! propagation, nuclear-spin weight or legacy mass change is implied.
//! The licensed data, attribution and full terms are embedded without runtime
//! files, network access or external chemistry software.

use qemicore_common::{QError, Result};

mod parse;
#[cfg(test)]
mod tests;

/// Versioned source selection; distinct from the named-mass dataset.
pub const DATASET: &str = "nubase2020-h-ar-abundances/1";
/// Number of selected ground-state abundance entries.
pub const ENTRY_COUNT: usize = 38;
/// Full source, attribution, adaptation and interpretation notice.
pub const NOTICE: &str = include_str!("../../../../data/isotopes/ABUNDANCES.md");
/// Complete CC BY 3.0 terms, independent of the implementation license.
pub const LICENSE: &str = super::LICENSE;
/// Source/artifact checksums and extraction metadata.
pub const MANIFEST: &str = include_str!("../../../../data/isotopes/abundance-manifest.json");
const DATA: &str = include_str!("../../../../data/isotopes/nubase2020-h-ar-abundances.csv");

/// One unnormalized source abundance and its optional marginal uncertainty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Abundance {
    /// Atomic number Z.
    pub atomic_number: u32,
    /// Canonical element symbol.
    pub symbol: &'static str,
    /// Ground-state isotope mass number A.
    pub mass_number: u16,
    /// Printed central abundance in percent, not a probability fraction.
    pub percent: f64,
    /// Printed uncertainty converted from last-digit notation to percent.
    /// Absence is not zero; correlations/variability are not propagated.
    pub uncertainty_percent: Option<f64>,
    /// Printed page suffix of 030001, not a PDF viewer's page index.
    pub source_page: u8,
}

/// Validate and return the complete selected table in increasing `(Z,A)` order.
///
/// Uses fixed stack storage. No source values are normalized, updated or
/// inferred. Element totals need not equal 100 exactly.
///
/// # Errors
/// Returns [`QError::Internal`] for an inconsistent bundled artifact, without
/// returning a partial table or substituting defaults.
pub fn entries() -> Result<[Abundance; ENTRY_COUNT]> {
    parse::entries(DATA)
}

/// Look up one selected source abundance without zero/default fallback.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for unlisted `(Z,A)` and propagates artifact
/// validation errors. A listed isotope mass need not have a listed abundance.
pub fn lookup(atomic_number: u32, mass_number: u16) -> Result<Abundance> {
    super::refuse_beyond_argon(atomic_number, "isotope.abundance")?;
    entries()?
        .into_iter()
        .find(|a| (a.atomic_number, a.mass_number) == (atomic_number, mass_number))
        .ok_or_else(|| QError::InvalidInput {
            field: "isotope.abundance".into(),
            message: format!("unlisted abundance Z={atomic_number}, A={mass_number} in {DATASET}"),
        })
}
