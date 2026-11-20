//! Opt-in lookup of 40 selected AME2020 neutral-atom masses (H–Ar).
//!
//! The reviewed CSV, attribution and CC BY 3.0 license are embedded; no runtime
//! file, subprocess or network access is needed. The data license is separate
//! from the Apache-2.0 implementation. See [`NOTICE`] and [`LICENSE`].
//!
//! This lookup does not change [`crate::element::mass`] or interpret topology
//! labels. Element identity and default masses reach radon, but the isotope
//! data stop at argon: a K-Rn nuclide is refused by name ("isotope data beyond
//! Ar not vendored"), never reported as merely unlisted and never inferred from
//! the default mass. Ordinary named-isotope jobs consume it through the workflow adapter;
//! separately sourced raw abundances are available in [`abundance`]. Reported
//! mass uncertainties are marginal source metadata, not independent errors or
//! certified bounds on molecular observables. Masses include atomic electrons;
//! they are not bare nuclear masses.

use qemicore_common::{QError, Result};

pub mod abundance;
pub mod mixture;
mod parse;
#[cfg(test)]
mod tests;

/// Versioned selection and printed-source precision convention.
pub const DATASET: &str = "ame2020-h-ar/1";
/// Number of explicitly selected nuclides, not all known H–Ar isotopes.
pub const ENTRY_COUNT: usize = 40;
/// Highest atomic number with vendored isotope data (argon). Element identity
/// reaches [`crate::element::MAX_Z`]; isotopes of K-Rn are refused by name,
/// here and on topology isotope labels.
pub const MAX_Z: u32 = 18;
/// Source attribution, reuse notice and dated adaptation details.
pub const NOTICE: &str = include_str!("../../../data/isotopes/README.md");
/// Complete retained CC BY 3.0 Unported legal text, including disclaimers.
pub const LICENSE: &str = include_str!("../../../data/isotopes/LICENSE-CC-BY-3.0.txt");
/// Source/extraction manifest and SHA-256 digests of the data and license.
pub const MANIFEST: &str = include_str!("../../../data/isotopes/manifest.json");
const DATA: &str = include_str!("../../../data/isotopes/ame2020-h-ar.csv");

/// Printed table in AME2020 II, Chinese Physics C 45 (2021) 030003.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceTable {
    /// Higher-precision selected masses (printed page 030003-2).
    A,
    /// Main atomic-mass table, at the precision printed in the publication.
    I,
}

/// One selected source record. Public fields describe data, not a validated job.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Isotope {
    /// Atomic number Z.
    pub atomic_number: u32,
    /// Canonical chemical symbol, e.g. `"Cl"`.
    pub symbol: &'static str,
    /// Integer mass number A; not an approximation used in place of the mass.
    pub mass_number: u16,
    /// Neutral-atom mass in unified atomic mass units, rounded once to f64.
    pub mass_u: f64,
    /// Source marginal mass uncertainty in u; correlations are not imported.
    pub uncertainty_u: f64,
    /// Table A takes precedence wherever the selected nuclide appears there.
    pub source_table: SourceTable,
    /// Printed page suffix: `2` denotes `030003-2`, not PDF viewer page 2.
    pub source_page: u8,
}

/// Load all selected records in increasing `(Z, A)` order.
///
/// Validates the embedded CSV before returning anything. Successful decoding
/// uses only fixed stack storage (40 records), with no heap allocation, global
/// cache or context-sized workspace. Original decimal strings stay in the CSV;
/// exact micro-u/u conversion is checked before parsing the u column as f64.
///
/// # Errors
/// Returns [`QError::Internal`] if the bundled artifact is inconsistent. Such
/// corruption is a build/data problem, never a reason to guess default masses.
pub fn entries() -> Result<[Isotope; ENTRY_COUNT]> {
    parse::entries(DATA)
}

/// Look up an explicitly selected `(Z, A)` pair without default fallback.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an unlisted pair and propagates embedded
/// artifact validation errors. A valid isotope absent from this bounded subset
/// is still unlisted; this API makes no stability or existence classification.
pub fn lookup(atomic_number: u32, mass_number: u16) -> Result<Isotope> {
    refuse_beyond_argon(atomic_number, "isotope")?;
    entries()?
        .into_iter()
        .find(|entry| (entry.atomic_number, entry.mass_number) == (atomic_number, mass_number))
        .ok_or_else(|| {
            invalid(format!(
                "unlisted isotope Z={atomic_number}, A={mass_number} in {DATASET}"
            ))
        })
}

/// Look up a canonical `Symbol-A` label such as `"H-2"` or `"C-13"`.
///
/// Spelling is deliberately exact: no whitespace, leading zeros, aliases
/// (`D`, `T`), charge suffixes or implicit element/mass-number inference.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for malformed or unlisted labels, and
/// propagates embedded artifact errors. A molecular caller must separately
/// check that the returned element matches the intended atom.
pub fn named(label: &str) -> Result<Isotope> {
    let bad_label = || {
        invalid(format!(
            "expected a listed canonical Symbol-A isotope, got {label:?}"
        ))
    };
    let (symbol, number) = label.split_once('-').ok_or_else(bad_label)?;
    if number.is_empty() || number.starts_with('0') || !number.bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad_label());
    }
    // Compare canonical symbols directly instead of normalizing/allocating a
    // string or accepting element::atomic_number's wider spelling convention.
    let z = (1..=crate::element::MAX_Z)
        .find(|&z| crate::element::symbol(z).ok() == Some(symbol))
        .ok_or_else(bad_label)?;
    refuse_beyond_argon(z, "isotope")?;
    let a = number.parse().map_err(|_| bad_label())?;
    lookup(z, a)
}

/// Refuse a recognized K-Rn element by name. The element table reaches
/// radon; the vendored AME2020/NUBASE2020 selections stop at argon.
pub(crate) fn refuse_beyond_argon(atomic_number: u32, field: &str) -> Result<()> {
    if atomic_number > MAX_Z && atomic_number <= crate::element::MAX_Z {
        return Err(QError::InvalidInput {
            field: field.into(),
            message: format!(
                "{} (Z = {atomic_number}): isotope data beyond Ar not vendored",
                crate::element::symbol(atomic_number).unwrap_or("?")
            ),
        });
    }
    Ok(())
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "isotope".into(),
        message,
    }
}
