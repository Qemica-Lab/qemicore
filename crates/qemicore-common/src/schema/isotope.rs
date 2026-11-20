//! Opt-in named-isotope inputs and additive mass-source provenance.
use serde::{Deserialize, Serialize};

pub mod spectrum;

/// One named neutral-atom isotope per input atom, for frequency jobs only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IsotopeSpec {
    /// Canonical `Symbol-A` labels in input atom order, e.g. `["H-2", "H-1"]`.
    /// No aliases, natural-abundance mixtures or element inference.
    pub labels: Vec<String>,
    /// Bundled dataset version. Omitted means the current compiled version;
    /// resolution materializes it so a source change cannot silently reuse an ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
}

/// Reviewed source metadata for one actual mass assignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeMassRecord {
    /// Canonical isotope label, in the original input atom order.
    pub label: String,
    /// Atomic number of the assigned input atom.
    pub atomic_number: u32,
    /// Integer mass number, not a substitute for the mass in u.
    pub mass_number: u16,
    /// Neutral-atom mass actually used in the calculation, in u.
    pub mass_u: f64,
    /// Published marginal mass uncertainty, in u; not propagated or independent.
    pub uncertainty_u: f64,
    /// Printed AME2020 II source table (`A` or `I`).
    pub source_table: String,
    /// Printed source page, e.g. `030003-2`, not a PDF viewer index.
    pub source_page: String,
}

/// Additive provenance for named-isotope frequency and thermochemistry jobs.
/// Readers accept unknown fields; none of these fields certifies physical error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeMassBlock {
    /// Native assignment/validation convention.
    pub method: String,
    /// Versioned bundled dataset selection.
    pub dataset: String,
    /// SHA-256 of the exact distributed CSV, not the source publication PDF.
    pub data_sha256: String,
    /// Authors, title, journal and DOI attribution for the source data.
    pub source_citation: String,
    /// Source publication DOI URL.
    pub source_url: String,
    /// SPDX data license identifier, separate from the implementation license.
    pub license: String,
    /// Full license terms URL; terms are also retained in the bundled dataset.
    pub license_url: String,
    /// Dated description of Qemicore's data selection and unit conversion.
    pub adaptation: String,
    /// Neutral-atom mass convention, not bare nuclear masses.
    pub mass_convention: String,
    /// Explicit non-propagation/correlation limitations of source uncertainties.
    pub uncertainty_note: String,
    /// Exactly one record per input atom, in input order.
    pub atoms: Vec<IsotopeMassRecord>,
}
