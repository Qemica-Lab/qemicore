//! Explicit reference-frame fitting controls and separate diagnostic geometry.
use super::cell::CellSite;
use crate::units::Length;
use serde::{Deserialize, Serialize};

/// Opt-in fit before symmetry detection; never changes calculation geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellFitSpec {
    /// Supplied Hall index, 1..=530, already in the input basis and origin.
    /// This is a constraint, not a detected maximal space group.
    pub hall_index: u16,
    /// Positive initial Cartesian site matching tolerance, in Bohr.
    pub matching_tolerance_bohr: Length,
    /// Positive final residual tolerance, no larger than the initial tolerance.
    pub validation_tolerance_bohr: Length,
    /// Largest absolute principal strain, finite and in 0..=0.25.
    pub max_principal_strain: f64,
    /// Maximum internal displacement in the fitted metric, excluding strain.
    pub max_site_displacement_bohr: Length,
    /// Whole-call operation/source/target visits across both validation passes.
    pub max_site_tests: u64,
    /// Whole-call operation-pair/site products across both validation passes.
    pub max_permutation_products: u64,
}

/// Additive counterpart of strict fitting request controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellFitSettings {
    /// Supplied reference constraint, not a detected maximal group.
    pub hall_index: u16,
    /// Initial matching tolerance, Bohr.
    pub matching_tolerance_bohr: Length,
    /// Final residual tolerance, Bohr.
    pub validation_tolerance_bohr: Length,
    /// Principal-strain ceiling.
    pub max_principal_strain: f64,
    /// Internal displacement ceiling, Bohr.
    pub max_site_displacement_bohr: Length,
    /// Aggregate site-map work ceiling.
    pub max_site_tests: u64,
    /// Aggregate lifted-action product ceiling.
    pub max_permutation_products: u64,
}

impl From<CellFitSpec> for CellFitSettings {
    fn from(s: CellFitSpec) -> Self {
        Self {
            hall_index: s.hall_index,
            matching_tolerance_bohr: s.matching_tolerance_bohr,
            validation_tolerance_bohr: s.validation_tolerance_bohr,
            max_principal_strain: s.max_principal_strain,
            max_site_displacement_bohr: s.max_site_displacement_bohr,
            max_site_tests: s.max_site_tests,
            max_permutation_products: s.max_permutation_products,
        }
    }
}

/// Fitted geometry used only by downstream geometric diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellFitResult {
    /// Native fitting policy version.
    pub method: String,
    /// Original calculation-cell identity, unchanged by fitting.
    pub source_crystal_hash: String,
    /// Separate fitted geometry identity; primitive reduction starts here.
    pub crystal_hash: String,
    /// Supplied constraint, not necessarily the maximal detected group.
    pub hall_index: u16,
    /// Strained vectors in the original Cartesian orientation, in Bohr.
    pub vectors_bohr: [[Length; 3]; 3],
    /// Species/order/unwrapped-image-preserving fitted sites.
    pub sites: Vec<CellSite>,
    /// Actual output-minus-input fractions, in original site order.
    pub fractional_corrections: Vec<[f64; 3]>,
    /// Largest original operation/site residual, in Bohr.
    pub input_residual_bohr: Length,
    /// Largest final operation/site residual, in Bohr.
    pub output_residual_bohr: Length,
    /// Largest absolute principal strain; not a physical error certificate.
    pub principal_strain: f64,
    /// Relative realized-versus-averaged metric residual.
    pub metric_residual: f64,
    /// Largest internal displacement measured in the fitted lattice, in Bohr.
    pub max_site_displacement_bohr: Length,
    /// Both unique site-map passes, not a per-pass count.
    pub site_tests: u64,
    /// Both exact permutation/image composition passes.
    pub permutation_products: u64,
    /// Pinned reference catalogue revision, with retained BSD-3-Clause notices.
    pub source_commit: String,
    /// Identity of the embedded Hall reference data.
    pub hall_data_blake3: String,
}
