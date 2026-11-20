//! Opt-in physical Hall/Wyckoff diagnostics. No electronic or charge symmetry.
use super::cell::{CellOperation, CellSite, ConventionalSiteSource};
use crate::units::Length;
use serde::{Deserialize, Serialize};

/// Explicit same-basis Hall assignment controls; no inferred work or tolerance defaults.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpaceGroupSpec {
    /// Requested Hall setting, or smallest compatible index in the first passing basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_hall_index: Option<u16>,
    /// Dimensionless origin-operation tolerance, in `1e-12..=1e-6`.
    pub origin_tolerance_fractional: f64,
    /// Origin candidates across all bases/settings, including input self-validations.
    pub max_origin_candidates: u64,
    /// Operation-pair comparisons across the complete origin search.
    pub max_origin_pair_tests: u64,
    /// Dimensionless point-classification tolerance, in `1e-12..=1e-6`.
    pub point_tolerance_fractional: f64,
    /// Point orbit-image comparisons across all atoms, not per atom.
    pub max_point_pair_tests: u64,
    /// Coordinate-projector tests across all atoms, not per atom.
    pub max_projector_tests: u64,
    /// Independent Cartesian physical-validation tolerance, in Bohr.
    pub cartesian_tolerance_bohr: Length,
    /// Maximum conservative whole-group site-validator work bound.
    pub max_validation_steps: u64,
    /// Maximum operation/source/target visits for unique site maps.
    pub max_site_tests: u64,
    /// Maximum operation-pair/site permutation composition checks.
    pub max_permutation_products: u64,
}

/// Additive result counterpart of strict Hall/Wyckoff request controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SpaceGroupSettings {
    /// Requested setting; None records smallest index in the first passing basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_hall_index: Option<u16>,
    /// Fractional origin-operation tolerance.
    pub origin_tolerance_fractional: f64,
    /// Origin candidate ceiling shared by all attempted bases and catalogues.
    pub max_origin_candidates: u64,
    /// Operation-pair ceiling shared by all attempted bases and catalogues.
    pub max_origin_pair_tests: u64,
    /// Fractional point-classification tolerance.
    pub point_tolerance_fractional: f64,
    /// Whole-crystal point image-pair ceiling.
    pub max_point_pair_tests: u64,
    /// Whole-crystal coordinate-projector ceiling.
    pub max_projector_tests: u64,
    /// Physical site-validation tolerance, in Bohr.
    pub cartesian_tolerance_bohr: Length,
    /// Whole-group site-validator work ceiling.
    pub max_validation_steps: u64,
    /// Unique site-map work ceiling.
    pub max_site_tests: u64,
    /// Permutation-composition work ceiling.
    pub max_permutation_products: u64,
}

impl From<SpaceGroupSpec> for SpaceGroupSettings {
    fn from(s: SpaceGroupSpec) -> Self {
        Self {
            preferred_hall_index: s.preferred_hall_index,
            origin_tolerance_fractional: s.origin_tolerance_fractional,
            max_origin_candidates: s.max_origin_candidates,
            max_origin_pair_tests: s.max_origin_pair_tests,
            point_tolerance_fractional: s.point_tolerance_fractional,
            max_point_pair_tests: s.max_point_pair_tests,
            max_projector_tests: s.max_projector_tests,
            cartesian_tolerance_bohr: s.cartesian_tolerance_bohr,
            max_validation_steps: s.max_validation_steps,
            max_site_tests: s.max_site_tests,
            max_permutation_products: s.max_permutation_products,
        }
    }
}

/// One algebraically compatible setting in the selected reference fractional basis.
/// Only the result's selected setting is physically validated and site-labeled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HallSettingMatch {
    /// Source-specific index, not an international space-group number.
    pub hall_index: u16,
    /// Attributed reference Hall symbol.
    pub hall_symbol: String,
    /// Reference axis/origin/cell-choice label, possibly empty.
    pub choice: String,
    /// Short international symbol in source underscore notation.
    pub international_short: String,
    /// Full international symbol for this setting.
    pub international_full: String,
    /// Subtract after applying reference_basis_transform to conventional sites.
    pub origin: [f64; 3],
    /// Measured operation-translation residual; not a certified error bound.
    pub max_fractional_residual: f64,
}

/// One independent fractional-coordinate parameter in a reference position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WyckoffParameter {
    /// Original coordinate-map parameter axis: 0=x, 1=y, 2=z.
    pub axis: usize,
    /// Integer affine direction multiplied by this parameter value.
    pub direction: [i32; 3],
    /// Selected representative component in [0,1).
    pub value: f64,
}

/// Minimal affine coordinates of a classified representative, not a fitted site.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WyckoffParameterization {
    /// Native extraction convention, distinct from physical Hall assignment.
    pub method: String,
    /// Exactly the actual position rank entries, in ascending original-axis order.
    pub parameters: Vec<WyckoffParameter>,
    /// Exact affine offset, with denominator 24.
    pub offset_twenty_fourths: [i32; 3],
    /// Unwrapped affine reconstruction; never a replacement for calculation sites.
    pub reconstructed: [f64; 3],
    /// Measured componentwise fractional-torus reconstruction residual.
    pub max_residual: f64,
}

/// Reference-frame Wyckoff label with physical orbit and source lineage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WyckoffSiteResult {
    /// Case-sensitive reference letter, including uppercase A where applicable.
    pub letter: char,
    /// Distinct same-element orbit size, checked against the physical motif.
    pub multiplicity: u16,
    /// Number of reference operations fixing each orbit point.
    pub stabilizer_order: u16,
    /// Retained reference site-symmetry symbol.
    pub site_symmetry: String,
    /// Number of free parameters of the reference coordinate projector.
    pub rank: u8,
    /// Wrapped group image satisfying that projector, not snapped coordinates
    /// or a minimal independent parameter vector.
    pub representative: [f64; 3],
    /// Minimal reference parameters. Historical v1/v2 documents omit this field;
    /// None means unavailable, not a fixed position with zero free parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameterization: Option<WyckoffParameterization>,
    /// Smallest reference/conventional site index in the same-element orbit.
    pub equivalent_site: usize,
    /// Primitive-site and centering-coset source, in retained conventional order.
    pub source: ConventionalSiteSource,
    /// Largest within-class componentwise fractional orbit residual.
    pub max_orbit_residual: f64,
    /// Componentwise fractional fixed-point residual.
    pub max_projector_residual: f64,
    /// Image-pair comparisons consumed by this point classification.
    pub pair_tests: u64,
    /// Projector comparisons consumed by this point classification.
    pub projector_tests: u64,
}

/// Explicit aggregate work and residual diagnostics, never physical certification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SpaceGroupWork {
    /// Proper signed-axis bases tried, at most 24; absent in historical v1 output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_trials: Option<usize>,
    /// Reference settings tested across all bases after the rotation-multiset filter.
    pub origin_searches: usize,
    /// Origin candidates across all bases, including every input self-validation.
    pub origin_candidates: u64,
    /// Operation-pair comparisons across all bases and catalogues.
    pub origin_pair_tests: u64,
    /// Admitted site-validator bound, not measured work.
    pub validation_steps_bound: u64,
    /// Operation/source/target visits, including unlike-element candidates.
    pub site_tests: u64,
    /// Exact operation-pair/site composition checks.
    pub permutation_products: u64,
    /// Aggregate point image-pair comparisons.
    pub point_pair_tests: u64,
    /// Aggregate point projector comparisons.
    pub projector_tests: u64,
    /// Largest measured Cartesian residual in the unique site permutations.
    pub max_site_residual_bohr: Length,
}

/// Separately shifted reference motif and physically checked Hall/Wyckoff labels.
/// Original, primitive and conventional representations remain unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SpaceGroupResult {
    /// Native physical assignment algorithm convention.
    pub method: String,
    /// Source conventional representation before the selected origin shift.
    pub source_conventional_hash: String,
    /// Content identity of the separately shifted reference crystal.
    pub crystal_hash: String,
    /// Proper signed permutation P: reference rows = P*conventional rows and
    /// reference sites = P*f_conventional - selected.origin. Historical v1 is I.
    #[serde(default = "identity_basis")]
    pub reference_basis_transform: [[i32; 3]; 3],
    /// Reference vectors after the recorded axis change; no metric idealization.
    pub vectors_bohr: [[Length; 3]; 3],
    /// Unwrapped reference sites, in retained conventional-site order.
    pub sites: Vec<CellSite>,
    /// One type shared by all retained algebraic matches.
    pub international_number: u16,
    /// Requested or smallest-compatible-index setting in the first passing basis.
    pub selected: HallSettingMatch,
    /// All algebraic alternatives in the selected basis, sorted by Hall index; only one
    /// deterministic origin per setting, not an enumeration of all free origins.
    pub matches: Vec<HallSettingMatch>,
    /// Selected complete reference group, acting only on these shifted sites.
    pub operations: Vec<CellOperation>,
    /// One physically orbit-checked label per shifted site, in the same order.
    pub wyckoff: Vec<WyckoffSiteResult>,
    /// Aggregate counts and measured validation residuals.
    pub work: SpaceGroupWork,
    /// Reference source commit shared by the two independently verified catalogues.
    pub source_commit: String,
    /// Embedded Hall table identity, including its retained attribution header.
    pub hall_data_blake3: String,
    /// Embedded Wyckoff table identity, including its retained attribution header.
    pub wyckoff_data_blake3: String,
}

const fn identity_basis() -> [[i32; 3]; 3] {
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
}
