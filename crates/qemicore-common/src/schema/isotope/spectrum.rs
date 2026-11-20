//! Additive complete isotope-spectrum request and retained source/IR evidence.
use super::IsotopeMassRecord;
use crate::schema::result::{InfraredModeResponseBlock, NormalModesBlock};
use serde::{Deserialize, Serialize};

pub mod raman;
pub mod thermo;

/// Complete representative-composition harmonic IR on an analytic-frequency job.
/// Optional Raman and mixture thermochemistry are separately recorded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IsotopeSpectrumSpec {
    /// Optional complete-species mixture corrections using engine.thermo conditions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermo: Option<thermo::IsotopeThermoSpec>,
    /// Optional native Cartesian polarizability differences and isotope Raman.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raman: Option<raman::IsotopeRamanSpec>,
    /// Explicit ceiling on all ordered assignments; no probability truncation.
    pub max_isotopologues: usize,
    /// Positive ceiling on K*(3N)^3 dense-mode proxy units, not elapsed time.
    pub max_mode_work: u64,
    /// Compiled mass dataset version; omission materializes the current source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass_dataset: Option<String>,
    /// Compiled abundance dataset version; no runtime lookup/download is allowed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abundance_dataset: Option<String>,
    /// Explicitly recorded per-element source-percentage-sum normalization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalization: Option<String>,
}

/// A separately licensed embedded source, not the engine's implementation license.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeSpectrumSource {
    /// Versioned bundled subset identity.
    pub dataset: String,
    /// SHA-256 of the exact distributed CSV.
    pub data_sha256: String,
    /// Authors, title, journal and DOI attribution.
    pub citation: String,
    /// Publication URL, not a runtime dependency.
    pub url: String,
    /// SPDX identifier for the source data license.
    pub license: String,
    /// License terms URL; full terms are embedded and packaged with the engine.
    pub license_url: String,
    /// Identified Qemicore adaptation and source-interpretation limitations.
    pub adaptation: String,
}

/// One unchanged raw abundance paired with its actual neutral-atom mass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeSpectrumChoice {
    /// AME source mass and marginal uncertainty, not a bare nuclear mass.
    pub mass: IsotopeMassRecord,
    /// Unnormalized source percentage.
    pub abundance_percent: f64,
    /// Optional marginal uncertainty in percent; absence is not measured zero.
    pub uncertainty_percent: Option<f64>,
    /// Printed NUBASE page reference.
    pub abundance_source_page: String,
    /// Central abundance divided by the retained element sum.
    pub probability: f64,
}

/// Complete raw/normalized source choices for one requested element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeSpectrumElement {
    /// Atomic number.
    pub atomic_number: u32,
    /// Deterministic raw source sum, not forced to 100.
    pub source_sum_percent: f64,
    /// All selected positive choices, sorted by mass number.
    pub choices: Vec<IsotopeSpectrumChoice>,
}

/// Full mass-resolved harmonic/IR evidence for one ordered assignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeSpectrumComponent {
    /// Source nuclide mass numbers in input atom order.
    pub mass_numbers: Vec<u16>,
    /// Actual probability of this ordered assignment; no symmetry multiplicity.
    pub probability: f64,
    /// Signed unscaled harmonic wavenumbers in cm^-1.
    pub wavenumbers_cm1: Vec<f64>,
    /// Original geometry, actual masses and full Cartesian modes/effective masses.
    pub normal_modes: NormalModesBlock,
    /// Negative non-rigid mode count, not a stationarity certificate.
    pub imaginary: usize,
    /// Unscaled positive-mode zero-point energy in Hartree, not mixture thermochemistry.
    pub zero_point_energy_hartree: f64,
    /// Unprojected rigid diagnostics as wavenumbers in cm^-1.
    pub rigid_cm1: Vec<f64>,
    /// Mass-normalized dipole derivatives, absent for nonpositive modes.
    pub dipole_derivatives_au: Vec<Option<[f64; 3]>>,
    /// Unweighted IR strengths in km/mol, absent for nonpositive modes.
    pub intensities_km_mol: Vec<Option<f64>>,
}

/// One positive unbroadened band, including bands whose strength is zero.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeSpectrumStick {
    /// Zero-based ordered component index.
    pub isotopologue: usize,
    /// Zero-based native mode index.
    pub mode: usize,
    /// Raw positive wavenumber in cm^-1.
    pub wavenumber_cm1: f64,
    /// Unweighted integrated intensity in km/mol of this isotopologue.
    pub intensity_km_mol: f64,
    /// Probability-weighted strength in km/mol of the declared mixture.
    pub weighted_intensity_km_mol: f64,
}

/// Shared-primary-reference isotope IR result. Unknown future result fields are accepted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeSpectrumBlock {
    /// Versioned workflow composition/reference convention.
    pub method: String,
    /// Versioned native mass-resolved spectrum convention.
    pub native_method: String,
    /// Explicit independent-site/source/model limitations.
    pub model_note: String,
    /// Fully resolved identity-bearing request.
    pub request: IsotopeSpectrumSpec,
    /// Actual common primary frequency algorithm.
    pub primary_frequency_algorithm: String,
    /// Primary energy reused unchanged, Hartree.
    pub reference_energy_hartree: f64,
    /// Zero: Cartesian responses use the live primary SCF reference.
    pub additional_scf_evaluations: usize,
    /// Fixed dipole origin, Bohr.
    pub origin_bohr: [f64; 3],
    /// Exactly 3N raw atom-major Cartesian responses, including energy/solver evidence.
    pub cartesian_responses: Vec<InfraredModeResponseBlock>,
    /// Raw d(mu_component)/d(x_axis), indexed atom/axis/component, in e.
    pub dipole_gradient_au: Vec<[[f64; 3]; 3]>,
    /// Explicit source metadata and required attribution for the masses.
    pub mass_source: IsotopeSpectrumSource,
    /// Explicit source metadata and required attribution for the abundances.
    pub abundance_source: IsotopeSpectrumSource,
    /// All requested elemental distributions, sorted by atomic number.
    pub elements: Vec<IsotopeSpectrumElement>,
    /// Complete ordered Cartesian product, last input atom varying fastest.
    pub components: Vec<IsotopeSpectrumComponent>,
    /// All positive bands, sorted by raw frequency then component/mode indices.
    pub sticks: Vec<IsotopeSpectrumStick>,
    /// Deterministic sum of assignment weights, with no global renormalization.
    pub total_probability: f64,
    /// Quoted K*(3N)^3 dense-analysis proxy units, not measured FLOPs.
    pub mode_work: u64,
}
