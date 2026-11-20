//! Scalar-X2C harmonic provenance; no physical accuracy or minimum certificate.
use serde::{Deserialize, Serialize};

/// Source-priced pre-SCF admission and actual masses, not convergence evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FrequencyPlan {
    /// Physical atomic masses in u, in input order; independent of charge radii.
    pub masses_u: Vec<f64>,
    /// Atom-major Cartesian directions (3N).
    pub coordinates: usize,
    /// Unordered mixed pairs, including the diagonal.
    pub mixed_pairs: usize,
    /// Conservative construction/reference/Hessian/mode peak, excluding job storage.
    pub native_required_bytes: u64,
    /// Optional analytic IR on the same harmonic reference; no extra SCF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infrared: Option<InfraredPlan>,
    /// Opt-in rigid-rotor/harmonic-oscillator correction on the same modes; no
    /// electronic work. Absent unless a thermochemical condition was named.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermochemistry: Option<ThermochemistryPlan>,
}

/// Admission of the opt-in thermochemical correction. The conditions
/// themselves are in the canonical job, not repeated here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ThermochemistryPlan {
    /// Versioned route-specific identity of the correction.
    pub method: String,
    /// Mass-preserving symmetry detection, partition functions and the
    /// published block, added to the complete native harmonic peak.
    pub additional_bytes: u64,
}

/// Conservative additional admission; actual positive-mode count is not known yet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InfraredPlan {
    /// Complete native dipole product-rule convention.
    pub convention: String,
    /// Upper bound on positive-mode responses (3N), not a predicted band count.
    pub max_response_evaluations: usize,
    /// Added to the complete native harmonic peak, excluding job publication.
    pub additional_bytes: u64,
}

/// Harmonic analysis on one unscreened native X2C reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Frequencies {
    /// Actual X2C family, controls, gradient, Hessian, masses and normal modes.
    pub harmonic: crate::schema::frequency::AnalyticFrequencyBlock,
    /// Full dipole evidence aligned with the optional harmonic IR bands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infrared: Option<Infrared>,
    /// Largest reconstructed stationary energy discrepancy, Ha.
    pub energy_consistency: f64,
    /// Largest first/mixed primitive lifted-metric defect.
    pub metric_residual: f64,
    /// Opt-in thermochemical correction on these modes. Absent when it was not
    /// requested, and also when it was requested and refused because a
    /// vibrational wavenumber is not strictly positive or the kernel has no
    /// finite correction at the requested conditions; the refusal is a
    /// warning beside the retained frequencies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermochemistry: Option<Thermochemistry>,
}

/// Rigid-rotor / harmonic-oscillator ideal-gas correction evaluated on the
/// harmonic wavenumbers, geometry and masses of the block that carries it.
///
/// A property of the electronic model that produced those wavenumbers, not of
/// the molecule: no anharmonicity, hindered rotor, conformer or low-lying
/// electronic state enters, and the error of the frequencies themselves is not
/// estimated. The same kernel and the same block as an ordinary frequency job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Thermochemistry {
    /// Versioned route-specific identity of the correction.
    pub method: String,
    /// Spin multiplicity of the reference. It is the whole electronic partition
    /// function: `k ln(multiplicity)` and no excited or spin-orbit level.
    pub multiplicity: u32,
    /// Conditions, rotational symmetry number and the corrections, in the
    /// ordinary units: Hartree, and Hartree per Kelvin for entropy. Every
    /// energy is a correction to add to the electronic energy, not a total.
    /// Its `masses_u` has the ordinary meaning, the explicit masses of the
    /// request and absent otherwise; the masses used are in the frequency plan.
    pub correction: crate::schema::result::ThermoBlock,
}

/// Native picture-changed dipole diagnostics, not physical intensity error bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Infrared {
    /// Complete operator/density product-rule convention.
    pub convention: String,
    /// Full mode order; nonpositive modes have no response or intensity.
    pub modes: Vec<Option<InfraredMode>>,
}

/// Unscaled response along a Euclidean-unit Cartesian normal mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InfraredMode {
    /// Dipole at fixed coordinate zero, e Bohr.
    pub fixed_origin_dipole_au: [f64; 3],
    /// Dipole about the physical nuclear-charge centre, e Bohr.
    pub moving_origin_dipole_au: [f64; 3],
    /// Physical nuclear-charge centre, input-frame Bohr.
    pub moving_origin_bohr: [f64; 3],
    /// Derivative following that moving centre, e.
    pub moving_origin_derivative_au: [f64; 3],
    /// Directional derivative of the physical centre, dimensionless.
    pub origin_derivative: [f64; 3],
    /// Actual Tr(PS), without electron-count normalization.
    pub electron_count: f64,
    /// Actual Tr(P'S + PS'), without projecting out its residual.
    pub electron_count_derivative: f64,
    /// Largest primitive lifted-metric defect of the native density/operator responses.
    pub metric_residual: f64,
}
