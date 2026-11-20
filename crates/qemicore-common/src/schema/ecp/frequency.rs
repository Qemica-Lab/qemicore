//! Paired valence HF/KS harmonic modes, separate from all-electron results.
//!
//! Two Hessians share these blocks: the LANL2DZ pairs' analytic one and,
//! since 2026-10-27, the def2 pairs' central differences of their analytic
//! gradients ([`EcpFiniteDifference`]), where the analytic-response fields
//! say that no response or mixed integral was formed.
use super::EcpChanges;
use serde::{Deserialize, Serialize};

/// Pre-SCF native admission; no convergence, rank or stability certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpFrequencyPlan {
    /// Physical atomic masses in u, in input order; never effective ion charges.
    pub masses_u: Vec<f64>,
    /// Net AND raw-term mixed radial threshold, Ha/Bohr² (zero on the def2
    /// route, which forms no mixed integral).
    pub mixed_tolerance: f64,
    /// Number of Cartesian first-response directions (on the def2 route, of
    /// differenced Cartesian coordinates, each displaced both ways).
    pub coordinates: usize,
    /// Number of unordered mixed contractions, including the diagonal (zero
    /// on the def2 route).
    pub mixed_pairs: usize,
    /// Complete reference/Hessian/mode-analysis peak, excluding job-owned inputs.
    pub native_required_bytes: u64,
    /// Native retained Hessian and all raw reports, excluding schema copies.
    pub hessian_output_bytes: u64,
    /// Opt-in rigid-rotor/harmonic-oscillator correction on the same modes; no
    /// electronic work. Absent unless a thermochemical condition was named.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermochemistry: Option<crate::schema::x2c::frequency::ThermochemistryPlan>,
}

/// Independent first-order radial evidence on one immutable reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpDirectionalRefinement {
    /// Zero-based physical atom index.
    pub atom: usize,
    /// Fine radial node count.
    pub radial_order: usize,
    /// Coarse radial node count.
    pub comparison_order: usize,
    /// Complete operator-value changes, Ha.
    pub value: EcpChanges,
    /// Complete directional changes, Ha/Bohr.
    pub derivative: EcpChanges,
}

/// All four radial comparison channels of one mixed site operator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpMixedRefinement {
    /// Zero-based physical atom index.
    pub atom: usize,
    /// Fine radial node count.
    pub radial_order: usize,
    /// Coarse radial node count.
    pub comparison_order: usize,
    /// Value changes, Ha.
    pub value: EcpChanges,
    /// Both Cartesian first channels, Ha/Bohr, in coordinate-pair order.
    pub first: [EcpChanges; 2],
    /// Mixed changes, Ha/Bohr².
    pub mixed: EcpChanges,
}

/// One unordered Cartesian pair with all active-site/raw-term evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpMixedPair {
    /// Atom-major coordinate pair `[a,b]`, b<=a.
    pub coordinates: [usize; 2],
    /// Site reports in physical atom order; local-only sites have none.
    pub sites: Vec<EcpMixedRefinement>,
}

/// Native valence Hessian with physical-mass harmonic analysis, not all-electron HF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpFrequencies {
    /// Actual ECP-RHF/UHF/ROHF/RKS/UKS reference, Hessian, modes and response controls.
    /// Optional analytic effective-ion IR; isotope-mixture extensions are absent.
    pub harmonic: crate::schema::frequency::AnalyticFrequencyBlock,
    /// Full effective-ion dipole evidence, aligned with harmonic IR modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infrared: Option<EcpInfrared>,
    /// Actual mixed radial threshold, Ha/Bohr² (zero on the def2 route).
    pub mixed_tolerance: f64,
    /// Largest mixed-Lagrangian/reference value discrepancy, Ha. On the def2
    /// route, the reference gradient's largest directional energy
    /// reconstruction change.
    pub energy_consistency_change: f64,
    /// Largest first-channel/gradient discrepancy, Ha/Bohr. On the def2
    /// route, [`EcpFiniteDifference::energy_gradient_change`].
    pub gradient_consistency_change: f64,
    /// Full value and first radial evidence, in atom-major Cartesian order
    /// (empty on the def2 route, whose reference gradient keeps its radial
    /// evidence in `ecp.gradient`).
    pub directional_refinement: Vec<Vec<EcpDirectionalRefinement>>,
    /// Every unordered mixed pair and its full raw-term comparisons (empty
    /// on the def2 route).
    pub mixed_refinement: Vec<EcpMixedPair>,
    /// Opt-in thermochemical correction on these valence-model modes. Absent
    /// when it was not requested, and also when it was requested and refused
    /// because a vibrational wavenumber is not strictly positive or the kernel
    /// has no finite correction at the requested conditions; the refusal is a
    /// warning beside the retained frequencies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermochemistry: Option<crate::schema::x2c::frequency::Thermochemistry>,
    /// How a def2 Hessian was differenced; absent on the LANL2DZ pairs, whose
    /// Hessian is analytic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finite_difference: Option<EcpFiniteDifference>,
}

/// A def2 (general-evaluator) Hessian: central differences of the analytic
/// def2 gradient, one fully converged reference per signed Cartesian step,
/// symmetrized after its asymmetry is measured. Its diagnostics are not error
/// bounds: the `O(h²)` truncation and the SCF (and KS grid) noise divided by
/// `h` are measured, not bounded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpFiniteDifference {
    /// Versioned differencing convention.
    pub convention: String,
    /// Cartesian displacement of every central difference, Bohr
    /// (`engine.hessian_step`).
    pub step_bohr: f64,
    /// Displaced analytic-gradient references (6N), each converged from the
    /// core guess; the undisplaced reference is one more.
    pub gradient_evaluations: usize,
    /// Largest `|(E(+h) − E(−h))/2h − ∂E/∂x|` over the 3N coordinates,
    /// Ha/Bohr: central differences of the displaced energies against the
    /// reference's analytic gradient. A consistency diagnostic carrying the
    /// same truncation and noise, not an error bound.
    pub energy_gradient_change: f64,
    /// Fixed-origin Cartesian dipole derivatives `∂μ/∂x` (the atomic polar
    /// tensor), e, one row per atom-major coordinate: central differences of
    /// the effective-ion valence dipole of the same displaced references.
    /// Present when IR intensities were requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dipole_derivatives_au: Option<Vec<[f64; 3]>>,
}

/// Independent final-geometry harmonic check of an ECP optimization (analytic
/// on the LANL2DZ pairs, central differences of analytic gradients on def2);
/// never constrained-surface curvature and never a minimum certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpVerification {
    /// Versioned semantics, including the rigid-body projection limitation.
    pub convention: String,
    /// Exact final geometry in Bohr, without a text/unit conversion.
    pub geometry: Vec<[f64; 3]>,
    /// Actual final-geometry admission and physical masses.
    pub plan: EcpFrequencyPlan,
    /// Complete independent unscreened valence reference, Hessian and modes.
    pub frequencies: EcpFrequencies,
    /// Absolute independent-reference minus final-trial energy, Ha.
    pub energy_difference: f64,
    /// Largest absolute independent-reference minus final-trial gradient, Ha/Bohr.
    pub gradient_difference: f64,
    /// Energy difference <= 1e-7 Ha and gradient difference <= 2e-8 Ha/Bohr.
    /// A numerical agreement test, not a root-continuity certificate.
    pub reference_consistent: bool,
    /// Largest absolute full Cartesian gradient component, Ha/Bohr.
    pub max_force: f64,
    /// RMS over all 3N Cartesian gradient components, Ha/Bohr.
    pub rms_force: f64,
    /// Both references pass both full Cartesian force tests at optimizer thresholds.
    pub stationary: bool,
    /// All non-rigid wavenumbers are strictly positive (vacuous for an atom).
    pub positive_vibrational_curvature: bool,
}

/// Frozen-spherical-core dipole diagnostics, not a physical accuracy bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpInfrared {
    /// Native effective-ion dipole product-rule convention.
    pub convention: String,
    /// Full mode order; nonpositive modes have no response or intensity.
    pub modes: Vec<Option<EcpInfraredMode>>,
}

/// Unscaled response along a Euclidean-unit Cartesian normal mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpInfraredMode {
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
    /// Absolute native/reference energy reconstruction discrepancy, Ha.
    pub energy_consistency_change: f64,
    /// Complete value/first radial comparisons, including every raw term.
    pub refinement: Vec<EcpDirectionalRefinement>,
}
