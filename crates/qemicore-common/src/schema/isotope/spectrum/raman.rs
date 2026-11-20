//! Explicit isotope Raman controls and independently retained electronic evidence.
use crate::schema::{raman::RamanIntensityLine, result::KohnShamInfraredBlock};
use serde::{Deserialize, Serialize};

/// Cartesian central differences of native static response, not a mass-normal step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IsotopeRamanSpec {
    /// Positive Cartesian nuclear displacement, Bohr.
    pub cartesian_step_bohr: f64,
    /// Positive vacuum incident wavelength, nm; off-resonant model only.
    pub laser_wavelength_nm: f64,
    /// Nonnegative oscillator temperature, Kelvin; no isotope redistribution.
    pub temperature_kelvin: f64,
}

/// One fresh displaced electronic reference and its three static field responses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeRamanResponse {
    /// Input-order atom index.
    pub atom: usize,
    /// Cartesian axis index, x/y/z = 0/1/2.
    pub axis: usize,
    /// Actual requested signed displacement in Bohr.
    pub displacement_bohr: f64,
    /// Complete actual displaced geometry, Bohr, without frame realignment.
    pub geometry_bohr: Vec<[f64; 3]>,
    /// Fresh displaced total electronic plus nuclear energy, Hartree.
    pub energy_hartree: f64,
    /// Actual converged displaced SCF iterations.
    pub scf_iterations: u32,
    /// Actual functional/grid metadata; absent for HF.
    pub kohn_sham: Option<KohnShamInfraredBlock>,
    /// Unmodified CPHF/CPKS response tensor, a0^3.
    pub raw_polarizability_au: [[f64; 3]; 3],
    /// Explicit symmetric part used for differentiation, a0^3.
    pub polarizability_au: [[f64; 3]; 3],
    /// Maximum absolute raw transpose discrepancy, a0^3.
    pub asymmetry_au: f64,
    /// Solver iteration count per x/y/z field direction.
    pub response_iterations: Vec<usize>,
    /// Maximum relative residual across the three solves.
    pub relative_residual: f64,
}

/// Unweighted Raman data for the same-index sibling isotope IR component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeRamanComponent {
    /// Mass-normal tensor derivatives; absent for nonpositive modes.
    pub polarizability_derivatives_au: Vec<Option<[[f64; 3]; 3]>>,
    /// Raw activities, Angstrom^4/u, before assignment probability weighting.
    pub activities_angstrom4_u: Vec<Option<f64>>,
    /// Depolarization ratios; absent for nonpositive or dark modes.
    pub depolarization_ratios: Vec<Option<f64>>,
    /// Unweighted scattered power/photon differential cross sections, m^2/sr.
    pub lines: Vec<Option<RamanIntensityLine>>,
}

/// Positive band, ordered by vibrational shift then component/mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeRamanStick {
    /// Index into both sibling isotope IR and Raman components.
    pub isotopologue: usize,
    /// Original mode index within that component.
    pub mode: usize,
    /// Unscaled vibrational shift in cm^-1, not scattered photon frequency.
    pub wavenumber_cm1: f64,
    /// Power/photon channels weighted by the sibling assignment probability.
    pub weighted: RamanIntensityLine,
}

/// Cartesian finite-difference electronic response with complete isotope Raman.
/// Source masses/probabilities/modes are in the required sibling isotope IR block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeRamanBlock {
    /// Versioned workflow electronic derivative convention.
    pub method: String,
    /// Versioned native isotope tensor composition convention.
    pub native_method: String,
    /// Versioned native harmonic scattering convention.
    pub scattering_method: String,
    /// Explicit derivative, reference and physical scope limitations.
    pub model_note: String,
    /// Explicit canonical controls, also part of the enclosing job identity.
    pub request: IsotopeRamanSpec,
    /// Fixed observation/orientation/polarization convention.
    pub geometry: String,
    /// Static native CPHF/CPKS route; not a finite electric-field stencil.
    pub response: String,
    /// Zero ERI screening on every displaced reference.
    pub screening_threshold: f64,
    /// Fixed laboratory origin in Bohr for the static dipole perturbations.
    pub origin_bohr: [f64; 3],
    /// Exactly 6N additional electronic references, separate from isotope IR.
    pub additional_scf_evaluations: usize,
    /// Photon energy in Hartree.
    pub incident_energy_hartree: f64,
    /// Thermal energy k_B T in Hartree.
    pub thermal_energy_hartree: f64,
    /// Atom-major/axis-major paired +step then -step evidence.
    pub cartesian_responses: Vec<IsotopeRamanResponse>,
    /// d(alpha_ij)/d(x_axis), indexed atom/axis/tensor row/tensor column, a0^2.
    pub polarizability_gradient_au: Vec<[[[f64; 3]; 3]; 3]>,
    /// Same order/count as the required sibling isotope IR components.
    pub components: Vec<IsotopeRamanComponent>,
    /// Positive bands including dark bands, without merging or broadening.
    pub sticks: Vec<IsotopeRamanStick>,
}
