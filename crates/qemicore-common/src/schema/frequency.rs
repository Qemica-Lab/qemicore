//! Additive analytic-frequency results, without a finite-difference step.
use super::result::{
    InfraredBlock, InfraredModeResponseBlock, KohnShamInfraredBlock, NormalModesBlock, RamanBlock,
};
use serde::{Deserialize, Serialize};

/// Analytic HF/KS nuclear-Hessian frequencies. Separate from the legacy frequency
/// block, whose required step continues to mean an actual displacement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnalyticFrequencyBlock {
    /// What the opt-in Hessian controls did, when `engine.hessian` is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian: Option<Box<super::hessian::HessianReport>>,
    /// Complete-species mixture corrections, separate from primary thermochemistry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isotope_thermo: Option<super::isotope::spectrum::thermo::IsotopeThermoBlock>,
    /// Complete isotope-resolved harmonic IR sharing this primary electronic reference.
    /// Does not replace primary-reference masses, frequencies or thermochemistry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isotope_spectrum: Option<super::isotope::spectrum::IsotopeSpectrumBlock>,
    /// Optional isotope Raman with 6N fresh displaced native static responses.
    /// Requires sibling isotope IR source/mode evidence; not mixture thermochemistry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isotope_raman: Option<super::isotope::spectrum::raman::IsotopeRamanBlock>,
    /// Versioned algorithm/cache freshness identity.
    pub algorithm: String,
    /// Electronic reference (RHF, UHF, ROHF, RKS or UKS; ECP-HF/KS in the separate
    /// model-specific `ecp.frequencies.harmonic` container, X2C-HF/KS in
    /// `x2c.frequencies.harmonic`).
    pub reference: String,
    /// Actual KS functional/grid and true-GMRES residual convention. Absent for HF.
    /// Custom coefficients remain part of the canonical job identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kohn_sham: Option<KohnShamInfraredBlock>,
    /// Ordered mixed XC traversals (9N²), separate from mixed integral pairs.
    /// Absent for HF. No extra SCF is involved in these fixed-density terms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixed_xc_evaluations: Option<usize>,
    /// Effective-Fock convention for ROHF (roothaan, or davidson for X2C);
    /// absent for RHF/UHF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_convention: Option<String>,
    /// Actual native orbital basis.
    pub basis: String,
    /// Explicit reference and derivative ERI screening threshold (zero).
    pub screening_threshold: f64,
    /// Convergence threshold of the shared primary reference.
    pub reference_convergence: f64,
    /// Iteration ceiling of that reference.
    pub reference_max_iterations: u32,
    /// Full-rank overlap cutoff of that reference.
    pub reference_linear_dependency_threshold: f64,
    /// Actual primary SCF iterations.
    pub reference_iterations: u32,
    /// Same-reference total energy, Hartree; equal to the primary SCF energy.
    pub reference_energy_hartree: f64,
    /// Undisplaced SCF evaluations for the energy/Hessian/analytic IR (one).
    pub scf_evaluations: usize,
    /// First orbital responses used for the Hessian (3N).
    pub response_evaluations: usize,
    /// Mixed integral contractions (3N(3N+1)/2).
    pub mixed_evaluations: usize,
    /// Electronic response tolerance: HF CG recurrence or KS true GMRES residual.
    pub response_tolerance: f64,
    /// Iterations for each atom-major Cartesian electronic response.
    pub response_iterations: Vec<usize>,
    /// Corresponding solver residuals, not physical error bounds.
    pub response_residuals: Vec<f64>,
    /// Same-reference Cartesian energy gradient, Ha/Bohr.
    pub gradient_hartree_per_bohr: Vec<[f64; 3]>,
    /// Symmetric Cartesian Hessian as rows, Ha/Bohr².
    pub hessian_hartree_per_bohr2: Vec<Vec<f64>>,
    /// Harmonic wavenumbers, cm^-1, ascending; imaginary modes are negative.
    pub wavenumbers: Vec<f64>,
    /// Geometry, actual isotope masses and Cartesian normal modes.
    pub normal_modes: NormalModesBlock,
    /// Number of negative non-rigid modes.
    pub imaginary: usize,
    /// Unscaled harmonic zero-point energy of positive modes, Hartree.
    pub zero_point_energy: f64,
    /// Maximum ordered-response Hessian defect before averaging, Ha/Bohr².
    pub asymmetry: f64,
    /// Maximum translation row sum after averaging, Ha/Bohr².
    pub translational_residual: f64,
    /// Rigid-body eigenvalues as wavenumbers, not assumed to vanish away from equilibrium.
    pub rigid: Vec<f64>,
    /// Analytic IR on the shared unscreened primary reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infrared: Option<AnalyticFrequencyInfraredBlock>,
    /// Optional finite-difference dipoles on the same unscreened model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infrared_finite_difference: Option<InfraredBlock>,
    /// Optional unscreened static Raman calculation along these modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raman: Option<RamanBlock>,
    /// ERI screening used by optional displaced finite-difference spectroscopy.
    /// Absent when neither that IR route nor Raman was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectroscopy_screening_threshold: Option<f64>,
}

/// Analytic infrared bands sharing an analytic-frequency reference. No extra
/// reference SCF or displacement is implied, including for a monatomic system.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnalyticFrequencyInfraredBlock {
    /// One response per positive normal mode.
    pub response_evaluations: usize,
    /// Fixed dipole origin in Bohr.
    pub origin_bohr: [f64; 3],
    /// Mass-scaled dipole derivatives; absent for nonpositive modes.
    pub dipole_derivatives_au: Vec<Option<[f64; 3]>>,
    /// Integrated intensities in km/mol; absent for nonpositive modes.
    pub intensities_km_mol: Vec<Option<f64>>,
    /// Raw unit-Cartesian-mode response diagnostics, same ordering.
    pub modes: Vec<Option<InfraredModeResponseBlock>>,
}
