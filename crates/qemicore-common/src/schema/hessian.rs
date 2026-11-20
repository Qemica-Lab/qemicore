//! What the opt-in nuclear-Hessian controls did (`engine.hessian`).
//!
//! Every block here hangs off an existing result block — `freq.hessian`,
//! `freq_analytic.hessian`, `opt.verification.lowest_modes` and
//! `thermo.uncertainty` — and is absent unless the job asked for it, so a
//! job without `engine.hessian` serializes exactly as before.
//!
//! # Units
//!
//! Hessian elements and their errors in Hartree/Bohr², wavenumbers in cm⁻¹,
//! residuals of the lowest-modes iteration in cm⁻² (its operator is scaled so
//! eigenvalues are signed squared wavenumbers), thermochemical error terms in
//! Hartree (entropy in Hartree/K).

use serde::{Deserialize, Serialize};

use super::error_term::ErrorTerm;

/// The Hessian route and its diagnostics (`freq.hessian`, `freq_analytic.hessian`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HessianReport {
    /// `central`, `o1numhess`, `analytic` (per-coordinate responses) or
    /// `analytic-block`.
    pub route: String,
    /// Gradients evaluated for the Hessian itself (finite-difference routes),
    /// Richardson columns included, grid recheck excluded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradients: Option<usize>,
    /// Element and column asymmetry of the unsymmetrized central-difference
    /// matrix. A diagnostic: it changes no number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asymmetry: Option<AsymmetryBlock>,
    /// The carried reference symmetry, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<CarriedSymmetryBlock>,
    /// The Richardson-refined columns, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub richardson: Option<RichardsonBlock>,
    /// Whether the displaced SCFs started from the carried reference orbitals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeded: Option<bool>,
    /// The seminumerical reconstruction, on the `o1numhess` route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub o1numhess: Option<O1NumHessBlock>,
    /// The rotated-grid recheck of soft modes, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_recheck: Option<GridRecheckBlock>,
    /// The block response solve, on the `analytic-block` route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<BlockSolverBlock>,
    /// The atomic polar tensors behind the analytic IR intensities, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polar_tensor: Option<PolarTensorBlock>,
    /// Per-mode frequency error bars, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<FrequencyUncertaintyBlock>,
}

/// Asymmetry of an unsymmetrized finite-difference Hessian.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AsymmetryBlock {
    /// Largest `|H_ij − H_ji|`, Hartree/Bohr² (`freq.asymmetry`).
    pub max: f64,
    /// The `(i, j)`, `i < j`, of that element (Cartesian, atom-major).
    pub worst: [usize; 2],
    /// `‖H − Hᵀ‖_F / ‖H‖_F`.
    pub relative: f64,
    /// Largest asymmetry in each Cartesian column.
    pub columns: Vec<f64>,
}

/// The reference symmetry a finite-difference Hessian carried.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CarriedSymmetryBlock {
    /// Group the operations came from; `C1` when nothing was carried.
    pub group: String,
    /// Operations carried, identity included.
    pub operations: usize,
    /// Largest displacement of an atom from its image at the reference, bohr.
    pub max_deviation_bohr: f64,
    /// Atoms displaced, one per orbit (zero-based).
    pub representatives: Vec<usize>,
    /// Largest disagreement between a representative's computed rows and
    /// their images under its site stabilizer, Hartree/Bohr².
    pub stabilizer_violation: f64,
}

/// Richardson-refined columns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RichardsonBlock {
    /// Refined Cartesian coordinates, ascending; empty when no mode was soft.
    pub columns: Vec<usize>,
    /// Gradients spent on them, two per column at half the step.
    pub extra_gradients: usize,
    /// Largest `|H(h) − H(h/2)|` over the refined rows, Hartree/Bohr².
    pub max_pair_difference: f64,
}

/// Diagnostics of an O1NumHess reconstruction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct O1NumHessBlock {
    /// Directions probed (translations and rotations included).
    pub directions: usize,
    /// Local-mode directions.
    pub local_directions: usize,
    /// Negative-curvature probes added after the first reconstruction.
    pub negative_probes: usize,
    /// `‖G − HΔ‖_F` of the local fit.
    pub fit_residual: f64,
    /// Scaled residual after the correction.
    pub correction_residual: f64,
    /// Correction iterations.
    pub correction_iterations: usize,
    /// Near-range atom pairs (self pairs included).
    pub near_pairs: usize,
    /// Far-range atom pairs, fixed at zero in the local fit.
    pub far_pairs: usize,
}

/// A rotated-grid recheck of the soft modes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GridRecheckBlock {
    /// Modes with `|ν|` below this (cm⁻¹) were rechecked.
    pub threshold: f64,
    /// The rechecked modes (indices into `wavenumbers`); empty when none
    /// was soft and no second Hessian was computed.
    pub modes: Vec<usize>,
    /// Their matched wavenumbers with the molecule rotated, cm⁻¹.
    pub rotated_wavenumbers: Vec<f64>,
    /// Overlap of each matched mode pair (1 for a clean match).
    pub overlaps: Vec<f64>,
    /// Largest `|rotated − reference|`, cm⁻¹.
    pub max_shift: f64,
    /// The rotation applied about the centroid.
    pub rotation: [[f64; 3]; 3],
    /// Gradients of the rotated Hessian; zero when it was not needed.
    pub gradients: usize,
}

/// The analytic Hessian's block response solve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BlockSolverBlock {
    /// Relative residual target.
    pub tolerance: f64,
    /// Expansion-round limit.
    pub max_rounds: usize,
    /// `residual` or `frequency`.
    pub stopping: String,
    /// Frequency-rule target, cm⁻¹.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_tolerance: Option<f64>,
    /// Whether the first-order error was subtracted (Hylleraas form).
    pub correct: bool,
    /// Expansion rounds taken.
    pub rounds: usize,
    /// Operator products inside the solve.
    pub products: usize,
    /// All Fock-response builds, right-hand sides and finishing included.
    pub fock_builds: usize,
    /// Whether the frequency rule stopped before the residual target.
    pub stopped_early: bool,
    /// Predicted largest `|δω|` at the last frequency check, cm⁻¹.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_frequency_error_cm: Option<f64>,
    /// Largest `|H_full − H_affine|`, Hartree/Bohr²: rounding-sized when the
    /// residual error estimate's derivation holds.
    pub linear_consistency: f64,
    /// Smallest Ritz value of the subspace (an upper bound on the lowest
    /// orbital-Hessian eigenvalue).
    pub ritz_lowest: f64,
    /// Largest element of the residual's first-order Hessian error
    /// estimate, Hartree/Bohr² (computed minus exact; already subtracted
    /// when `correct`).
    pub max_first_order_error: f64,
    /// Absolute residual norm per Cartesian response, solver scaling.
    pub residual_norms: Vec<f64>,
}

/// Atomic polar tensors (dipole derivatives), fixed coordinate origin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PolarTensorBlock {
    /// `density` (retained nuclear density derivatives) or `field`.
    pub route: String,
    /// Response solves spent: 0 for `density`, 3 for `field`.
    pub solves: usize,
    /// Largest violation of the translational sum rule `Σ_A ∂μ_k/∂R_Aj = Q δ_kj`.
    pub sum_rule: f64,
    /// `tensor[k][B] = ∂μ_k/∂x_B`, e (atomic units), `B` atom-major.
    pub tensor: [Vec<f64>; 3],
}

/// Per-mode frequency error bars.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FrequencyUncertaintyBlock {
    /// Which error model produced them: `finite-difference` (asymmetry of
    /// the central differences, Richardson-aware) or `response-residual`
    /// (the block solve's first-order residual estimate).
    pub model: String,
    /// One entry per wavenumber, in the same order.
    pub modes: Vec<ModeUncertaintyBlock>,
}

/// The error bar of one harmonic mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ModeUncertaintyBlock {
    /// Harmonic wavenumber, cm⁻¹, negative when imaginary.
    pub wavenumber: f64,
    /// Predicted signed change under the error model's signed estimate, cm⁻¹.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<f64>,
    /// Half-width under the element-bound model, cm⁻¹ (grid-recheck shift
    /// included when one was merged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<f64>,
    /// Standard deviation under the independent-noise model, cm⁻¹.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    /// The interval, cm⁻¹: bound if present, else two standard deviations.
    pub interval: [f64; 2],
    /// Whether the interval excludes zero (real or imaginary is resolved).
    pub sign_resolved: bool,
    /// Size of the near-degenerate cluster the mode was treated in.
    pub cluster: usize,
    /// The rotated-grid shift merged into `bound`, cm⁻¹, when this mode was rechecked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_shift: Option<f64>,
}

/// Frequency errors propagated to the thermochemistry (`thermo.uncertainty`).
///
/// Kept beside the thermochemistry rather than in the result's top-level
/// budget, which describes the electronic energy: a Hessian error moves the
/// zero-point energy and the free energy, never `energy.total`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ThermoUncertaintyBlock {
    /// Terms on the zero-point energy, Hartree.
    pub zero_point_energy: Vec<ErrorTerm>,
    /// Terms on the thermal vibrational energy above the zero point, Hartree.
    pub thermal_energy: Vec<ErrorTerm>,
    /// Terms on the enthalpy, Hartree.
    pub enthalpy: Vec<ErrorTerm>,
    /// Terms on the vibrational entropy, Hartree/K.
    pub entropy: Vec<ErrorTerm>,
    /// Terms on the Gibbs free energy, Hartree.
    pub gibbs: Vec<ErrorTerm>,
    /// Modes whose sign is unresolved; their contributions were evaluated at
    /// both interval ends rather than differentiated.
    pub unresolved_modes: Vec<usize>,
}

/// A verification from the lowest modes only (`opt.verification.lowest_modes`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct LowestModesBlock {
    /// Roots asked for.
    pub roots: usize,
    /// Signed Ritz wavenumbers, cm⁻¹, ascending.
    pub wavenumbers: Vec<f64>,
    /// Residual norms, cm⁻².
    pub residuals: Vec<f64>,
    /// Half-widths of the wavenumber intervals implied by the residuals, cm⁻¹.
    pub bounds: Vec<f64>,
    /// Hessian-vector products spent.
    pub products: usize,
    /// Gradients spent (two per central-difference product).
    pub gradients: usize,
    /// Outer iterations.
    pub iterations: usize,
    /// Whether every root met the residual tolerance.
    pub converged: bool,
    /// Roots whose whole interval is negative.
    pub imaginary_resolved: usize,
}
