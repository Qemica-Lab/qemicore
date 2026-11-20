//! Complete scalar-X2C Cartesian search evidence, not physical certification.
use serde::{Deserialize, Serialize};

/// One actual native analytic energy/gradient evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "X2cOptimizationEvaluation")
)]
pub struct Evaluation {
    /// Atom-ordered coordinates in Bohr, without a text/unit round trip.
    pub geometry: Vec<[f64; 3]>,
    /// Native total electronic plus nuclear energy, Hartree.
    pub energy: f64,
    /// Complete analytic nuclear derivative, Hartree/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Actual geometry-specific X2C, SCF and uncertainty diagnostics fingerprint.
    pub diagnostics_hash: String,
}

/// Owned complete history, including rejected trials and explicit exhaustion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Optimization {
    /// Versioned native analytic-gradient Cartesian route.
    pub convention: String,
    /// Canonical optimizer and fixed constraint controls.
    pub controls: super::super::job::OptSpec,
    /// Starting structural plan, distinct from the final `x2c.plan`.
    pub starting_plan: super::X2cPlan,
    /// Original input coordinates before enforcing constraints, Bohr.
    pub requested_geometry: Vec<[f64; 3]>,
    /// Initial constrained evaluation and every subsequent trial in native order.
    pub evaluations: Vec<Evaluation>,
    /// Accepted cycles indexed into `evaluations`; zero is the initial state.
    pub cycles: Vec<super::super::interaction_optimization::Cycle>,
    /// Fresh final evaluation, exactly matching the last accepted state.
    pub final_evaluation: Evaluation,
    /// Heuristic BFGS residual only for converged searches; not an error bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_energy: Option<f64>,
    /// Full-force stationarity and strictly positive non-rigid harmonic modes.
    /// A model-local compatibility check, not physical/electronic certification.
    pub minimum_verified: bool,
    /// Opt-in full-space harmonic evidence, absent for unverified/exhausted jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<Verification>,
}

/// Independent final-geometry analytic harmonic check; never constrained curvature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Verification {
    /// Versioned semantics, including the rigid-body projection limitation.
    pub convention: String,
    /// Exact final geometry in Bohr, without a text/unit conversion.
    pub geometry: Vec<[f64; 3]>,
    /// Actual final-geometry admission and masses.
    pub plan: super::frequency::FrequencyPlan,
    /// Complete independent unscreened reference, Hessian and modes.
    pub frequencies: super::frequency::Frequencies,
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
