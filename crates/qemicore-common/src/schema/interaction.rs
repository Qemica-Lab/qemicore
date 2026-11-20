//! Opt-in same-interaction molecular HF/MP2 jobs and their provenance.
use crate::units::Energy;
use serde::{Deserialize, Serialize};

/// Retained two-electron model used by both SCF and correlation.
/// Source thresholds refer to AO coefficients. Optional THC replacement
/// allowances instead belong to the explicitly recorded orthonormal fit frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum InteractionSpec {
    /// Compare fixed native providers by actual retained-reference logical costs.
    Automatic {
        /// Explicit ordered candidates, provider allowance and shared fit controls.
        family: super::interaction_family::Spec,
    },
    /// Spectral truncation of native direct Cholesky factors.
    Spectral {
        /// Positive source Cholesky integral threshold, in Hartree.
        cholesky_threshold: f64,
        /// Nonnegative native C41 spectral threshold.
        spectral_threshold: f64,
    },
    /// Deterministic pair-seeded native THC fit, optionally searched by allowance.
    Thc {
        /// Positive source Cholesky integral threshold, in Hartree.
        cholesky_threshold: f64,
        /// Leaf rank, or the inclusive search ceiling when an allowance is given.
        rank: usize,
        /// Positive THC-only replacement allowance in Hartree, not total accuracy.
        /// Omission/null preserves the explicit AO-fit path and its identity.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        replacement_target_ha: Option<Energy>,
        /// Objective: `factors` or `integrals`; omission uses native defaults.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        objective: Option<String>,
        /// Accepted nonlinear step ceiling; zero evaluates the initial fit.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_iterations: Option<usize>,
        /// Relative objective residual target, not an energy target.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        residual_target: Option<f64>,
        /// Tangent-gradient norm convergence threshold.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gradient_tolerance: Option<f64>,
        /// Smallest/largest product metric eigenvalue refusal threshold.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        metric_cutoff: Option<f64>,
    },
}

/// Actual retained interaction provenance; this is not an energy certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InteractionInfo {
    /// Complete native provider comparison; absent for explicit/rank-search jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<super::interaction_family::report::Selection>,
    /// Versioned native composition convention.
    pub convention: String,
    /// Canonical, identity-bearing provider controls.
    pub request: InteractionSpec,
    /// Actual normalized AO layout and molecule identity.
    pub basis_hash: String,
    /// Ordered reconstructed retained factors in that AO layout.
    pub retained_hash: String,
    /// Source Cholesky rank, before spectral/THC replacement.
    pub source_rank: usize,
    /// Source Cholesky residual trace, not a final-model energy bound.
    pub source_residual_trace: f64,
    /// Number of retained spectral eigenvectors, when spectral.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral_eigenvectors: Option<usize>,
    /// Actual local THC fitting diagnostics, when THC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc: Option<InteractionFit>,
    /// Full-rank orthonormal selection provenance; absent for explicit AO fits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<InteractionSelection>,
    /// Full-space resource provenance, when the retained model is also costed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<InteractionResource>,
    /// Full SCF-reference property binding; absent in older results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub properties: Option<InteractionProperties>,
    /// Explicit limitations of coefficient-space residuals and model accuracy.
    pub limitations: String,
}

/// One native rank decision and the physical coordinate frame of its expression.
/// This is not a complete energy-error budget or an outward-rounded certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InteractionSelection {
    /// Versioned full-rank selection/transport composition.
    pub convention: String,
    /// Explicit frame of the accompanying local-fit residuals and gradients.
    pub fit_frame: String,
    /// Full source/orthonormal dimension; no overlap direction was discarded.
    pub orbitals: usize,
    /// Resolved overlap-eigenvalue cutoff used by the canonical orthogonalizer.
    pub linear_dependency_threshold: f64,
    /// Absolute elementwise tolerance for metric and inverse identities.
    pub identity_tolerance: f64,
    /// Measured maximum elementwise error in Q^T S Q = I.
    pub metric_residual: f64,
    /// Maximum error over Q^T B = I and B Q^T = I, with B = S Q.
    pub inverse_residual: f64,
    /// Ordered canonical orthogonalizer Q, not a symmetric Lowdin matrix.
    pub orthogonalizer_hash: String,
    /// Ordered inverse map B from selected orthonormal factors back to AO.
    pub inverse_map_hash: String,
    /// Complete native decision, independent of local fit stopping.
    pub rank_search: super::result::ThcRankSearchInfo,
    /// Selected expression at fixed normal-ordered h in the fit frame, Hartree.
    pub replacement_bound_ha: f64,
    /// Scope of the expression and explicit omissions from physical accuracy.
    pub limitations: String,
}

/// Properties of the full retained SCF density, never an MP2/active density.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InteractionProperties {
    /// Versioned density/property binding convention.
    pub convention: String,
    /// Restricted, unrestricted or ROHF full reference density.
    pub reference: String,
    /// Number of atoms in the original input order.
    pub atoms: usize,
    /// Canonical job request, including classical and resource controls.
    pub request_hash: String,
    /// Ordered overlap, total density and available separate spin densities.
    pub density_hash: String,
    /// Optional ordered occupied starting-frame binding for native localization.
    /// Absent for jobs without localization, preserving their existing wire form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occupied_orbitals_hash: Option<String>,
    /// Static response of this same full SCF reference, when requested.
    /// Absent responses preserve the existing density-property wire contract.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<InteractionResponse>,
    /// Source provider, density provenance, failures and property payload binding.
    pub report_hash: String,
    /// Explicit failed diagnostics; absent values must not be interpreted as zero.
    pub failures: Vec<InteractionPropertyFailure>,
    /// Density interpretation and limits, including correlation and active space.
    pub model: String,
}

/// Binding of a retained-reference static polarizability, not an accuracy certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InteractionResponse {
    /// Actual full overlap/core/orbital/density/physical-Fock/occupation frame.
    pub frame_hash: String,
    /// Native raw tensor and CG recurrence diagnostics.
    pub electronic: super::result::HartreeFockResponseBlock,
    /// Source, request, density, frame and response-payload binding.
    pub report_hash: String,
    /// Explicit interpretation and omitted physical-accuracy guarantees.
    pub limitations: String,
}

/// A failed reference-density diagnostic, without discarding a converged energy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InteractionPropertyFailure {
    /// Baseline diagnostic name, e.g. `dipole` or `lowdin`.
    pub property: String,
    /// Native failure; cancellation and exhausted admission are not diagnostics.
    pub error: crate::QError,
}

/// Orbital-frame and result binding for a same-interaction resource estimate.
/// Hashes detect changed records; they are not physical accuracy certificates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InteractionResource {
    /// Versioned transport/cost/report convention.
    pub convention: String,
    /// Canonical numerical request, including SCF and resource controls.
    pub request_hash: String,
    /// Restricted, ROHF, or UHF alpha spatial frame.
    pub frame: String,
    /// Source AO dimension before overlap projection.
    pub source_orbitals: usize,
    /// Retained orthonormal spatial dimension used for costs.
    pub orbitals: usize,
    /// Actual ordered SCF coefficients and source overlap identity.
    pub coefficients_hash: String,
    /// Ordered transformed retained factors, not original source integrals.
    pub factors_hash: String,
    /// Resource payload binding, including this frame and source provider identity.
    pub report_hash: String,
    /// Actual selected/core frames and folded operator, for an active estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active: Option<InteractionActive>,
}

/// Active projection identity, separate from classical frozen-core/FNO controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InteractionActive {
    /// Versioned selection/projection binding convention.
    pub convention: String,
    /// Complete retained reference dimension before active selection.
    pub reference_orbitals: usize,
    /// Doubly occupied core indices in the selected complete orbital frame.
    pub core: Vec<usize>,
    /// Active indices in that same frame, in target order.
    pub selected: Vec<usize>,
    /// Actual selected orbital coefficients and their index mapping.
    pub coefficients_hash: String,
    /// Actual folded core orbital coefficients and their index mapping.
    pub core_hash: String,
    /// Folded active one-body operator and separate core/nuclear constants.
    pub one_body_hash: String,
}

/// Local fitting diagnostics, distinct from accuracy certification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InteractionFit {
    /// Actual stopping reason, not an inferred convergence flag.
    pub stop: String,
    /// Final relative residual for the selected objective.
    pub relative_residual: f64,
    /// Relative source-factor residual for either objective.
    pub factor_relative_residual: f64,
    /// Final tangent-gradient norm.
    pub gradient_norm: f64,
    /// Final smallest/largest product-metric eigenvalue ratio.
    pub metric_ratio: f64,
    /// Initial loss followed by each accepted iterate's loss.
    pub loss_history: Vec<f64>,
}
