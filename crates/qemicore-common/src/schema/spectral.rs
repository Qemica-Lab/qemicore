//! Native spectral-sector resource diagnostics, separate from SCF/QPE energies.
use serde::{Deserialize, Serialize};

/// Opt-in iterative controls; omission resolves to the native solver defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpectralSpec {
    /// Number of low-energy roots. Omission or one uses the legacy single-root
    /// search; two through 64 opt into block iteration, subject to sector size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roots: Option<usize>,
    /// Absolute electronic eigenpair residual tolerance in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_tolerance_ha: Option<f64>,
    /// Maximum Ritz solves, 1 through 10000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<usize>,
    /// Retained subspace directions, 2 through 256, clamped to sector dimension.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_subspace: Option<usize>,
}

/// Stopping reason; residual convergence does not certify the global lowest root.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum SpectralStop {
    /// The freshly measured electronic residual meets the requested tolerance.
    ResidualConverged,
    /// The iteration ceiling was reached with an unconverged approximation.
    IterationLimit,
    /// No independent direction remained at working precision.
    SubspaceExhausted,
}

/// Small report over the actual full/active factors; wavefunctions stay in the
/// native Rust API rather than expanding molecular result documents by O(D).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SpectralInfo {
    /// Multi-root details; absent for legacy single-root iteration. Primary energy
    /// and residual fields below describe the first root; stop applies to all roots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roots: Option<SpectralRootsInfo>,
    /// Versioned numerical method and representation convention.
    pub method: String,
    /// Canonical controls that ran.
    pub settings: SpectralSpec,
    /// Spatial dimension of the supplied full/active Hamiltonian.
    pub orbitals: usize,
    /// Active alpha electrons, excluding folded core pairs.
    pub alpha_electrons: usize,
    /// Active beta electrons, excluding folded core pairs.
    pub beta_electrons: usize,
    /// Number of determinants in the selected sector.
    pub determinants: usize,
    /// Native spectral truncation threshold, shared with this resource request.
    pub factor_threshold: f64,
    /// Number of retained spectral factors.
    pub factor_rank: usize,
    /// Number of retained factor eigenvectors.
    pub factor_eigenvectors: usize,
    /// Electronic Ritz energy at fixed normal-ordered h, in Hartree.
    pub electronic_energy_ha: f64,
    /// Nuclear repulsion, added once after iteration, in Hartree.
    pub nuclear_repulsion_ha: f64,
    /// Already-folded electronic core constant, in Hartree.
    pub core_energy_ha: f64,
    /// Sum of the three energy components, in Hartree; not the SCF energy.
    pub total_energy_ha: f64,
    /// Fresh electronic `||Hc-Ec||`, not a physical/roundoff certificate.
    pub residual_norm_ha: f64,
    /// Completed Ritz solves.
    pub iterations: usize,
    /// Hamiltonian actions, including independently evaluated residuals.
    pub operator_applications: usize,
    /// Single-vector or retained-block restarts performed.
    pub restarts: usize,
    /// Dimension of the last Ritz subspace.
    pub subspace_dimension: usize,
    /// Whether that subspace spanned this sector, not a certified enclosure.
    pub full_sector_subspace: bool,
    /// Explicit numerical stopping reason.
    pub stop: SpectralStop,
    /// Representation, starting-vector and omitted-accuracy explanations.
    pub model: String,
}

/// Per-root scalar diagnostics; determinant coefficient vectors remain in Rust.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SpectralRootInfo {
    /// Electronic Ritz energy in Hartree.
    pub electronic_energy_ha: f64,
    /// Electronic energy plus the common nuclear and core constants, in Hartree.
    pub total_energy_ha: f64,
    /// Independently measured electronic eigenpair residual, in Hartree.
    pub residual_norm_ha: f64,
}

/// Native block solver diagnostics, separate from spin or global-root certification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SpectralRootsInfo {
    /// Versioned native block numerical convention.
    pub method: String,
    /// Roots in ascending electronic-energy order; no state/spin assignment is made.
    pub states: Vec<SpectralRootInfo>,
    /// Measured maximum absolute entry of `XᵀX-I`.
    pub orthogonality_error: f64,
    /// Coordinate expansion directions used after residual dependence.
    pub coordinate_completions: usize,
}
