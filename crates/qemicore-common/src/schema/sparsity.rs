//! Optional native coefficient sparsity profiles, not a modified Hamiltonian.
use serde::{Deserialize, Serialize};

/// Threshold and traversal controls for a molecular resource Hamiltonian.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SparsitySpec {
    /// One through 64 distinct finite nonnegative absolute thresholds, in Hartree.
    /// Omission uses the native profile grid; canonicalization sorts the list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thresholds_ha: Option<Vec<f64>>,
    /// Maximum n²+n⁴ ordered entries to visit; excludes factor reconstruction FLOPs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_entries: Option<u64>,
}

/// Counts and spatial-coefficient sums for one threshold and body order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SparsityCut {
    /// Threshold applied to unweighted spatial coefficients, in Hartree.
    pub threshold_ha: f64,
    /// Retained nonzero ordered coefficients (magnitude >= threshold).
    pub kept: u64,
    /// Discarded nonzero ordered coefficients (magnitude < threshold).
    pub discarded: u64,
    /// Retained unweighted spatial coefficient one-norm, in Hartree.
    pub kept_l1_ha: f64,
    /// Discarded unweighted spatial coefficient one-norm, in Hartree.
    pub discarded_l1_ha: f64,
}

/// Ordered one- or two-body coefficients, including symmetry duplicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SparsityChannel {
    /// Total ordered entries, including exact zeros.
    pub entries: u64,
    /// Nonzero entries; exact signed zeros are both excluded.
    pub nonzero: u64,
    /// Unweighted spatial coefficient one-norm, in Hartree.
    pub l1_ha: f64,
    /// Maximum magnitude of any coefficient, in Hartree.
    pub maximum_ha: f64,
    /// Threshold profiles in canonical order.
    pub cuts: Vec<SparsityCut>,
}

/// Analysis over the actual normal-ordered resource Hamiltonian.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SparsityInfo {
    /// Versioned mathematical and traversal convention.
    pub method: String,
    /// Materialized threshold and work controls.
    pub settings: SparsitySpec,
    /// Spatial orbitals in this full or selected active space.
    pub orbitals: usize,
    /// `dense-mo` or `factor-reconstructed-mo`, not a Pauli/oracle count.
    pub source: String,
    /// Normal-ordered h (core-folded when applicable), not T-prime.
    pub one_body: SparsityChannel,
    /// Chemists' integrals in the same ordered spatial-orbital basis.
    pub two_body: SparsityChannel,
    /// Twice the two discarded spatial sums, one value per threshold, in Hartree.
    /// A numerical triangle expression, not a rounded or physical error certificate.
    pub discarded_monomial_l1_ha: Vec<f64>,
    /// Interpretation, exclusions and the fact that no Hamiltonian was pruned.
    pub model: String,
}
