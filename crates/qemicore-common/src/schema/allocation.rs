//! Additive records for SF algorithmic-allowance allocation.
use serde::{Deserialize, Serialize};

pub mod enclosed;

/// Exhaustive search over an explicitly declared ordered-prefix/width family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SfAllocationInfo {
    /// Versioned native algorithm.
    pub method: String,
    /// Requested algorithmic allowance, Hartree; not complete chemical accuracy.
    pub target: f64,
    /// Inherited bounded factorization term, Hartree.
    pub fixed_bound: f64,
    /// Original factor count before the prefix search.
    pub reference_rank: usize,
    /// Inclusive minimum prefix rank.
    pub min_rank: usize,
    /// Inclusive actual maximum prefix rank.
    pub max_rank: usize,
    /// Inclusive minimum coefficient width.
    pub min_bits: u32,
    /// Inclusive maximum coefficient width.
    pub max_bits: u32,
    /// Actual preparation windows, present only for the preparation-aware search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<super::uniform_preparation::WindowInfo>,
    /// Every rank/width pair, in rank-major/width-major order.
    pub candidates: Vec<SfAllocationCandidate>,
    /// Zero-based chosen candidate; None explicitly means no feasible selection.
    pub selected: Option<usize>,
    /// Scope, target terms, restoration and deterministic comparison convention.
    pub convention: String,
}

/// One actual candidate's bounds, allocated phase precision and outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SfAllocationCandidate {
    /// Retained ordered-prefix rank.
    pub rank: usize,
    /// Root/conditional coefficient keep bits.
    pub coefficient_bits: u32,
    /// Actual SF normalization, Hartree.
    pub lambda: f64,
    /// Discarded-factor bound, Hartree.
    pub discarded_bound: f64,
    /// Fixed-T-prime normal-ordering shift, Hartree.
    pub one_body_bound: f64,
    /// Finite-coefficient bound, Hartree.
    pub coefficient_bound: f64,
    /// Actual preparation widths and extra bound, if included in this search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<super::uniform_preparation::AllocationInfo>,
    /// Fixed + discarded + one-body + coefficient + optional uniform, in that order, Hartree.
    pub non_qpe_bound: f64,
    /// Positive phase allowance, Hartree; absent if exhausted.
    pub qpe_precision: Option<f64>,
    /// feasible, allowance_exhausted or cost_unavailable. A string allows older
    /// document readers to retain new outcomes; current cache checks are strict.
    pub outcome: String,
    /// Actual logical counts, present only for feasible candidates.
    pub counts: Option<SfAllocationCounts>,
}

/// Compact logical counts for one candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SfAllocationCounts {
    /// Toffolis per walk step.
    pub toffolis_per_step: u64,
    /// QPE walk steps.
    pub steps: u64,
    /// Total modeled Toffolis.
    pub toffolis: u64,
    /// Logical qubits, including ancillas and phase control.
    pub logical_qubits: u64,
    /// Equal-superposition preparation width from the existing cost model.
    pub preparation_rotation_bits: u32,
}
