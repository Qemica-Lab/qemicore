//! Complete heterogeneous optimization records; replay needs trusted controls.
use super::heterogeneous_factory::{Lane, Resources};
use serde::{Deserialize, Serialize};

pub use super::factory_optimization::Model;
pub use super::factory_optimization::Objective;

/// Explicit finite family for an additional heterogeneous physical scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "HeterogeneousOptimizationSpec")
)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Inclusive independent lane-count window within 1–4.
    pub factories: [u32; 2],
    /// Inclusive concatenation levels within 1–8; upper is the model ceiling.
    pub levels: [u32; 2],
    /// Inclusive odd lane-distance endpoints within 3–255.
    pub distances: [u32; 2],
    /// Inclusive odd data/ready-storage distance endpoints within 3–255.
    pub data_distances: [u32; 2],
    /// Whole-family limit within 1–4096; omission uses 4096, never a prefix.
    #[serde(default = "default_limit")]
    pub max_candidates: usize,
    /// Explicit primary selection objective.
    pub objective: Objective,
    /// Inclusive exact physical-qubit cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_qubits: Option<u64>,
    /// Inclusive upper-expectation cap in seconds, not a deadline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_expected_seconds: Option<f64>,
    /// Model controls; canonicalization materializes every default.
    #[serde(default)]
    pub model: Model,
}

fn default_limit() -> usize {
    4096
}

/// Complete resolved workload, noise law, schedule and declared search family.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "HeterogeneousOptimizationControls")
)]
pub struct Controls {
    /// Actual logical data register.
    pub logical_qubits: u64,
    /// Actual four-state Toffoli consumptions.
    pub toffolis: u64,
    /// Independent raw-state error probability.
    pub injection_error: f64,
    /// Modeled failure target, not an energy-error bound.
    pub target_failure: f64,
    /// Native concatenation ceiling.
    pub max_levels: u32,
    /// Native odd lane/data-distance ceiling.
    pub max_distance: u32,
    /// Consumption time in d-cycle steps per Toffoli.
    pub toffoli_steps: u32,
    /// Physical operation error probability.
    pub error_rate: f64,
    /// Syndrome-extraction cycle duration in seconds.
    pub cycle_seconds: f64,
    /// Surface-code threshold.
    pub threshold: f64,
    /// Surface-code logical-error prefactor.
    pub prefactor: f64,
    /// Inclusive independent-factory window, within 1–4.
    pub factories: [u32; 2],
    /// Inclusive concatenation-level window, within the native ceiling.
    pub levels: [u32; 2],
    /// Inclusive odd lane-distance endpoints, within the native ceiling.
    pub distances: [u32; 2],
    /// Inclusive odd data/ready-storage distance endpoints.
    pub data_distances: [u32; 2],
    /// Maximum complete family size; oversized families are refused.
    pub max_candidates: usize,
    /// Primary selection objective.
    pub objective: Objective,
    /// Inclusive integer physical-qubit cap; absence means no cap.
    pub max_qubits: Option<u64>,
    /// Inclusive upper-expectation cap in seconds, not a deadline.
    pub max_expected_seconds: Option<f64>,
}

/// Native disposition; failed targets retain their full evaluated costs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "HeterogeneousOptimizationOutcome")
)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Outcome {
    /// Meets the modeled failure target and optional resource caps.
    Feasible {
        /// Complete evaluated physical resources.
        resources: Resources,
    },
    /// Meets the modeled failure target but exceeds at least one cap.
    Limited {
        /// Complete evaluated physical resources.
        resources: Resources,
        /// Exact qubit cap exceeded.
        qubits: bool,
        /// Upper expected-time cap exceeded.
        expected_time: bool,
    },
    /// Evaluated scenario misses its modeled failure target.
    FailureTarget {
        /// Diagnostics are retained, not replaced by fabricated absence.
        resources: Resources,
    },
    /// Outside the below-threshold model; no physical costs invented.
    AboveThreshold,
}

/// One canonical coordinate, including requested lanes at zero/unavailable work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "HeterogeneousOptimizationCandidate")
)]
pub struct Candidate {
    /// Data/ready-state code distance.
    pub data_distance: u32,
    /// Increasing (distance, levels, states), preserving identical lane copies.
    pub lanes: Vec<Lane>,
    /// Actual target/cap disposition and all available costs.
    pub outcome: Outcome,
}

/// Full native decision. Additive parsing does not validate or authenticate it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "HeterogeneousOptimizationInfo")
)]
pub struct Info {
    /// Versioned complete-family policy.
    pub method: String,
    /// Workload, model and complete search family.
    pub controls: Controls,
    /// Full canonical history, never a selected or feasible-only prefix.
    pub candidates: Vec<Candidate>,
    /// Feasible minimum; absent only when the family is exhausted.
    pub selected: Option<usize>,
    /// Canonical first representatives of nondominated feasible pairs.
    pub frontier: Vec<usize>,
    /// Enumeration and physical/numerical scope.
    pub convention: String,
}

#[cfg(test)]
mod tests;
