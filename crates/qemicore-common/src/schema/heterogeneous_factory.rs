//! Additive heterogeneous barrier values. Parsing is not physical validation.
use super::parallel_factory::{ExpectedBounds, LevelProfile};
use serde::{Deserialize, Serialize};

/// One independent serial-recursive lane, assigned a positive share of a barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Lane {
    /// Odd distance, 3 through the model ceiling.
    pub distance: u32,
    /// Concatenation level, 1 through the model ceiling; no level search.
    pub levels: u32,
    /// Number of accepted states this lane supplies per Toffoli, 1–4.
    pub states: u32,
}

/// Physical contribution of an active lane; absent for zero work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct LaneResources {
    /// Explicit canonical lane controls.
    pub lane: Lane,
    /// Complete native retry moments in d-cycle steps. The auxiliary four-state
    /// profile bounds use one lane; actual assignment is costed below in cycles.
    pub profiles: Vec<LevelProfile>,
    /// Eleven block tiles plus fifteen intermediate tiles per non-leaf level.
    pub tiles: u64,
    /// Physical qubits at this lane's distance.
    pub qubits: u64,
    /// Mean preparation cycles for the assigned states in one barrier.
    pub mean_cycles_per_barrier: f64,
    /// Variance of assigned preparation cycles in one barrier.
    pub variance_cycles_per_barrier: f64,
    /// Accepted states supplied across the entire workload.
    pub t_states: u64,
    /// Expected raw input states across the entire workload.
    pub expected_raw_states: f64,
    /// Ideal accepted-output union contribution across the entire workload.
    pub magic_state_failure_estimate: f64,
    /// Own-distance fault contribution during the entire upper expected time.
    pub logical_failure_upper_estimate: f64,
}

/// Counts for an evaluated explicit scenario, even when its target is missed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "HeterogeneousFactoryResources")
)]
pub struct Resources {
    /// Logical data plus active shared ancilla (ready storage is separate).
    pub data_tiles: u64,
    /// Four ready-state tiles at the data distance, or zero at zero work.
    pub ready_tiles: u64,
    /// Data, ancilla and ready storage physical qubits.
    pub data_and_ready_qubits: u64,
    /// Complete active lane contributions in canonical order.
    pub lanes: Vec<LaneResources>,
    /// Exact total physical qubits.
    pub total_qubits: u64,
    /// Exact accepted state count.
    pub t_states: u64,
    /// Expected raw injection count.
    pub expected_raw_states: f64,
    /// Expected total factory barrier cycles, excluding consumption.
    pub expected_factory_cycles: ExpectedBounds,
    /// Expected total duration including consumption, in code cycles.
    pub expected_code_cycles: ExpectedBounds,
    /// Same expectation bounds in seconds.
    pub expected_seconds: ExpectedBounds,
    /// Data/ancilla/ready-storage fault estimate, including all waiting.
    pub data_logical_failure_upper_estimate: f64,
    /// Sum of ideal lane accepted-output error contributions.
    pub magic_state_failure_estimate: f64,
    /// Data and all lane physical fault contributions.
    pub logical_failure_upper_estimate: f64,
    /// Sum of ideal state and phenomenological physical errors.
    pub total_failure_upper_estimate: f64,
    /// Whether the explicit scenario meets its modeled target, not hardware
    /// certification and not an instruction to search a different layout.
    pub meets_target: bool,
}
