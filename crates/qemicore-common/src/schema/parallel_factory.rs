//! Opt-in parallel-factory controls and additive expectation-model results.
use super::result::DistillationLevelInfo;
use serde::{Deserialize, Serialize};

/// Explicit parallel scenario; absent controls use native defaults on resolution.
/// Omission of the whole request preserves the original serial-only result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ParallelFactorySpec"))]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Number of independent recursive factories, required; 1 through 4.
    pub factories: u32,
    /// Raw independent state-error probability, separate from gate noise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub injection_error: Option<f64>,
    /// Modeled failure target; not a hardware accuracy certificate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_failure: Option<f64>,
    /// Inclusive concatenation-level ceiling, 1 through 8.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_levels: Option<u32>,
    /// Inclusive odd code-distance ceiling, 3 through 255.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<u32>,
    /// Positive consumption time per Toffoli in d-cycle steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub toffoli_steps: Option<u32>,
    /// Physical error probability per operation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_rate: Option<f64>,
    /// Positive syndrome-extraction cycle duration in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycle_seconds: Option<f64>,
    /// Surface-code threshold parameter in (0, 1].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// Surface-code logical-error prefactor in (0, 1].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefactor: Option<f64>,
}

/// Resolved model controls, recorded separately from strict request parsing.
/// Result readers accept additive future fields.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ParallelFactoryControls"))]
pub struct Controls {
    /// Number of independent recursive factories, required; 1 through 4.
    pub factories: u32,
    /// Raw independent state-error probability, separate from gate noise.
    pub injection_error: f64,
    /// Modeled failure target; not a hardware accuracy certificate.
    pub target_failure: f64,
    /// Inclusive concatenation-level ceiling, 1 through 8.
    pub max_levels: u32,
    /// Inclusive odd code-distance ceiling, 3 through 255.
    pub max_distance: u32,
    /// Positive consumption time per Toffoli in d-cycle steps.
    pub toffoli_steps: u32,
    /// Physical error probability per operation.
    pub error_rate: f64,
    /// Positive syndrome-extraction cycle duration in seconds.
    pub cycle_seconds: f64,
    /// Surface-code threshold parameter in (0, 1].
    pub threshold: f64,
    /// Surface-code logical-error prefactor in (0, 1].
    pub prefactor: f64,
}

impl Controls {
    /// Materialize every control into the canonical identity-bearing request.
    pub fn spec(self) -> Spec {
        Spec {
            factories: self.factories,
            injection_error: Some(self.injection_error),
            target_failure: Some(self.target_failure),
            max_levels: Some(self.max_levels),
            max_distance: Some(self.max_distance),
            toffoli_steps: Some(self.toffoli_steps),
            error_rate: Some(self.error_rate),
            cycle_seconds: Some(self.cycle_seconds),
            threshold: Some(self.threshold),
            prefactor: Some(self.prefactor),
        }
    }
}

/// Additional physical scenario for one encoding's actual logical resource counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ParallelFactoryInfo"))]
pub struct Info {
    /// Fully resolved controls, including requested count even for zero work.
    pub controls: Controls,
    /// Feasible expectation model or explicit unavailability.
    pub estimate: Estimate,
}

/// Lower/upper bounds on an expectation under the stated stochastic model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ExpectedBounds {
    /// Lower bound in real arithmetic, not a minimum possible realization.
    pub lower: f64,
    /// Upper bound in real arithmetic, not a deadline or tail quantile.
    pub upper: f64,
}

/// Single-output recursive preparation moments, shared by every factory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct LevelProfile {
    /// Ideal output error, acceptance and single-factory mean work/raw inputs.
    pub protocol: DistillationLevelInfo,
    /// Preparation-time variance in squared d-cycle steps.
    pub variance_steps_per_output: f64,
    /// Expected time to prepare four states at this level, in d-cycle steps.
    pub four_state_steps: ExpectedBounds,
}

/// Physical counts for the explicit non-overlapping parallel barrier scenario.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ParallelFactoryResources"))]
pub struct Resources {
    /// Active reusable factories; zero for a zero-Toffoli computation.
    pub factories: u32,
    /// Concatenation levels; zero for a zero-Toffoli computation.
    pub levels: u32,
    /// Odd common code distance; the legacy estimator picks the smallest feasible.
    pub distance: u32,
    /// Four consumed states per Toffoli, without padded/discarded outputs.
    pub t_states: u64,
    /// Algorithm register plus one shared Toffoli ancilla when needed.
    pub data_tiles: u64,
    /// Eleven tiles per active recursive factory.
    pub factory_tiles: u64,
    /// Fifteen tiles per non-leaf level per factory, plus four ready states.
    pub buffer_tiles: u64,
    /// All reserved tiles at 2d² physical qubits per tile; routing is excluded.
    pub total_qubits: u64,
    /// Expected full runtime bounds, in seconds.
    pub expected_seconds: ExpectedBounds,
    /// Expected preparation-only runtime bounds, in seconds.
    pub expected_factory_seconds: ExpectedBounds,
    /// Expected full syndrome-extraction cycle bounds, including idle time.
    pub expected_code_cycles: ExpectedBounds,
    /// Expected raw states used, including independent retries at every level.
    pub expected_raw_states: f64,
    /// Final ideal conditional state error, excluding circuit faults.
    pub output_error: f64,
    /// Consumed state count times the ideal conditional output error.
    pub magic_state_failure_estimate: f64,
    /// Tile-cycle noise model evaluated at the expected-time upper bound.
    pub logical_failure_upper_estimate: f64,
    /// Sum of modeled state and circuit contributions, not a hardware guarantee.
    pub total_failure_upper_estimate: f64,
    /// Requested failure target used for the bounded search.
    pub target_failure: f64,
    /// Preparation moments in ascending concatenation order.
    pub level_profiles: Vec<LevelProfile>,
}

/// A feasible model or an explicit refusal of the bounded search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Estimate {
    /// First feasible level and smallest odd distance for the specified model.
    Estimated {
        /// Physical resources and expectation bounds.
        resources: Resources,
        /// Complete scheduling/noise controls, assumptions and omissions.
        model: String,
    },
    /// Valid controls but no feasible machine within the stated search.
    Unavailable {
        /// Why no physical counts are reported.
        reason: String,
        /// Attempted scheduling/noise model and controls.
        model: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn request_round_trips_and_rejects_missing_or_unknown_controls() {
        let request: Spec = serde_json::from_value(json!({"factories":3})).unwrap();
        assert_eq!(request.factories, 3);
        assert_eq!(request.injection_error, None);
        let document = toml::to_string(&request).unwrap();
        assert_eq!(toml::from_str::<Spec>(&document).unwrap(), request);
        for value in [
            json!({}),
            json!({"factories":null}),
            json!({"factories":2,"unknown":1}),
        ] {
            assert!(serde_json::from_value::<Spec>(value).is_err());
        }
    }

    #[test]
    fn results_accept_additive_fields_in_controls_and_both_outcomes() {
        let controls = json!({"factories":2,"injection_error":0.001,"target_failure":0.01,
            "max_levels":3,"max_distance":255,"toffoli_steps":1,"error_rate":0.001,
            "cycle_seconds":0.000_001,"threshold":0.01,"prefactor":0.1,"future":true});
        let bounds = json!({"lower":0.0,"upper":0.0,"future":true});
        let resources = json!({"factories":0,"levels":0,"distance":3,"t_states":0,
            "data_tiles":1,"factory_tiles":0,"buffer_tiles":0,"total_qubits":18,
            "expected_seconds":bounds,"expected_factory_seconds":bounds,"expected_code_cycles":bounds,
            "expected_raw_states":0.0,"output_error":0.0,"magic_state_failure_estimate":0.0,
            "logical_failure_upper_estimate":0.0,"total_failure_upper_estimate":0.0,
            "target_failure":0.01,"level_profiles":[],"future":true});
        for estimate in [
            json!({"status":"estimated","resources":resources,"model":"test model","future":true}),
            json!({"status":"unavailable","reason":"test refusal","model":"test model","future":true}),
        ] {
            let info: Info = serde_json::from_value(
                json!({"controls":controls,"estimate":estimate,"future":true}),
            )
            .unwrap();
            let back: Info = serde_json::from_str(&serde_json::to_string(&info).unwrap()).unwrap();
            assert_eq!(back, info);
            assert_eq!(info.controls.spec().factories, 2);
        }
    }
}
