//! Opt-in Bader grid convergence controls and additive comparison evidence.
use crate::QError;
use serde::{Deserialize, Serialize};

/// Explicit numerical controls, not certified charge-accuracy targets.
/// The initial grid and association radius remain in `task.bader`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BaderConvergenceSpec {
    /// Maximum independent atom-resolved charge/spin change, in electrons.
    pub population_tolerance: f64,
    /// Maximum raw electron/spin count and partition discrepancy, in electrons.
    pub count_tolerance: f64,
    /// Initial-spacing cells added on both sides of each axis per round.
    pub expansion_cells: usize,
    /// Maximum complete four-grid rounds, in 1..=8.
    pub max_rounds: usize,
    /// Consecutive passing rounds required, in 1..=max_rounds.
    pub consecutive_rounds: usize,
}

/// Recorded controls. Unlike strict request controls, additive result fields
/// must remain readable by older consumers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BaderConvergenceControls {
    /// Requested atomic charge/spin-change tolerance, in electrons.
    pub population_tolerance: f64,
    /// Requested raw-count/partition tolerance, in electrons.
    pub count_tolerance: f64,
    /// Initial-spacing cells added per side and round.
    pub expansion_cells: usize,
    /// Maximum requested complete rounds.
    pub max_rounds: usize,
    /// Required consecutive passing rounds.
    pub consecutive_rounds: usize,
}

impl From<BaderConvergenceSpec> for BaderConvergenceControls {
    fn from(value: BaderConvergenceSpec) -> Self {
        Self {
            population_tolerance: value.population_tolerance,
            count_tolerance: value.count_tolerance,
            expansion_cells: value.expansion_cells,
            max_rounds: value.max_rounds,
            consecutive_rounds: value.consecutive_rounds,
        }
    }
}

/// Why the controller stopped; numerical or cancellation failures are errors,
/// never successful partial analyses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", content = "error", rename_all = "snake_case")]
pub enum BaderConvergenceStop {
    /// Required consecutive independent comparisons passed.
    Converged,
    /// Requested rounds were exhausted without convergence.
    RoundLimit,
    /// A subsequent complete comparison exceeds the native grid domain.
    GridLimit(QError),
}

/// Compact raw evidence for one grid, without duplicating basin reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BaderConvergenceSample {
    /// Physical outer half-cell faces in Bohr, not sample-center endpoints.
    pub bounds_bohr: [[f64; 3]; 2],
    /// Actual isotropic step in Bohr.
    pub spacing_bohr: f64,
    /// Grid dimensions, third axis fastest.
    pub counts: [usize; 3],
    /// Atomic charges; unresolved associations remain null.
    pub charges: Vec<Option<f64>>,
    /// Optional atom-ordered alpha-minus-beta populations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<Vec<Option<f64>>>,
    /// Signed integrated-minus-expected electron count.
    pub electron_difference: f64,
    /// Signed integrated-minus-expected spin count when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_difference: Option<f64>,
    /// Sum of basin populations minus the grid density integral.
    pub partition_difference: f64,
    /// Raw electrons in basins without accepted atomic assignment.
    pub unassigned_electrons: f64,
    /// Number of unresolved basins; any such basin prevents convergence.
    pub unassigned_basins: usize,
    /// Outermost-cell mass, a diagnostic and not a missing-tail bound.
    pub boundary_electrons: f64,
}

/// Maximal changes across both comparisons in each independent direction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BaderConvergenceChanges {
    /// Coarse/fine maximum at the two box extents.
    pub spacing: f64,
    /// Small/large-box maximum at the two spacings.
    pub extent: f64,
}

/// Complete four-corner evidence for a single round.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BaderConvergenceRound {
    /// Base, fine, expanded, fine-expanded, in that order.
    pub samples: [BaderConvergenceSample; 4],
    /// Null if any charge association is unresolved.
    pub charge_changes: Option<BaderConvergenceChanges>,
    /// Null if no spin was supplied or a spin association is unresolved.
    pub spin_changes: Option<BaderConvergenceChanges>,
    /// Every independent-change, count and association condition passed.
    pub passed: bool,
}

/// Numerical-stability evidence attached to the final fine-expanded report.
/// This is not a physical, continuum or per-atom error certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BaderConvergenceInfo {
    /// Versioned grid schedule and convergence policy.
    pub method: String,
    /// Exact explicit convergence controls used.
    pub settings: BaderConvergenceControls,
    /// Successful or explicitly nonconverged termination.
    pub stop: BaderConvergenceStop,
    /// Complete rounds in execution order; final report is the last corner.
    pub history: Vec<BaderConvergenceRound>,
}

#[cfg(test)]
mod tests {
    use super::{BaderConvergenceInfo, BaderConvergenceSpec, BaderConvergenceStop};

    #[test]
    fn explicit_controls_round_trip_and_reject_unknown_or_missing_fields() {
        let input = r#"{"population_tolerance":0.001,"count_tolerance":0.0001,"expansion_cells":2,"max_rounds":3,"consecutive_rounds":2}"#;
        let settings: BaderConvergenceSpec = serde_json::from_str(input).unwrap();
        assert_eq!(
            serde_json::from_str::<BaderConvergenceSpec>(
                &serde_json::to_string(&settings).unwrap()
            )
            .unwrap(),
            settings
        );
        assert_eq!(
            toml::from_str::<BaderConvergenceSpec>(&toml::to_string(&settings).unwrap()).unwrap(),
            settings
        );
        assert!(serde_json::from_str::<BaderConvergenceSpec>("{}").is_err());
        let unknown = input.replace("\"max_rounds\"", "\"max_iterations\"");
        assert!(serde_json::from_str::<BaderConvergenceSpec>(&unknown).is_err());
    }

    #[test]
    fn stop_reasons_and_additive_results_preserve_their_meaning() {
        let settings = BaderConvergenceSpec {
            population_tolerance: 0.001,
            count_tolerance: 0.0001,
            expansion_cells: 2,
            max_rounds: 3,
            consecutive_rounds: 2,
        };
        for stop in [
            BaderConvergenceStop::Converged,
            BaderConvergenceStop::RoundLimit,
            BaderConvergenceStop::GridLimit(crate::QError::InvalidInput {
                field: "grid".into(),
                message: "too large".into(),
            }),
        ] {
            let info = BaderConvergenceInfo {
                method: "test".into(),
                settings: settings.into(),
                stop,
                history: Vec::new(),
            };
            let mut value = serde_json::to_value(&info).unwrap();
            value["future_diagnostic"] = serde_json::json!(true);
            value["settings"]["future_control"] = serde_json::json!(true);
            assert_eq!(
                serde_json::from_value::<BaderConvergenceInfo>(value).unwrap(),
                info
            );
        }
    }
}
