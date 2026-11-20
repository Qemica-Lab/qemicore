//! Strict periodic refinement requests and additive complete history records.
use crate::{QError, units::Length};
use serde::{Deserialize, Serialize};

/// Optional request; every numerical control is explicit and identity-bearing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "PeriodicBaderConvergenceSpec")
)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Maximum site charge/spin range across all sixteen samples, in electrons.
    pub population_tolerance: f64,
    /// Maximum electron/spin integral and partition residuals, in electrons.
    pub count_tolerance: f64,
    /// Maximum site volume range and volume partition residual, in Bohr cubed.
    pub volume_tolerance_bohr3: f64,
    /// Maximum complete rounds in 1..=8.
    pub max_rounds: usize,
    /// Consecutive complete passing rounds in 1..=max_rounds.
    pub consecutive_rounds: usize,
}

/// Recorded controls accept additive fields, unlike strict request controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "PeriodicBaderConvergenceControls")
)]
pub struct Controls {
    /// Site charge/spin range tolerance, in electrons.
    pub population_tolerance: f64,
    /// Electron/spin count and partition tolerance, in electrons.
    pub count_tolerance: f64,
    /// Site volume range and volume partition tolerance, in Bohr cubed.
    pub volume_tolerance_bohr3: f64,
    /// Requested complete-round ceiling.
    pub max_rounds: usize,
    /// Required consecutive passing rounds.
    pub consecutive_rounds: usize,
}
impl From<Spec> for Controls {
    fn from(s: Spec) -> Self {
        Self {
            population_tolerance: s.population_tolerance,
            count_tolerance: s.count_tolerance,
            volume_tolerance_bohr3: s.volume_tolerance_bohr3,
            max_rounds: s.max_rounds,
            consecutive_rounds: s.consecutive_rounds,
        }
    }
}

/// Measured grid stability versus explicit nonconverged termination.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "PeriodicBaderConvergenceStop")
)]
#[serde(tag = "status", content = "error", rename_all = "snake_case")]
pub enum Stop {
    /// Required consecutive full comparisons passed; not physical certification.
    Converged,
    /// Complete requested schedule ended before enough consecutive passes.
    RoundLimit,
    /// A later complete round was outside the native grid domain.
    GridLimit(QError),
}

/// All evidence for one resolution/origin phase, without duplicate basin tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Sample {
    /// Actual Cartesian origin in Bohr.
    pub origin: [Length; 3],
    /// Ordered step lengths in Bohr (Cartesian spacing for legacy grids).
    pub spacing: [Length; 3],
    /// Actual Cartesian step vectors for Bravais geometry; omitted for legacy grids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<[[Length; 3]; 3]>,
    /// Ordered grid dimensions, third axis fastest.
    pub counts: [usize; 3],
    /// Bit a shifts axis a by half its step; masks run 1..7 then 0.
    pub phase_mask: usize,
    /// True for the doubled-count resolution.
    pub refined: bool,
    /// Explicit reference charge minus population; null on unresolved assignment.
    pub charges: Vec<Option<f64>>,
    /// Alpha-minus-beta site population when supplied; null on unresolved sites.
    pub spins: Option<Vec<Option<f64>>>,
    /// Site volume in Bohr cubed, preserving null assignments.
    pub volumes_bohr3: Vec<Option<f64>>,
    /// Integrated electrons minus the supplied orthonormal density trace.
    pub electron_difference: f64,
    /// Integrated spin minus the alpha-minus-beta trace when supplied.
    pub spin_difference: Option<f64>,
    /// Basin electron sum minus direct grid integral.
    pub partition_difference: f64,
    /// Basin spin sum minus direct grid spin integral when supplied.
    pub spin_partition_difference: Option<f64>,
    /// Basin volume sum minus grid volume in Bohr cubed.
    pub volume_difference_bohr3: f64,
    /// Raw electrons in unresolved basins, without renormalization.
    pub unassigned_electrons: f64,
    /// Unresolved basin count, even when their mass is negligible.
    pub unassigned_basins: usize,
    /// Complete native basin count for this sample.
    pub basins: usize,
}

/// Complete two-resolution/eight-phase evidence; incomplete rounds are invalid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Round {
    /// Coarse masks 1..7,0 followed by fine masks 1..7,0.
    pub samples: [Sample; 16],
    /// Maximum site-charge range; null if any assignment is unresolved.
    pub charge_range: Option<f64>,
    /// Maximum site-spin range; null without spin or on unresolved assignment.
    pub spin_range: Option<f64>,
    /// Maximum site-volume range, null on unresolved assignment.
    pub volume_range_bohr3: Option<f64>,
    /// All explicit numerical and assignment criteria passed.
    pub passed: bool,
}

/// Full native controller history attached to the final population report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "PeriodicBaderConvergenceInfo")
)]
pub struct Info {
    /// Native schedule, phase and stopping convention version.
    pub method: String,
    /// Exact requested tolerances and round limits.
    pub settings: Controls,
    /// Initial request grid; the main report carries the actual final grid.
    pub initial_counts: [usize; 3],
    /// Total matrix trace in the checked orthonormal plane-wave representation.
    pub expected_electrons: f64,
    /// Alpha-minus-beta trace when collinear matrices were supplied.
    pub expected_spin: Option<f64>,
    /// Explicit measured convergence or actual nonconverged stop.
    pub stop: Stop,
    /// Every complete round, preserving failed rounds and nullable assignments.
    pub history: Vec<Round>,
}
