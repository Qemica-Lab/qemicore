//! The plan document: what a request would run, before it runs.
//!
//! A typed schema object like [`crate::schema::result::CalcResult`]: the
//! identity the job will carry, the level and rationale the result will
//! report, the basis size, and a memory verdict against a ceiling. Produced by
//! `qemicore_workflow::plan` and served by `qemicore plan`.

use serde::{Deserialize, Serialize};

use crate::schema::job::JobSpec;
use crate::schema::result::PlanInfo;
pub use crate::schema::version::PLAN_SCHEMA;

/// The plan for one request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlanDocument {
    /// Registered orbital/ECP pairing and physical/valence identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ecp: Option<super::ecp::EcpPlan>,
    /// Explicit primitive expansion and Hamiltonian identity for X2C jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x2c: Option<super::x2c::X2cPlan>,
    /// `plan/0.x`.
    pub schema: String,
    /// The run id the job will carry: the content hash of the canonical spec.
    pub run_id: String,
    /// Molecular formula.
    pub formula: String,
    /// The spec as it will run, every setting spelled out.
    pub spec: JobSpec,
    /// The level, its rationale, and the contract's accounting — the same
    /// block a result carries.
    pub plan: PlanInfo,
    /// The basis the job's largest rung runs in.
    pub basis: BasisNeed,
    /// What the two-electron representation will occupy.
    pub memory: MemoryNeed,
    /// A time estimate, when a cost model exists to give one.
    pub cost: CostEstimate,
    /// Benchmark applicability known before execution; passing a size or
    /// composition screen does not certify statistical coverage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calibration: Vec<crate::schema::error_term::CalibrationInfo>,
}

/// Basis-function counts of the largest rung.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisNeed {
    /// Orbital basis name, the largest rung of a ladder.
    pub name: String,
    /// Orbital basis functions.
    pub functions: usize,
    /// Auxiliary functions the Fock build's fit offers, for a fitted job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary_functions: Option<usize>,
}

/// Planned representation storage and admitted job workspaces against the ceiling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MemoryNeed {
    /// The Fock build the spec resolved to: `dense`, `df` or `direct`.
    pub fock: String,
    /// Bytes the exact `n⁴` array would take.
    pub dense_bytes: u64,
    /// Bytes the fitted tensor takes as the SCF holds it, for a fitted job:
    /// `naux · n(n+1)/2` doubles in triangular pair storage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_bytes: Option<u64>,
    /// Bytes for the chosen representation plus the job's planned workspaces.
    /// Direct Fock avoids the n^4 array, but still needs SCF reporting scratch.
    pub required_bytes: u64,
    /// The ceiling the plan was made against.
    pub ceiling_bytes: u64,
    /// Whether the chosen representation fits the ceiling. A correlated
    /// method after a direct SCF, or a resource estimate, still needs the
    /// dense array; `dense_fits` answers for those.
    pub fits: bool,
    /// Whether the exact array would fit.
    pub dense_fits: bool,
}

/// A time estimate at a stated confidence, or the reason there is none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum CostEstimate {
    /// Predicted wall time for one single-point energy at the resolved level,
    /// from the accuracy contract's cost model: a heuristic good to a factor
    /// of about three on the reference laptop, and a property of the problem
    /// rather than of the machine, so every machine predicts the same number.
    Predicted {
        /// Seconds.
        seconds: f64,
        /// The model in one line, with its constants and its claim.
        model: String,
        /// What the number is: always `"heuristic"` today.
        confidence: String,
    },
    /// No cost model exists yet; the field says so rather than guessing.
    NotYet {
        /// Why.
        not_yet: String,
    },
}
