//! Retained nuclear finite-difference provenance; no derivative certificate.
//!
//! Additive result types. Readers accept unknown fields; numerical validity,
//! bounded admission and native-replay validation belong to the workflow.
use super::{
    interaction::InteractionInfo,
    result::{CorrelationInfo, Diagnostics, Energies},
};
use crate::error::Warning;
use serde::{Deserialize, Serialize};

/// Exact ordered nuclear geometry, independent of source geometry text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionNuclearGeometry")
)]
pub struct Geometry {
    /// Atomic numbers in input order.
    pub atomic_numbers: Vec<u32>,
    /// Cartesian coordinates in Bohr, in the same order.
    pub positions_bohr: Vec<[f64; 3]>,
    /// Total molecular charge.
    pub charge: i32,
    /// Spin multiplicity.
    pub multiplicity: u32,
}

/// Actual native energy and source at one displacement, not a fabricated job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Payload {
    /// Zero-based atom index.
    pub atom: usize,
    /// Cartesian axis, zero through two.
    pub axis: usize,
    /// True for the plus displacement; it precedes the minus displacement.
    pub positive: bool,
    /// Actual geometry used to rebuild the basis and interaction.
    pub geometry: Geometry,
    /// Complete differentiated energy, including requested correlation.
    pub energy: Energies,
    /// Actual frozen-core/FNO and correlation diagnostics, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation: Option<CorrelationInfo>,
    /// Actual native reference diagnostics.
    pub diagnostics: Diagnostics,
    /// Native warnings at this displacement, not omitted success assumptions.
    pub warnings: Vec<Warning>,
    /// Actual explicit/rank-selected source; no primary-job property binding.
    pub source: Box<InteractionInfo>,
    /// Native full reference convention.
    pub reference: String,
    /// Actual full reference density/overlap binding.
    pub density_hash: String,
}

/// One bounded native displacement and its typed-payload binding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Record {
    /// Ordered geometry, energy, diagnostics and source payload.
    pub payload: Payload,
    /// Versioned bounded typed-JSON hash of the entire payload.
    pub hash: String,
}

/// Complete stencil accompanying a retained finite-difference gradient.
/// Hashes establish internal binding; independent native replay is still needed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionNuclearJournal")
)]
pub struct Journal {
    /// Versioned native wire and central-difference convention.
    pub convention: String,
    /// Actual canonical primary job, never an invented displaced request.
    pub primary_request_hash: String,
    /// Primary energy, correlation, diagnostics and source binding.
    pub primary_payload_hash: String,
    /// Exact original geometry in Bohr.
    pub primary_geometry: Geometry,
    /// Exactly six records per atom in atom/axis/plus-minus order.
    pub records: Vec<Record>,
    /// Binding of primary provenance, ordered records, gradient and limitations.
    pub report_hash: String,
    /// Explicit exclusions of root/branch continuity and physical accuracy.
    pub limitations: String,
}
