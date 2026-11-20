//! Owned automatic-symmetry diagnostic data, not a validated native receipt.
//!
//! All result records accept additive fields. Deserialization does not verify
//! lineage, geometry, work accounting or completeness. Native production and
//! memory admission are provided by the native and workflow adapters. The optional
//! ordinary-job diagnostic uses these types without altering calculation geometry.
mod exact;
#[cfg(test)]
mod tests;
mod work;

pub use exact::ExactInteger;
pub use work::*;

use super::Settings;
use crate::{
    schema::cell::{CellOperation, CellSite},
    units::Length,
};
use serde::{Deserialize, Serialize};

/// Version mixed into a report's canonical content hash.
pub const SCHEMA: &str = "automatic-symmetry/0.1";

/// Complete history and decision from all six native stages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "AutomaticSymmetryReport"))]
pub struct Report {
    /// Report schema identifier, [`SCHEMA`] for this version.
    pub schema: String,
    /// Versioned native orchestration policy, distinct from the wire schema.
    pub method: String,
    /// Hash of the unchanged original crystal, not a fitted geometry.
    pub source_crystal_hash: String,
    /// All physical and work controls; excludes resource workspace quota.
    pub settings: Settings,
    /// Every original translation frame, including exact rejections.
    pub frames: Vec<Frame>,
    /// Every original fitted donor, in the native evidence order.
    pub donors: Vec<Index>,
    /// Faithful candidates in native selection order.
    pub candidates: Vec<Candidate>,
    /// Positions in `candidates`, not flattened original group indices.
    pub frontier: Vec<u64>,
    /// Complete ordered matrix, row-major in candidate source/target order.
    pub relations: Vec<Relation>,
    /// Complete selection outcome; only `Selected` contains geometry.
    pub decision: Decision,
    /// Actual stage counters, not limits or an estimated runtime.
    pub work: Work,
    /// Discovered action/group counts, before fitting or selection.
    pub counts: DiscoveryCounts,
}

/// Zero-based position in the original frame/group family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Index {
    /// Original translation-frame index, including rejected frames.
    pub frame: u64,
    /// Original group index within that frame, including rejected groups.
    pub group: u64,
}

/// Original translation-frame result and its complete fitting/evidence history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "AutomaticSymmetryReportFrame")
)]
pub struct Frame {
    /// Original index, also the position in `Report::frames`.
    pub index: u64,
    /// Either the supplied basis/groups or an exact frame rejection.
    pub outcome: FrameOutcome,
}

/// Accepted frames are not claims of maximal primitive reduction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum FrameOutcome {
    /// Complete primitive candidate family in this supplied frame.
    Groups {
        /// Exact supplied basis, also the coordinate frame for relation origins.
        basis: FrameBasis,
        /// All original groups, including affine collisions and unresolved fits.
        groups: Vec<Group>,
    },
    /// Exact translation-frame rejection; no fitting attempted in this frame.
    Rejected {
        /// Exact witness, not a floating-point physical-infeasibility claim.
        reason: FrameRejection,
    },
}

/// Rational supplied lattice and exact original-to-supplied coordinate map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FrameBasis {
    /// Row basis numerator in original lattice-vector coordinates.
    pub numerator: [[i64; 3]; 3],
    /// Positive denominator/translation multiplicity.
    pub multiplicity: u32,
    /// Integer map from original fractional to supplied fractional coordinates.
    pub coordinate_transform: [[i64; 3]; 3],
}

/// Exact obstruction to constructing one supplied translation frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum FrameRejection {
    /// Translation order does not divide the number of observations.
    SiteCount {
        /// Original number of observations.
        site_count: u64,
        /// Exact translation-group order.
        translation_order: u64,
    },
    /// Distinct lifted operations induce the same fractional translation.
    DuplicateTranslation {
        /// First original operation position.
        first_operation: u64,
        /// Second original operation position.
        second_operation: u64,
        /// Reduced residue of the duplicate translation.
        residue: [i64; 3],
        /// Positive common residue denominator.
        denominator: u32,
    },
}

/// Distinct lifted operations with identical fractional affine action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AffineCollision {
    /// First original group-operation position.
    pub first_operation: u64,
    /// Second original group-operation position.
    pub second_operation: u64,
    /// Reduced translation residue shared by the two operations.
    pub residue: [i64; 3],
    /// Positive common residue denominator.
    pub denominator: u32,
}

/// Original outcome and subsequent evidence are retained independently.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Group {
    /// Original local group index, including affine collisions.
    pub index: u64,
    /// Unchanged original fitting outcome, even if later donor checks succeed.
    pub fit: FitOutcome,
    /// Actual original-fit canonicalization work, absent for exact rejection.
    pub canonical_work: Option<CanonicalWork>,
    /// Actual constraint generation work, absent for exact rejection.
    pub constraint_work: Option<ConstraintWork>,
    /// Complete cross-validation against this target group.
    pub cross_validation: CrossEvidence,
}

/// Original fitting history, never relabelled by later validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum FitOutcome {
    /// Original successful fit summarized without cloning all donor geometries.
    Fitted {
        /// Fitted donor in original-source representation.
        fitted_source_hash: String,
        /// Independently validated supplied primitive representation.
        supplied_primitive_hash: String,
        /// Actual iteration and physical checks for this original attempt.
        diagnostics: FitDiagnostics,
    },
    /// Iteration exhaustion, not a proof of physical infeasibility.
    Unresolved {
        /// Affine candidates actually checked.
        iterations: u32,
        /// Actual resolver products spent on this attempt.
        products: u64,
    },
    /// Exact nonfaithful affine action.
    Rejected {
        /// Exact duplicate-operation witness.
        collision: AffineCollision,
    },
}

/// Actual physical validation metrics; all lengths are in Bohr.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhysicalDiagnostics {
    /// Actual lifted-resolution products for this validation.
    pub products: u64,
    /// Largest absolute original-source principal strain.
    pub principal_strain: f64,
    /// Largest movement among all original observations.
    pub max_site_displacement_bohr: Length,
    /// Largest original-to-supplied-primitive transport residual.
    pub transport_residual_bohr: Length,
    /// Largest supplied-primitive site/image residual.
    pub site_residual_bohr: Length,
    /// Largest supplied-primitive translation-product residual.
    pub product_residual_bohr: Length,
}

/// Original iterative fit diagnostics, distinct from noniterative validation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FitDiagnostics {
    /// Actual affine candidate on which validation succeeded.
    pub iterations: u32,
    /// Actual physical checks, without invented validation iterations.
    pub physical: PhysicalDiagnostics,
}

/// Complete evidence for one original target group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CrossEvidence {
    /// One entry for every original donor, including non-validation.
    Checks {
        /// Actual target canonicalization work, if performed.
        canonical_work: Option<CanonicalWork>,
        /// Native donor order; target is the enclosing frame/group index.
        checks: Vec<Check>,
    },
    /// Exact rejection, distinct from an empty donor set.
    Rejected {
        /// Original nonfaithful-action witness.
        collision: AffineCollision,
    },
}

/// Evidence for one donor against the enclosing original target group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Check {
    /// Unchanged donor independently validates this target.
    Validated {
        /// Original fitted donor index.
        donor: Index,
        /// Unchanged donor in original-source representation.
        fitted_source_hash: String,
        /// Target supplied-primitive representation hash.
        supplied_primitive_hash: String,
        /// Unwrapped target-frame affine cochain origin, not an exact relation origin.
        origin: [f64; 3],
        /// Actual independent physical checks.
        diagnostics: PhysicalDiagnostics,
    },
    /// This donor did not validate; no statement about another possible fit.
    NotValidated {
        /// Original fitted donor index.
        donor: Index,
        /// Actual validation resolver products.
        products: u64,
    },
}

/// Faithful candidate with witness-backed strict-supergroup domination metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "AutomaticSymmetryReportCandidate")
)]
pub struct Candidate {
    /// Original frame/group index.
    pub index: Index,
    /// Whether at least one unchanged original donor validates this target.
    pub witnessed: bool,
    /// Original index of a witnessed strict supergroup, if one dominates it.
    pub dominated_by: Option<Index>,
}

/// One exact directional infinite-group relation, not physical equivalence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Relation {
    /// Source position in `Report::candidates`; its frame defines origin coordinates.
    pub source_candidate: u64,
    /// Target position in `Report::candidates`.
    pub target_candidate: u64,
    /// Completed algebraic outcome; resource failures are not represented as absence.
    pub outcome: ContainmentOutcome,
    /// Exact index when included, absent otherwise.
    pub group_index: Option<u64>,
    /// Actual work for this single comparison.
    pub work: ContainmentWork,
}

/// Exact comparison outcome in the source candidate's supplied coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ContainmentOutcome {
    /// A source full-translation generator is outside the target lattice.
    LatticeNotIncluded,
    /// A source point rotation is absent from the transported target.
    RotationNotIncluded,
    /// Completed exact origin search, including an exact absence result.
    OriginSearch {
        /// Exact subtract-from-source origin, absent if no such origin exists.
        included_at: Option<ExactOrigin>,
        /// Rank of exact origin constraints.
        constraint_rank: u64,
        /// Actual tested origin candidates.
        candidates: u64,
        /// Actual input-separation and matching pairs.
        pair_tests: u64,
    },
}

/// Reduced exact origin in the relation source's supplied basis, not donor basis.
///
/// Native producers guarantee nonnegative numerators below a positive denominator
/// and jointly reduced values. Data-only deserialization does not revalidate this.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ExactOrigin {
    /// Three exact numerators, each encoded as a decimal string.
    pub numerators: [ExactInteger; 3],
    /// Positive common denominator encoded as a decimal string.
    pub denominator: ExactInteger,
}

/// Full selection outcome, with no lower-symmetry fallback for unresolved cases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "AutomaticSymmetryReportDecision")
)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Decision {
    /// No faithful candidates remain after exact rejections.
    NoCandidates,
    /// At least one undominated candidate lacks a physical witness.
    Unresolved,
    /// Witnessed frontier contains inequivalent maximal groups.
    AmbiguousGroups,
    /// Equivalent maximal groups do not share one common unchanged donor.
    AmbiguousWitnesses,
    /// A common donor witnesses the selected target; no nearest-fit claim.
    Selected {
        /// The sole displayed geometry pair and complete selected transport.
        witness: Box<Selected>,
    },
}

/// Selected diagnostic geometry and operations, never Ewald calculation inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Selected {
    /// Original selected target group.
    pub target: Index,
    /// Original unchanged fitted donor.
    pub donor: Index,
    /// Donor geometry in original-source representation, without refitting/wrapping.
    pub fitted_source: Geometry,
    /// Independently validated target supplied-primitive representation.
    pub supplied_primitive: Geometry,
    /// One fractional correction per original observation, in original coordinates.
    pub fractional_corrections: Vec<[f64; 3]>,
    /// Target-frame transport for every original observation.
    pub frame: FrameTransport,
    /// Operations in original target-group member order.
    pub operations: Vec<CellOperation>,
    /// Explicit operation coordinate convention; never the original Ewald basis.
    pub operation_basis: OperationBasis,
    /// Hash naming the selected supplied-primitive geometry used by operations.
    pub operation_geometry_hash: String,
    /// Target-frame unwrapped affine cochain origin, not a containment origin.
    pub origin: [f64; 3],
    /// Actual donor-against-target physical validation.
    pub diagnostics: PhysicalDiagnostics,
}

/// The basis of selected fractional rotations and translations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum OperationBasis {
    /// Selected target supplied primitive; may still contain extra translations.
    SelectedSuppliedPrimitive,
}

/// Explicit owned crystal representation without calculation charges or forces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "AutomaticSymmetryReportGeometry")
)]
pub struct Geometry {
    /// Hash of this exact native crystal representation.
    pub crystal_hash: String,
    /// Ordered Cartesian lattice vectors in Bohr.
    pub vectors_bohr: [[Length; 3]; 3],
    /// Periodicity along the stored lattice vectors.
    pub periodic: [bool; 3],
    /// Stored ordered sites; not wrapped or sorted by the report.
    pub sites: Vec<CellSite>,
}

/// All-observation transport to the selected target's supplied primitive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FrameTransport {
    /// Exact supplied-basis construction.
    pub basis: FrameBasis,
    /// Original observation chosen for each supplied-primitive site.
    pub representatives: Vec<u64>,
    /// Supplied-primitive site index for every original observation.
    pub mapping: Vec<u64>,
    /// Integer primitive image for every original observation.
    pub images: Vec<[i64; 3]>,
}
