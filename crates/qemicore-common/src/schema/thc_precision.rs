//! THC coefficient, orbital and flagged preparation diagnostics; integer strings.
use serde::{Deserialize, Serialize};

/// One fixed Hermitian contraction in the triangular THC sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Label {
    /// Corrected one-body eigenvector, ascending eigenvalue order.
    OneBody {
        /// Zero-based orbital label.
        orbital: usize,
    },
    /// Squared or symmetrized centered occupations of normalized leaves.
    Pair {
        /// First leaf, no larger than nu.
        mu: usize,
        /// Second leaf.
        nu: usize,
    },
}

/// A sampler row and its corresponding output-label coefficient diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcPrecisionBranch"))]
pub struct Branch {
    /// Operator label; one-body then lexicographic mu <= nu pairs, including zeros.
    pub label: Label,
    /// Signed original coefficient in Hartree.
    pub ideal: f64,
    /// Signed finite coefficient at unchanged ideal lambda, in Hartree.
    pub encoded: f64,
    /// Absolute coefficient difference in Hartree.
    pub error: f64,
    /// Canonical decimal u64 comparator threshold, without leading zeros.
    pub keep: String,
    /// Output label selected when the comparator does not keep this row.
    pub alternate: usize,
    /// Canonical decimal u128 count selecting this output, from all input rows.
    pub outcomes: String,
}

/// Complete coefficient witness for one THC encoding row, independent of fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcPrecisionInfo"))]
pub struct Info {
    /// Native coefficient model version.
    pub method: String,
    /// Shared logical-cost/alias-comparator width.
    pub coefficient_bits: u32,
    /// Number of spatial orbitals, determining the column-major witness shapes.
    pub orbitals: usize,
    /// All one-body and triangular core labels; zero labels remain present.
    pub branches: Vec<Branch>,
    /// Exact total outcomes, canonical decimal u128.
    pub denominator: String,
    /// Measured probability L1 error; the bound is the direct coefficient sum.
    pub probability_l1: f64,
    /// Column-major n by n ideal one-body orbital witness.
    pub one_body_orbitals: Vec<f64>,
    /// Column-major n by rank normalized leaves, with canonical zero-leaf dummies.
    pub leaf_orbitals: Vec<f64>,
    /// Sum of absolute coefficient changes in Hartree, included once in the budget.
    pub bound: f64,
    /// Binding of these diagnostics and ideal encoding costs/offsets; excludes
    /// this hash field. Consistency evidence, not authentication or chemistry replay.
    pub witness_hash: String,
    /// Fixed operator/offset convention and explicit remaining omissions.
    pub convention: String,
}

/// One adjacent-plane angle; the plane follows its array index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcPrecisionAngle"))]
pub struct Angle {
    /// Unquantized angle in radians.
    pub ideal: f64,
    /// Canonical signed decimal i128 turns numerator (including at 64 bits).
    pub numerator: String,
    /// Reconstructed dyadic-turn angle in radians.
    pub encoded: f64,
}

/// Complete independent orbital preparation witness; no joint basis repair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Orbital {
    /// Adjacent-plane angles in preparation order.
    pub angles: Vec<Angle>,
    /// Canonical normalized input column.
    pub ideal: Vec<f64>,
    /// Finite-angle column, not normalized or orthogonalized after rounding.
    pub encoded: Vec<f64>,
    /// Rank-one projector replacement bound.
    pub projector_bound: f64,
    /// Centered spin-summed occupation bound, twice the projector bound.
    pub occupation_bound: f64,
    /// Measured residual, not an outward-rounded enclosure.
    pub reconstruction_residual: f64,
}

/// One finite-weighted orbital-replacement contribution in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotationBranch {
    /// Same ordered label as the coefficient witness, including zeros.
    pub label: Label,
    /// Signed finite coefficient, not the ideal weight.
    pub encoded_weight: f64,
    /// Bound on replacing this contraction by its rounded-orbital counterpart.
    pub operator_bound: f64,
    /// Absolute finite weight times operator bound, in Hartree.
    pub bound: f64,
}

/// Opt-in THC coefficient-plus-rotation model, not a full accuracy certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotationInfo {
    /// Native rotation model version.
    pub method: String,
    /// Coefficient sampler register width.
    pub coefficient_bits: u32,
    /// Nearest-dyadic-turn angle register width.
    pub rotation_bits: u32,
    /// Corrected one-body columns in ascending eigenvalue order.
    pub one_body: Vec<Orbital>,
    /// All retained leaves, including canonical zero-leaf dummies.
    pub leaves: Vec<Orbital>,
    /// Contributions ordered like the coefficient witness.
    pub branches: Vec<RotationBranch>,
    /// Existing coefficient-only bound, not charged again.
    pub coefficient_bound: f64,
    /// Rotation-only bound; one separate Numeric budget term.
    pub rotation_bound: f64,
    /// Sum of coefficient and rotation bounds, in Hartree.
    pub combined_bound: f64,
    /// Binding to these diagnostics and the coefficient witness hash.
    pub witness_hash: String,
    /// Operator convention and exclusions.
    pub convention: String,
}

/// Actual finite uniform rotation and its flag amplitudes; no postselection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PreparationRegister {
    /// Spatial dimension and retained leaves of the padded label predicate.
    pub orbitals: usize,
    /// Leaf count, including zero leaves.
    pub rank: usize,
    /// Width of each of the two padded registers.
    pub register_bits: u32,
    /// Valid triangular/sentinel labels, including zero-weight labels.
    pub entries: usize,
    /// Explicit angle width, distinct from orbital rotation width.
    pub angle_bits: u32,
    /// Ideal one-round ancilla angle in radians.
    pub ideal_angle: f64,
    /// Canonical unsigned decimal u64 dyadic-turn numerator.
    pub numerator: String,
    /// Finite angle in radians.
    pub encoded_angle: f64,
    /// Aggregate amplitudes for the two rotation-ancilla states on success.
    pub good_amplitudes: [f64; 2],
    /// Aggregate amplitudes for the two rotation-ancilla states on failure.
    pub bad_amplitudes: [f64; 2],
    /// Raw squared failure-amplitude norm.
    pub failure_probability: f64,
    /// Raw squared success-amplitude norm; diagnostic, not model reweighting.
    pub raw_success_probability: f64,
    /// Absolute raw normalization residual; not an enclosure.
    pub normalization_residual: f64,
    /// Whether the layout density permits certainty in one ideal round.
    pub exact_target_reachable: bool,
}

/// One label's finite coefficient and its unconditioned successful weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PreparationBranch {
    /// Same ordered label as the coefficient and rotation witnesses.
    pub label: Label,
    /// Signed finite coefficient before flagged preparation, in Hartree.
    pub finite_weight: f64,
    /// Coefficient multiplied by 1-p_fail, not postselected or normalized.
    pub success_weight: f64,
}

/// Native THC coefficient/rotation/preparation composition at fixed scalar parts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PreparationInfo {
    /// Optional source-replayed enclosure; legacy point fields stay descriptive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enclosure: Option<super::thc_preparation_bound::Info>,
    /// Versioned native composition.
    pub method: String,
    /// Separately versioned explicit-width operation-count model.
    pub cost_method: String,
    /// Padded layout and finite rotation/flag witnesses.
    pub register: PreparationRegister,
    /// Real-arithmetic weight 1-p_fail, not the raw success norm.
    pub success_probability: f64,
    /// All labels and unconditioned successful weights, including zeros.
    pub branches: Vec<PreparationBranch>,
    /// Failure identity coefficient in Hartree, not absorbed into the scalar.
    pub failure_identity: f64,
    /// Existing coefficient-only bound; not included twice in the budget.
    pub coefficient_bound: f64,
    /// Existing orbital-only bound; not included twice in the budget.
    pub rotation_bound: f64,
    /// Preparation-only 2*lambda*p_fail bound in Hartree.
    pub preparation_bound: f64,
    /// Sum of coefficient, rotation and preparation bounds in Hartree.
    pub combined_bound: f64,
    /// Binding to prior point witnesses and diagnostics, excluding this hash
    /// and the separately source-replayed enclosure.
    pub witness_hash: String,
    /// Explicit model assumptions and remaining exclusions.
    pub convention: String,
}
