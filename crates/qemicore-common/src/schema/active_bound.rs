//! Public finite-input active-space enclosure, not total chemical uncertainty.
use serde::{Deserialize, Serialize};

/// Public source binding of the actual native finite-angle THC operator.
pub const THC_METHOD: &str = "native-job-finite-table-angle-thc-enclosure/1";
/// Public binding of an actual retained transported THC view, without a new fit.
pub const THC_RETAINED_METHOD: &str = "native-job-retained-finite-table-angle-thc-enclosure/1";
/// Scope of the retained-view comparison and its original-source composition.
pub const THC_RETAINED_MODEL: &str = "Actual live transported retained THC view with exact triangular-alias probabilities, independently prepared integer-turn orbitals, point lambda and actual restored scalar, compared against the job's actual final active h/factors and separate core/nuclear constants. No refit or fabricated MO-fit diagnostic. Reconstruction/control generation, coefficients, angles, normal ordering and restoration enter one bound; legacy coefficient/rotation diagnostics are descriptive, not extra terms. The explicit combined correction outward-adds original AO/retained source, active comparison and finite THC discrepancy once in the same particle sector. Ordinary aggregate budget summation is not an enclosure. Earlier AO generation, physical orthonormality, basis/physical accuracy and omitted sectors remain unestimated. Uniform/spin/pair-order/SELECT operations are ideal; synthesis and QPE are not certified. Full native source replay is mandatory.";
/// Scope of the combined correction; legacy diagnostics are not additional terms.
pub const THC_MODEL: &str = "Actual selected native THC fit with exact integer triangular-alias probabilities and independently prepared integer-turn projectors at the reported widths, point lambda and restored total, compared directly against this job's original final active h/factors and separate core/nuclear constants. Fitting, numerical control generation, coefficients, angles, normal ordering and restoration are enclosed together once. Legacy fit/coefficient/rotation diagnostics are descriptive, not additional budget terms. The explicit combined correction about the finite THC operator's lowest eigenvalue outward-adds AO source, active comparison and THC discrepancy in the reported common particle sector; ordinary aggregate budget summation is not an enclosure. Earlier AO integral generation/screening, physical orthonormality, basis/physical accuracy and omitted sectors remain unestimated. Uniform/spin/pair-order/SELECT operations are ideal; synthesis and QPE are not certified. Cache reuse requires full native source replay.";

/// Typed finite THC evidence, authenticated only by complete native job replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ThcOperatorBound {
    /// Public binding convention.
    pub method: String,
    /// Native operator convention.
    pub native_method: String,
    /// Explicit coverage and omissions.
    pub model: String,
    /// Active spatial dimension.
    pub orbitals: usize,
    /// Original final active pair-factor count.
    pub factors: usize,
    /// Actual selected leaf count.
    pub leaves: usize,
    /// Triangular alias keep width.
    pub coefficient_bits: u32,
    /// Explicit integer-turn orbital width.
    pub rotation_bits: u32,
    /// Native cost-generation input, not an enclosed QPE error.
    pub qpe_precision_ha: f64,
    /// Actual fixed point normalization.
    pub lambda_ha: f64,
    /// Separate original electronic/core scalar.
    pub reference_scalar_ha: f64,
    /// Separate common nuclear scalar.
    pub common_scalar_ha: f64,
    /// Actual reported scalar restoration.
    pub restored_total_ha: f64,
    /// Enclosed scalar discrepancy.
    pub scalar_upper_ha: f64,
    /// Enclosed one-body norm contribution including spin multiplicity.
    pub one_body_upper_ha: f64,
    /// Enclosed two-body contribution including spin/prefactor multiplicity.
    pub two_body_upper_ha: f64,
    /// Outward operator norm and symmetric eigenvalue-shift bound.
    pub operator_norm_upper_ha: f64,
    /// Outward AO/active/THC lower correction magnitude.
    pub combined_minus_ha: f64,
    /// Outward AO/active/THC upper correction magnitude.
    pub combined_plus_ha: f64,
}

/// Public binding of actual finite DF tables, integer angles and restoration.
pub const DF_METHOD: &str = "native-job-finite-table-angle-df-enclosure/1";
/// Scope of the combined DF representation correction, not circuit accuracy.
pub const DF_MODEL: &str = "Actual native truncated DF with exact integer alias probabilities and independently prepared integer-turn orbital projectors at the reported threshold, widths, point lambda and restored total, compared against this job's original final active h/factors and exact separate core/nuclear constants. Truncation, numerical eigensystem/control generation, coefficient, angle, normal-ordering and restoration discrepancies are included together exactly once; legacy diagnostics are descriptive, not additional budget terms. The explicit combined correction about the finite DF operator's lowest eigenvalue outward-adds AO source, active comparison and DF discrepancy in the reported common particle sector. Ordinary aggregate budget summation is not an enclosure. Earlier AO integral generation/screening, physical orthonormality, basis/physical accuracy and omitted sectors remain unestimated; uniform/spin/SELECT/reflection operations are ideal, not synthesis or QPE accuracy. Cache reuse requires full native source replay.";

/// Actual finite DF binding; wire declarations require native replay authentication.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfOperatorBound {
    /// Public source binding convention.
    pub method: String,
    /// Native finite-table/angle convention.
    pub native_method: String,
    /// Explicit scope and omissions.
    pub model: String,
    /// Active spatial dimension.
    pub orbitals: usize,
    /// Actual final reference pair-factor count before C41 truncation.
    pub factors: usize,
    /// Actual retained nonempty DF factor count.
    pub retained_factors: usize,
    /// Actual retained factor orbital count.
    pub eigenvectors: usize,
    /// Native C41 threshold in Hartree.
    pub threshold_ha: f64,
    /// Root and conditional keep width.
    pub coefficient_bits: u32,
    /// Explicit integer-turn angle width.
    pub rotation_bits: u32,
    /// Actual point normalization in Hartree.
    pub lambda_ha: f64,
    /// Separate reference electronic/core scalar.
    pub reference_scalar_ha: f64,
    /// Separate common nuclear scalar.
    pub common_scalar_ha: f64,
    /// Actual reported restoration, not an ideal recentering.
    pub restored_total_ha: f64,
    /// Enclosed absolute scalar discrepancy.
    pub scalar_upper_ha: f64,
    /// Enclosed one-body norm contribution with spin multiplicity.
    pub one_body_upper_ha: f64,
    /// Enclosed two-body norm contribution with spin/prefactor multiplicity.
    pub two_body_upper_ha: f64,
    /// Outward DF discrepancy norm and symmetric eigenvalue-shift bound.
    pub operator_norm_upper_ha: f64,
    /// Outward-composed AO/active/DF lower correction magnitude.
    pub combined_minus_ha: f64,
    /// Outward-composed AO/active/DF upper correction magnitude.
    pub combined_plus_ha: f64,
}

/// Public binding of actual finite SF tables and scalar restoration.
pub const SF_METHOD: &str = "native-job-finite-table-sf-enclosure/1";
/// Scope of the row-specific bound, not a full compiled-circuit certificate.
pub const SF_MODEL: &str = "Actual native integer-count nested SF tables at the reported keep width and point lambda, with actual supplied T-prime and reported restored total, compared against this job's final normal-ordered active h/factors and exact separate core/nuclear constants. Scalar, coefficient and normal-ordering discrepancies are included together exactly once. The explicit combined correction about the finite SF operator's lowest eigenvalue outward-adds the AO source residual, active comparison and SF discrepancy in the reported common particle sector. Ordinary aggregate budget summation is not an enclosure. Earlier AO integral generation/screening, physical orthonormality, basis/physical accuracy and omitted sectors remain unestimated; ideal uniform/spin/swap/SELECT/reflection operations are assumed, not synthesis or QPE accuracy. Cache reuse requires full native source replay.";

/// Authenticated only through native job replay; declarations are not proof.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SfOperatorBound {
    /// Public source binding convention.
    pub method: String,
    /// Native finite-table enclosure convention.
    pub native_method: String,
    /// Explicit scope and omissions.
    pub model: String,
    /// Actual spatial dimension.
    pub orbitals: usize,
    /// Actual post-recompression factor count.
    pub factors: usize,
    /// Original count when a strict prefix is encoded; otherwise equals factors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_factors: Option<usize>,
    /// Actual root and conditional keep-register width.
    pub coefficient_bits: u32,
    /// Actual point normalization, in Hartree.
    pub lambda_ha: f64,
    /// Electronic/core scalar of the reference model.
    pub reference_scalar_ha: f64,
    /// Separate common nuclear constant; not pre-summed with the reference scalar.
    pub common_scalar_ha: f64,
    /// Actual reported binary64 restoration, not an ideal recentering.
    pub restored_total_ha: f64,
    /// Enclosed absolute scalar discrepancy.
    pub scalar_upper_ha: f64,
    /// Enclosed one-body contribution including spin multiplicity.
    pub one_body_upper_ha: f64,
    /// Enclosed two-body contribution including spin/prefactor multiplicity.
    pub two_body_upper_ha: f64,
    /// Outward total SF discrepancy norm; symmetric eigenvalue-shift bound.
    pub operator_norm_upper_ha: f64,
    /// Outward-composed AO/active/SF lower correction magnitude.
    pub combined_minus_ha: f64,
    /// Outward-composed AO/active/SF upper correction magnitude.
    pub combined_plus_ha: f64,
}

/// Version of the public operator binding and fixed first-determinant trial.
pub const METHOD: &str = "native-job-active-operator-enclosure/1";
/// Public binding of an exact AO-factor model to the final recompressed operator.
pub const FACTOR_METHOD: &str = "native-job-factor-active-operator-enclosure/2";
/// Public binding of reconstructed retained AO factors and actual active factors.
pub const RETAINED_METHOD: &str = "native-job-retained-active-operator-enclosure/1";
/// Finite-model scope, distinct from both Cholesky and physical SCF certification.
pub const RETAINED_MODEL: &str = "Original unscreened native AO tensor to actual reconstructed retained-provider AO factor products in the selected full frame, then the actual final active resource operator. Enclosed-Hermitian construction supplies folded h/core and spectral quantum factors without changing classical SCF/MP2 or the provider fit; THC keeps actual symmetric transported-leaf factors. Construction/transport rounding is enclosed without repair of asymmetric legacy arrays or a certification refit. Active restriction and mismatch include the electronic core scalar once; the common nuclear scalar cancels. The separate actual AO residual and active correction are outward-composed in retained_input.source_residual about the actual active lowest eigenvalue, not trial or SCF energy. Ordinary aggregate budget summation is not an enclosure. Earlier AO generation, physical orthonormality, basis/physical accuracy, omitted sectors, equivalence to independently evaluated provider contractions and later SF/DF/THC/register/circuit/QPE errors are not certified. Cache reuse requires full native source replay.";
/// Scope of the factor-input diagnostic, distinct from the dense-array model.
pub const FACTOR_MODEL: &str = "Bound for the exact algebraic transform of this job's supplied native AO Cholesky pair-factor products and one-body matrix in its actual selected full coefficient frame, interpreted as an orthonormal Fock model in the reported fixed alpha/beta sector. Compares the actual final recompressed active factors, folded one-body operator and electronic scalar once. Correction about that operator's lowest eigenvalue is [-(L+delta), delta], not an interval about trial or classical SCF energy. Active recompression is included only here. A separate enclosed actual AO tensor-minus-factor residual supplies the prior factorization term; its typed source_residual record outward-composes both corrections. This does not certify ordinary aggregate budget summation. Earlier AO integral generation/screening, physical orthonormality, omitted sectors, basis incompleteness and physical accuracy remain unestimated. No later SF/DF encoding or finite-register approximation is certified. Exact symmetry is mandatory without repair; cache reuse requires full native replay.";
/// Scope attached to each standalone report and its budget term.
pub const MODEL: &str = "Bound for the exact algebraic transform of this job's supplied native AO arrays in its actual selected full coefficient frame, interpreted as an orthonormal Fock model in the reported fixed alpha/beta sector. Compares the actual rounded/core-folded active operator including its electronic scalar once. Correction about that operator's lowest eigenvalue is [-(L+delta), delta]; it is not an interval about the trial or classical SCF energy. Earlier AO generation, physical orbital orthonormality, omitted sectors, basis incompleteness and physical accuracy remain unestimated. No later encoding approximation is certified. Exact symmetry is required without repair. Cache reuse requires full native replay.";

/// Scalar evidence and orbital binding; wire fields are declarations, not proof.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ActiveBoundInfo {
    /// Present only for an authenticated retained-provider source; never Cholesky metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_input: Option<RetainedInput>,
    /// Present only for the distinct exact-factor reference and final-factor binding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor_input: Option<FactorInput>,
    /// Explicit construction convention; absent for unchanged legacy operators.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator_construction: Option<String>,
    /// Exact public convention.
    pub method: String,
    /// Explicit finite-model scope and omissions.
    pub model: String,
    /// Number of source AO functions.
    pub ao_functions: usize,
    /// Full selected-frame spatial orbital count.
    pub full_orbitals: usize,
    /// Full-sector alpha electrons, including core pairs.
    pub alpha_electrons: usize,
    /// Full-sector beta electrons, including core pairs.
    pub beta_electrons: usize,
    /// Ascending full-frame doubly occupied orbital indices.
    pub core: Vec<usize>,
    /// Ascending full-frame active indices; actual operator uses this order.
    pub active: Vec<usize>,
    /// Complete fixed-particle sector dimension.
    pub full_dimension: usize,
    /// Restricted sector dimension.
    pub selected_dimension: usize,
    /// First selected determinant's enclosed Rayleigh upper bound.
    pub trial_upper_ha: f64,
    /// Excluded-block lower bound; absent exactly for full selection.
    pub complement_lower_ha: Option<f64>,
    /// Enclosed selected/excluded coupling norm upper bound.
    pub coupling_upper_ha: f64,
    /// Reference restriction loss L.
    pub restriction_loss_upper_ha: f64,
    /// Actual-minus-reference-restriction norm upper bound delta.
    pub operator_mismatch_upper_ha: f64,
    /// Actual electronic core scalar; common nuclei cancel.
    pub active_scalar_ha: f64,
    /// Enclosed lower-side correction magnitude L+delta.
    pub minus_ha: f64,
    /// Upper-side correction magnitude delta.
    pub plus_ha: f64,
}

/// Retained declarations require full source/job replay; hashes alone are not proof.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RetainedInput {
    /// Native composition convention.
    pub native_method: String,
    /// Actual provider reconstruction route: spectral, THC or selected THC.
    pub provider: String,
    /// Hash of the complete selected frame, including inactive columns.
    pub full_frame_hash: String,
    /// Actual reconstructed AO reference factor count.
    pub source_factors: usize,
    /// Actual final active factor count, without assuming projection equality.
    pub actual_factors: usize,
    /// Original unscreened AO residual and its outward-composed correction.
    pub source_residual: SourceResidual,
}

/// Factor counts and threshold are declarations authenticated by native job replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FactorInput {
    /// Actual AO source discrepancy and its explicitly composed correction.
    /// Absent in older reports, which require fresh native replay before reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_residual: Option<SourceResidual>,
    /// Actual source AO pair-factor count, not a numerical-rank assertion.
    pub source_factors: usize,
    /// Actual post-recompression active pair-factor count.
    pub actual_factors: usize,
    /// Job threshold used for AO factorization and active recompression, in Hartree.
    pub cholesky_threshold: f64,
}

/// Declared source/residual evidence; complete native replay authenticates it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SourceResidual {
    /// Actual tensor-minus-factor enclosure convention.
    pub method: String,
    /// Held dense or bitwise-equivalent canonical streamed AO source convention.
    pub source: String,
    /// Native source's screening threshold; its physical error is not enclosed.
    pub screening_threshold: f64,
    /// Upper bound on every absolute AO tensor-minus-factor residual entry.
    pub maximum_residual_upper_ha: f64,
    /// Coefficient-row-weighted absolute residual sum upper bound.
    pub weighted_residual_upper_ha: f64,
    /// Prior full-target two-body operator-norm upper bound (symmetric term).
    pub operator_norm_upper_ha: f64,
    /// Outward sum of prior norm and active comparison's lower magnitude.
    pub combined_minus_ha: f64,
    /// Outward sum of prior norm and active comparison's upper magnitude.
    pub combined_plus_ha: f64,
}
