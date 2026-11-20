//! Actual active-target factorization, not an AO-source factor declaration.
use serde::{Deserialize, Serialize};

/// Workflow binding of the active tensor-minus-factor enclosure.
pub const METHOD: &str = "native-paired-active-factor-residual/1";
/// Scope of the first composed correction.
pub const MODEL: &str = "Actual constructed active ERIs minus products of the actual Hermitian-projected factors in the identity active frame. No AO-factor-source or PSD premise. Normal-ordered active h and electronic valence-core scalar are fixed; effective-ion repulsion is common. The explicit combined correction outward-adds the bare AO-to-active comparison and this residual about the factor-product operator's lowest eigenvalue in the same valence sector. Earlier AO generation, physical orthonormality, ECP transferability, basis/physical accuracy and later encoding/circuit errors are not certified. Full native source replay is mandatory.";
/// ECP-specific finite-table SF binding convention.
pub const SF_METHOD: &str = "native-paired-finite-table-sf-enclosure/1";
/// Actual selected prefix compared with the complete original paired factors.
pub const SF_ALLOCATION_METHOD: &str = "native-paired-prefix-finite-table-sf-enclosure/1";
/// Allocation-specific source scope; legacy full-factor reports are unchanged.
pub const SF_ALLOCATION_MODEL: &str = "Actual paired finite-table SF prefix at its selected keep width, point lambda, fixed dense-target T-prime and actual restoration, compared with original active h and ALL original Hermitian factor products. Omitted factors, finite coefficients, normal ordering and restoration enter one discrepancy; no separate discarded or legacy shift term. Separate electronic valence-core and common effective-ion constants are fixed. The explicit correction outward-adds the actual AO-to-active comparison, active-frame factor residual and prefix discrepancy once; optional flagged preparation is a later separate comparison. Only explicit combined corrections are outward enclosures, not ordinary budget sums or classical-energy intervals. Earlier AO generation, physical orthonormality, ECP transferability, basis/spin-orbit/physical errors, omitted sectors, catalyst initialization, synthesis and QPE validity remain unestimated. Full native source/history replay is mandatory.";
/// ECP-specific actual finite-table/integer-angle DF binding convention.
pub const DF_METHOD: &str = "native-paired-finite-table-angle-df-enclosure/1";
/// Actual fitted nonorthogonal THC operator against the original paired factors.
pub const THC_METHOD: &str = "native-paired-finite-table-angle-thc-enclosure/1";
/// Source-to-THC scope, including fitting and actual scalar restoration once.
pub const THC_MODEL: &str = "Actual paired fitted THC operator at its native fitted J/K correction, normalization, exact integer aliases, independent integer-turn orbitals and actual restoration. Normal-ordered h remains fixed; SF/DF dense-target T-prime is not used. Compared directly with ALL original active Hermitian factors and separate electronic valence-core/common effective-ion scalars. Fitting, finite coefficients, orbitals, normal ordering and restoration enter one discrepancy; legacy diagnostics are descriptive, not extra terms. Explicit source-to-THC correction outward-adds bare AO-to-active comparison, active-frame factor residual and THC discrepancy once about the finite THC lowest eigenvalue in the same valence sector. Rank-search replacement targets use ordinary point bounds, not outward total allowances. Optional flagged preparation is a subsequent separate comparison. Earlier AO generation, physical orthonormality, ECP transferability, basis/spin-orbit/physical accuracy, omitted sectors, catalyst initialization, synthesis and QPE validity remain unestimated. No nonlinear global optimum, precision dominance or complete circuit/physical certificate. Full native source/fit/control replay is mandatory.";
/// Scope of the ordered source-to-DF comparison, not complete circuit accuracy.
pub const DF_MODEL: &str = "Actual paired truncated finite-table DF operator with exact integer alias probabilities and independently prepared integer-turn projectors at the reported threshold, coefficient/angle widths, dense-target T-prime, point lambda and actual restored total. Compared directly with original active h/Hermitian factor products and separate electronic valence-core/effective-ion scalars, not an assumed exact numerical eigendecomposition or orthogonal rounded columns. Truncation, numerical control generation, coefficients, angles, normal ordering and restoration enter one discrepancy; legacy diagnostics are descriptive, not extra terms. The explicit combined correction outward-adds the bare AO-to-active comparison, active-target factor residual and DF discrepancy once about the finite DF lowest eigenvalue in the same valence sector. Ordinary aggregate budget summation is not an enclosure. Earlier AO generation, physical orthonormality, ECP transferability, basis/spin-orbit/physical errors and omitted sectors remain unestimated. Uniform/spin/SELECT/reflection operations are ideal; synthesis and QPE are not certified. Full native source replay is mandatory.";
/// Source-to-encoded scope, distinct from ordinary AO Cholesky routes.
pub const SF_MODEL: &str = "Actual paired finite-table SF operator at the reported integer keep width, point lambda, dense-target T-prime and actual restored total. Compared with the actual active h and Hermitian factor products, with separate electronic valence-core and common effective-ion scalars. Coefficients, normal ordering and restoration enter one discrepancy; legacy diagnostics are descriptive, not extra budget terms. The explicit combined correction outward-adds the bare AO-to-active comparison, active-target factor residual and SF discrepancy once about the finite SF operator's lowest eigenvalue in the reported valence sector. Ordinary aggregate summation is not an enclosure. Earlier AO generation, physical orthonormality, ECP transferability, basis/spin-orbit/physical errors and omitted sectors remain unestimated. Uniform/spin/SELECT/reflection operations are ideal; synthesis and QPE are not certified. Full native source replay is mandatory.";

/// Enclosed evidence authenticated by the parent binding and full native replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpFactorResidual {
    /// Workflow binding convention.
    pub method: String,
    /// Native residual arithmetic convention, used with an identity active frame.
    pub native_method: String,
    /// Explicit model and omissions.
    pub model: String,
    /// Actual constructed active spatial dimension.
    pub orbitals: usize,
    /// Number of actual Hermitian-projected pair factors.
    pub factors: usize,
    /// Enclosed maximum tensor entry residual, in Hartree.
    pub maximum_residual_upper_ha: f64,
    /// Enclosed active spatial ERI entrywise one-norm, in Hartree.
    pub weighted_residual_upper_ha: f64,
    /// Enclosed full-Fock two-body operator norm, in Hartree.
    pub operator_norm_upper_ha: f64,
    /// Outward AO-to-active-plus-factor lower correction magnitude, in Hartree.
    pub combined_minus_ha: f64,
    /// Outward AO-to-active-plus-factor upper correction magnitude, in Hartree.
    pub combined_plus_ha: f64,
}
