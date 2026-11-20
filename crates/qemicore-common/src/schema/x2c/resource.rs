//! Full/selected SF-X2C-1e resource provenance, distinct from classical SCF error.
use serde::{Deserialize, Serialize};

/// Bindings of the enclosed all-electron source to its factor and encoding
/// rows. Only a closed-shell enclosed job that asks for an allocation, THC or
/// joint option carries them; every other X2C resource document is unchanged.
pub mod factor {
    /// Workflow binding of the active tensor-minus-factor enclosure.
    pub const METHOD: &str = "native-sf-x2c-1e-active-factor-residual/1";
    /// Scope of the first composed correction.
    pub const MODEL: &str = "Actual constructed SF-X2C-1e active ERIs minus products of the actual Hermitian-projected factors in the identity active frame. No AO-factor-source or PSD premise. Normal-ordered active h and the doubly occupied electronic-core scalar are fixed; the nuclear pair energy is common. The explicit combined correction outward-adds the bare AO-to-active comparison and this residual about the factor-product operator's lowest eigenvalue in the same sector. Earlier AO generation, X2C decoupling and recontraction, physical orthonormality, basis, spin-orbit, two-electron picture-change and physical accuracy, and later encoding/circuit errors are not certified. Full native source replay is mandatory.";
    /// Finite-table SF binding convention on the X2C source.
    pub const SF_METHOD: &str = "native-sf-x2c-1e-finite-table-sf-enclosure/1";
    /// Source-to-encoded scope, distinct from ordinary AO Cholesky routes.
    pub const SF_MODEL: &str = "Actual SF-X2C-1e finite-table SF operator at the reported integer keep width, point lambda, dense-target T-prime and actual restored total. Compared with the actual active h and Hermitian factor products, with separate doubly occupied electronic-core and common nuclear-pair scalars. Coefficients, normal ordering and restoration enter one discrepancy; legacy diagnostics are descriptive, not extra budget terms. The explicit combined correction outward-adds the bare AO-to-active comparison, active-target factor residual and SF discrepancy once about the finite SF operator's lowest eigenvalue in the reported sector. Ordinary aggregate summation is not an enclosure. Earlier AO generation, X2C decoupling and recontraction, physical orthonormality, basis, spin-orbit, two-electron picture-change and physical errors and omitted sectors remain unestimated. Uniform/spin/SELECT/reflection operations are ideal; synthesis and QPE are not certified. Full native source replay is mandatory.";
    /// Actual selected prefix compared with the complete original X2C factors.
    pub const SF_ALLOCATION_METHOD: &str = "native-sf-x2c-1e-prefix-finite-table-sf-enclosure/1";
    /// Allocation-specific source scope; unallocated reports are unchanged.
    pub const SF_ALLOCATION_MODEL: &str = "Actual SF-X2C-1e finite-table SF prefix at its selected keep width, point lambda, fixed dense-target T-prime and actual restoration, compared with original active h and ALL original Hermitian factor products. Omitted factors, finite coefficients, normal ordering and restoration enter one discrepancy; no separate discarded or legacy shift term. Separate doubly occupied electronic-core and common nuclear-pair constants are fixed. The explicit correction outward-adds the actual AO-to-active comparison, active-frame factor residual and prefix discrepancy once; optional flagged preparation is a later separate comparison. Only explicit combined corrections are outward enclosures, not ordinary budget sums or classical-energy intervals. Earlier AO generation, X2C decoupling and recontraction, physical orthonormality, basis, spin-orbit, two-electron picture-change and physical errors, omitted sectors, catalyst initialization, synthesis and QPE validity remain unestimated. Full native source/history replay is mandatory.";
    /// Actual finite-table/integer-angle DF binding convention on the X2C source.
    pub const DF_METHOD: &str = "native-sf-x2c-1e-finite-table-angle-df-enclosure/1";
    /// Scope of the ordered source-to-DF comparison, not complete circuit accuracy.
    pub const DF_MODEL: &str = "Actual SF-X2C-1e truncated finite-table DF operator with exact integer alias probabilities and independently prepared integer-turn projectors at the reported threshold, coefficient/angle widths, dense-target T-prime, point lambda and actual restored total. Compared directly with original active h/Hermitian factor products and separate doubly occupied electronic-core/nuclear-pair scalars, not an assumed exact numerical eigendecomposition or orthogonal rounded columns. Truncation, numerical control generation, coefficients, angles, normal ordering and restoration enter one discrepancy; legacy diagnostics are descriptive, not extra terms. The explicit combined correction outward-adds the bare AO-to-active comparison, active-target factor residual and DF discrepancy once about the finite DF lowest eigenvalue in the same sector. Ordinary aggregate budget summation is not an enclosure. Earlier AO generation, X2C decoupling and recontraction, physical orthonormality, basis, spin-orbit, two-electron picture-change and physical errors and omitted sectors remain unestimated. Uniform/spin/SELECT/reflection operations are ideal; synthesis and QPE are not certified. Full native source replay is mandatory.";
    /// Actual fitted nonorthogonal THC operator against the original X2C factors.
    pub const THC_METHOD: &str = "native-sf-x2c-1e-finite-table-angle-thc-enclosure/1";
    /// Source-to-THC scope, including fitting and actual scalar restoration once.
    pub const THC_MODEL: &str = "Actual SF-X2C-1e fitted THC operator at its native fitted J/K correction, normalization, exact integer aliases, independent integer-turn orbitals and actual restoration. Normal-ordered h remains fixed; SF/DF dense-target T-prime is not used. Compared directly with ALL original active Hermitian factors and separate doubly occupied electronic-core/common nuclear-pair scalars. Fitting, finite coefficients, orbitals, normal ordering and restoration enter one discrepancy; legacy diagnostics are descriptive, not extra terms. Explicit source-to-THC correction outward-adds bare AO-to-active comparison, active-frame factor residual and THC discrepancy once about the finite THC lowest eigenvalue in the same sector. Rank-search replacement targets use ordinary point bounds, not outward total allowances. Optional flagged preparation is a subsequent separate comparison. Earlier AO generation, X2C decoupling and recontraction, physical orthonormality, basis, spin-orbit, two-electron picture-change and physical accuracy, omitted sectors, catalyst initialization, synthesis and QPE validity remain unestimated. No nonlinear global optimum, precision dominance or complete circuit/physical certificate. Full native source/fit/control replay is mandatory.";
    /// Actual X2C active/factor prior, distinct from an AO Cholesky source.
    pub const THC_ALLOCATION_METHOD: &str = "native-sf-x2c-1e-enclosed-thc-allocation/1";
    /// Original X2C finite-input source and complete native allocation scope.
    pub const THC_ALLOCATION_MODEL: &str = "SF-X2C-1e original-source enclosed THC allocation: actual directional AO-to-active comparison plus active-tensor-minus-Hermitian-factor prior, followed by one finite THC/flagged-preparation discrepancy against ALL original active factors. Native fitted J/K correction, fixed normal-ordered h and actual electronic-core/nuclear-pair restoration count fitting and finite controls once. All declared rank/width candidates are retained; positive QPE remainder is rounded downward and native costs determine a deterministic winner. Exhaustion retains the reference row with explicit unmet status. SF/DF searches are independent, not joint representation optimization. No invented AO Cholesky source, global nonlinear optimum, X2C decoupling, basis, spin-orbit, two-electron picture-change or physical accuracy, omitted-sector, catalyst, synthesis or QPE-validity certificate. Full native source/history replay is mandatory.";
    /// Cross-family decision over the complete X2C histories.
    pub const JOINT_METHOD: &str = "native-sf-x2c-1e-enclosed-cross-representation-workflow/1";
    /// Scope of that decision; every history stays in its own field.
    pub const JOINT_CONVENTION: &str = "Complete preparation-aware SF-X2C-1e SF/DF/THC histories share the actual bare AO-to-active plus active-tensor-minus-Hermitian-factor correction and a bit-identical positive target. No invented AO Cholesky source. Each family compares with all original active factors and counts its representation/preparation discrepancy once, with separate doubly occupied electronic-core/common nuclear-pair scalars and downward QPE remainder. Minimize Toffolis, logical qubits, steps, then SF/DF/THC order; retain native family ties and complete histories in their original fields. Failed families and unallocated references cannot win; no winner refit. Full native replay precedes cache comparison. Earlier AO generation, X2C decoupling and recontraction, physical orthonormality, basis, spin-orbit, two-electron picture-change and physical accuracy, catalyst initialization, synthesis and QPE validity are not certified.";
}

/// Active tensor-minus-factor evidence on the X2C source. The record has the
/// shape of the paired route's and is told apart by its `method`.
pub type FactorResidual = crate::schema::ecp::factor::EcpFactorResidual;

/// Conservative resource plan; restricted active/core projection is opt-in:
/// closed-shell X2C-RHF/RKS selection, or an open-shell X2C-ROHF window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ResourcePlan {
    /// Additional fixed native parallel-factory scenario on final logical rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_factory: Option<crate::schema::parallel_factory::Spec>,
    /// Complete common-distance physical family; does not change logical selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factory_optimization: Option<crate::schema::factory_optimization::Spec>,
    /// Complete heterogeneous physical family; not routed hardware validation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heterogeneous_optimization: Option<crate::schema::heterogeneous_optimization::Spec>,
    /// Preparation-aware selection over complete declared SF/DF/THC families.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_allocation: Option<bool>,
    /// Original-source THC width and optional independent-rank allocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_allocation: Option<crate::schema::thc_allocation::Spec>,
    /// Native THC fit/rank controls on closed-shell enclosed jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc: Option<crate::schema::job::ThcSpec>,
    /// Explicit THC orbital controls; preparation implies true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_rotation_precision: Option<bool>,
    /// THC-specific flagged preparation angle width, independent of SF/DF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_preparation_bits: Option<u32>,
    /// Original-source enclosed DF threshold/width family; not physical accuracy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_allocation: Option<crate::schema::job::DfAllocationSpec>,
    /// Original-source enclosed SF prefix/width family; not physical accuracy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sf_allocation: Option<crate::schema::job::SfAllocationSpec>,
    /// Explicit finite-angle DF accounting, only beside a DF allocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_rotation_precision: Option<bool>,
    /// Opt-in restricted active-space selection; omission preserves full space.
    /// An open-shell reference admits the window alone, with no diagnostic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_space: Option<crate::schema::job::ActiveSpaceSpec>,
    /// Versioned native operator/frame/factor/cost convention.
    pub convention: String,
    /// Complete shared or alpha spatial frame used for both spin species.
    pub frame: String,
    /// Requested QPE precision in Ha, not a physical energy-error certificate.
    pub precision: f64,
    /// Native MO Cholesky and second-factor truncation threshold in Ha.
    pub threshold: f64,
    /// Coefficient keep-probability register width.
    pub coefficient_bits: u32,
    /// DF rotation register width; not a gate-synthesis certificate.
    pub rotation_bits: u32,
    /// Resource assembly/analysis peak beyond caller-owned native reference.
    pub workspace_bytes: u64,
}

/// Actual frame and interacting-operator bindings; reports live in `resource`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Resource {
    /// Constructed active tensor minus actual Hermitian factors, only on an
    /// enclosed job with an allocation, THC or joint option. The operator and
    /// factor hashes below bind the supplied inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_factor_residual: Option<FactorResidual>,
    /// Source-to-selected-operator provenance, absent for full-space jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active: Option<ActiveResource>,
    /// Native reference Hamiltonian and complete coefficient-frame hash.
    pub frame_hash: String,
    /// Bare interacting operator, nuclear model/constant and occupation hash.
    pub operator_hash: String,
    /// Raw native Cholesky factors, before removal of antisymmetric roundoff.
    pub raw_factors_hash: String,
    /// Actual Hermitian factors passed to SF/DF analysis.
    pub factors_hash: String,
    /// Full typed resource report including costs, offsets and separate budgets.
    pub report_hash: String,
    /// Full all-electron alpha count; no frozen core is subtracted.
    pub alpha_electrons: usize,
    /// Full all-electron beta count, possibly zero.
    pub beta_electrons: usize,
    /// Physical point/Gaussian pair energy (Ha), excluding nuclear self energies.
    pub nuclear_repulsion_hartree: f64,
    /// Maximum `C^T S C - I` entry; diagnostic, not an error enclosure.
    pub metric_residual: f64,
    /// Native first-factor rank.
    pub rank: usize,
    /// Largest factor entry change upon taking the explicit Hermitian part.
    pub factor_symmetry_change: f64,
    /// Measured maximum original-minus-reconstructed ERI entry (Ha).
    pub reconstruction_residual: f64,
}

/// Restricted projection and doubly occupied electronic-core folding evidence.
/// For an open-shell X2C-ROHF window every singly occupied orbital is in
/// `selected` and `occupation` is the reference determinant's sector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ActiveResource {
    /// Exact supplied bare AO core/ERI/overlap arrays, nuclear model and
    /// all-electron counts for an enclosed comparison; distinct from the
    /// rounded full-MO source below. Absent for legacy constructions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ao_source_hash: Option<String>,
    /// Complete bare interacting source operator before selection.
    pub source_operator_hash: String,
    /// Actual complete selected AO frame, before selecting its columns.
    pub selected_frame_hash: String,
    /// Doubly occupied core indices in the selected complete frame.
    pub core: Vec<usize>,
    /// Active indices in the selected complete frame, in operator order.
    pub selected: Vec<usize>,
    /// Active alpha/beta counts; excludes the folded electronic core. Equal
    /// for a closed-shell selection, unequal for an open-shell window.
    pub occupation: [usize; 2],
    /// Electronic core scalar (Ha); nuclear pair energy remains separate.
    pub core_energy: f64,
    /// Diagnostic and physical-accuracy limitations.
    pub model: String,
}
