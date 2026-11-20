//! Explicit registered scalar ECP pairs; numerical diagnostics are not accuracy bounds.
use serde::{Deserialize, Serialize};

pub mod factor;
pub mod frequency;

/// Current embedded pair and fixed numerical-route identity, materialized by resolution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpIdentity {
    /// Hash of complete raw orbital/potential data, conventions and provenance.
    pub data_hash: String,
    /// Versioned paired native HF or valence KS numerical convention.
    pub convention: String,
}

/// Strict request identity; result identities separately tolerate additive fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EcpSpec {
    /// Complete current embedded pair hash.
    pub data_hash: String,
    /// Current numerical-route convention.
    pub convention: String,
}
impl From<EcpSpec> for EcpIdentity {
    fn from(spec: EcpSpec) -> Self {
        Self {
            data_hash: spec.data_hash,
            convention: spec.convention,
        }
    }
}

/// Geometry-specific paired Hamiltonian plan, not a physical accuracy certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpPlan {
    /// Full-valence resource controls and admission, only for resource jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<EcpResourcePlan>,
    /// HF/KS frequency admission (analytic on the LANL2DZ pairs, central
    /// differences of analytic gradients on def2) and actual physical masses,
    /// when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequencies: Option<frequency::EcpFrequencyPlan>,
    /// Explicit valence-only KS composition/grid identity; absent for legacy HF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ks: Option<EcpKsPlan>,
    /// The correlated method on the valence reference and its frozen core
    /// (def2 pairs only); absent, key and all, on every HF/KS job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation: Option<EcpCorrelationPlan>,
    /// Embedded data and numerical-route identity included in the canonical job.
    pub identity: EcpIdentity,
    /// Hash of normalized, atom-attached valence orbitals.
    pub basis_hash: String,
    /// Electron count using the unchanged physical elements and molecular charge.
    pub physical_electrons: u32,
    /// Total paired-core electrons removed from the explicit calculation.
    pub removed_core_electrons: u32,
    /// Explicit valence alpha electrons.
    pub alpha_electrons: usize,
    /// Explicit valence beta electrons.
    pub beta_electrons: usize,
    /// Effective ionic charges in physical atom order.
    pub effective_charges: Vec<u32>,
    /// Declared numerical exponent-ratio bound.
    pub exponent_ratio: u32,
    /// Declared scaled AO/site displacement bound.
    pub scaled_displacement: u32,
    /// Required net and raw-term radial matrix convergence, in Ha.
    pub radial_tolerance: f64,
    /// Required net and raw-term derivative convergence, in Ha/Bohr.
    pub derivative_tolerance: f64,
    /// Maximum native radial refinement rounds.
    pub radial_rounds: usize,
    /// Data redistribution licence, not public-domain or patent clearance.
    pub data_license: String,
    /// Original parameter/data citations.
    pub citations: Vec<String>,
}

/// One raw projector-term radial comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpTermChange {
    /// Angular projector momentum.
    pub l: u32,
    /// Original radial term index in its channel.
    pub term_index: usize,
    /// Maximum matrix-element change: Ha, Ha/Bohr or Ha/Bohr² for value,
    /// first-derivative or mixed-derivative reports respectively.
    pub change: f64,
}

/// Independent net and noncancelling radial changes, not certified error bars.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpChanges {
    /// Net matrix change.
    pub net: f64,
    /// Sum of raw-term maximum changes.
    pub term_sum: f64,
    /// Complete canonical projector/term changes.
    pub terms: Vec<EcpTermChange>,
}

/// Accepted radial mesh and its independent comparison for one physical site.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpRefinement {
    /// Zero-based physical atom index.
    pub atom: usize,
    /// Fine radial node count.
    pub radial_order: usize,
    /// Comparison radial node count.
    pub comparison_order: usize,
    /// Value or derivative changes, as identified by the containing report.
    pub changes: EcpChanges,
}

/// Analytic stationary gradient diagnostics on one common finest-mesh reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpGradient {
    /// Versioned fixed-mesh stationary derivative convention.
    pub convention: String,
    /// Component-wise absolute energy-reconstruction changes, in Ha.
    pub energy_consistency_change: Vec<[f64; 3]>,
    /// Per atom/axis derivative-only radial changes, in Ha/Bohr.
    pub refinement: Vec<[Vec<EcpRefinement>; 3]>,
}

/// Canonical valence-only DFT model, not a core-density or accuracy certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpKsPlan {
    /// Actual native functional name or custom label.
    pub functional: String,
    /// Hash of the full canonical named/custom definition, including term order.
    pub functional_hash: String,
    /// Exact exchange fraction of that actual composition.
    pub exact_exchange: f64,
    /// Fully materialized fixed quadrature controls.
    pub grid: super::job::GridSpec,
    /// True for the closed-shell restricted route, false for unrestricted.
    pub restricted: bool,
    /// Explicit virtual-orbital shift in Ha; final equations remain unshifted.
    pub level_shift: f64,
    /// Versioned valence-only XC convention, without reconstructed core density.
    pub density_model: String,
}

/// A correlated or multireference energy on an ECP valence reference (def2
/// or LANL2DZ): which method on which reference, and the frozen core it runs
/// with. Not an accuracy certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpCorrelationPlan {
    /// The method that runs: `RMP2`, `UMP2`, `RCCSD`, `RCCSD(T)`, `UCCSD`,
    /// `UCCSD(T)`, or the multireference `CASCI`, `CASSCF`, `NEVPT2` and
    /// `CASPT2`.
    pub method: String,
    /// The valence reference it runs on: `ECP-RHF` (closed shell), `ECP-UHF`
    /// (open shell, MP2 and coupled cluster) or `ECP-ROHF` (open shell,
    /// multireference).
    pub reference: String,
    /// Lowest valence spatial orbitals excluded from the correlation
    /// treatment (both spins alike on an open shell); for the multireference
    /// methods, kept unrotated by CASSCF and doubly occupied in every
    /// perturber.
    pub frozen_core: usize,
    /// How that count was set: `conventional` when it is the conventional
    /// core less the ECP core ([`Self::conventional_frozen_core`]),
    /// `explicit` otherwise.
    pub frozen_core_rule: String,
    /// The conventional count: per atom, ORCA's Table 7.15 core less the
    /// electrons the atom's ECP replaces, halved and summed (zero for the
    /// LANL2DZ Na, Cl and Fe). Absent where that rule is undefined for some
    /// atom (the def2 ECP replaces more than the table's core: Rb, Sr, Cs,
    /// Ba, La, Hf-Hg).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conventional_frozen_core: Option<usize>,
}

/// Raw diagnostics from the actual returned valence density and retained grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpKs {
    /// Actual point count after pruning and weight screening.
    pub grid_points: usize,
    /// Raw quadrature electron count; never renormalized to the occupation.
    pub integrated_electrons: f64,
    /// XC energy at the returned density, in Hartree; not the whole KS energy.
    pub xc_energy: f64,
}

/// Native paired result provenance alongside ordinary energy/gradient fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpResult {
    /// Actual complete spatial Hamiltonian/factor provenance for resource jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<EcpResource>,
    /// Model-specific harmonic frequencies and complete Hessian diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequencies: Option<frequency::EcpFrequencies>,
    /// Valence-only KS grid diagnostics; absent for legacy HF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ks: Option<EcpKs>,
    /// Actual paired input and physical/valence accounting.
    pub plan: EcpPlan,
    /// Complete accepted one-electron model matrix/report fingerprint.
    pub hamiltonian_hash: String,
    /// Per-site matrix-value radial changes, in Ha.
    pub refinement: Vec<EcpRefinement>,
    /// Derivative-specific diagnostics, present only for gradient jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient: Option<EcpGradient>,
    /// Complete native Cartesian trial/cycle record, present only for optimization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimization: Option<EcpOptimization>,
    /// Frozen spherical-core electric dipole, only when explicitly requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dipole: Option<EcpDipole>,
    /// Frozen spherical-core Buckingham quadrupole, only when explicitly requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadrupole: Option<EcpQuadrupole>,
    /// Buckingham octupole of the valence model, only when explicitly requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub octupole: Option<EcpOctupole>,
    /// Buckingham hexadecapole of the valence model, only when explicitly requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hexadecapole: Option<EcpHexadecapole>,
    /// Static dipole polarizability of the explicit valence electrons, only
    /// when explicitly requested; the replaced cores do not respond.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polarizability: Option<EcpPolarizability>,
    /// Whether an orbital-Hessian analysis of this reference actually ran:
    /// true exactly when `stability` is present. Convergence alone is not a
    /// stability analysis, and an analysis is not a global certificate.
    pub stability_analyzed: bool,
    /// Opt-in orbital-Hessian evidence about the converged valence HF
    /// reference; absent unless `engine.stability.mode` was `check`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability: Option<super::x2c::ScfStability>,
    /// False: numerical validation is not transferability/chemical-error calibration.
    pub physical_accuracy_certified: bool,
}

/// Full-valence SF/DF resource controls; not a physical accuracy target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpResourcePlan {
    /// Additional fixed native parallel-factory scenario on final logical rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_factory: Option<super::parallel_factory::Spec>,
    /// Complete common-distance physical family; does not change logical selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factory_optimization: Option<super::factory_optimization::Spec>,
    /// Complete heterogeneous physical family; not routed hardware validation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heterogeneous_optimization: Option<super::heterogeneous_optimization::Spec>,
    /// Preparation-aware selection over complete declared SF/DF/THC families.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_allocation: Option<bool>,
    /// Original-source THC width and optional independent-rank allocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_allocation: Option<super::thc_allocation::Spec>,
    /// Native THC fit/rank controls on restricted enclosed jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc: Option<super::job::ThcSpec>,
    /// Explicit THC orbital controls; preparation implies true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_rotation_precision: Option<bool>,
    /// THC-specific flagged preparation angle width, independent of SF/DF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_preparation_bits: Option<u32>,
    /// Original-source enclosed DF threshold/width family; not physical accuracy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_allocation: Option<super::job::DfAllocationSpec>,
    /// Original-source enclosed SF prefix/width family; not physical accuracy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sf_allocation: Option<super::job::SfAllocationSpec>,
    /// Explicit fixed flagged uniform preparation; only on enclosed jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<super::uniform_preparation::Spec>,
    /// Explicit finite-angle DF diagnostics/enclosure on restricted enclosed
    /// jobs. Absent on existing cost-only routes; only true is canonical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_rotation_precision: Option<bool>,
    /// Opt-in restricted valence selection; omission preserves full-space output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_space: Option<super::job::ActiveSpaceSpec>,
    /// Versioned bare interacting valence operator convention.
    pub convention: String,
    /// Shared or alpha spatial frame, used for both spin species.
    pub frame: String,
    /// Requested phase precision in Hartree.
    pub precision: f64,
    /// MO Cholesky and second-factorization cutoff.
    pub threshold: f64,
    /// Coefficient keep-register width.
    pub coefficient_bits: u32,
    /// DF orbital-rotation register width.
    pub rotation_bits: u32,
    /// Additional simultaneous assembly, factor/cost and retained report work.
    pub workspace_bytes: u64,
}

/// Actual spatial valence operator, without exporting its dense arrays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpResource {
    /// Constructed active tensor minus actual Hermitian factors, only on the
    /// enclosed route. Parent operator/factor hashes bind the supplied inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_factor_residual: Option<factor::EcpFactorResidual>,
    /// Actual selected operator binding, separate from the full reference frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active: Option<EcpActiveResource>,
    /// Hash binding actual reference frame and input pair identity.
    pub frame_hash: String,
    /// Hash binding the transformed bare one/two-body operators and ion scalar.
    pub operator_hash: String,
    /// Hash binding actual ordered Hermitian-projected MO factors and cutoff.
    pub factors_hash: String,
    /// Hash of original ordered Cholesky vectors before Hermitian projection.
    pub raw_factors_hash: String,
    /// Maximum absolute entry change under (W+W^T)/2, in sqrt(Hartree).
    /// This is diagnostic; the actual projected tensor enters the error budget.
    pub factor_symmetry_change: f64,
    /// Effective-ion energy constant in Hartree, not all-electron repulsion.
    pub ion_repulsion_hartree: f64,
    /// Maximum absolute entry of C^T S C minus identity; numerical diagnostic.
    pub metric_residual: f64,
    /// Actual MO Cholesky rank.
    pub rank: usize,
    /// Maximum absolute original-minus-reconstructed MO ERI; not certified.
    pub reconstruction_residual: f64,
}

/// Restricted valence-core projection; never the removed ECP electron core.
/// Closed-shell for ECP-RHF/RKS; one shared open-shell frame for ECP-ROHF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpActiveResource {
    /// Exact supplied bare AO arrays/valence counts/ion scalar for an enclosed
    /// comparison; distinct from the rounded full-MO source below.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ao_source_hash: Option<String>,
    /// Complete bare reference-frame operator and effective-ion scalar hash.
    pub source_operator_hash: String,
    /// Complete selected frame in the original AO basis, before column removal.
    pub selected_frame_hash: String,
    /// Doubly occupied valence-core columns in the selected frame.
    pub core: Vec<usize>,
    /// Active columns in the selected frame.
    pub selected: Vec<usize>,
    /// Alpha and beta active occupations: equal for a closed-shell selection,
    /// the high-spin sector of an open-shell ECP-ROHF window otherwise.
    pub occupation: [usize; 2],
    /// Electronic valence-core scalar in Ha, separate from effective ions.
    pub core_energy: f64,
    /// Explicit selector/diagnostic limitations, not physical certification.
    pub model: String,
}

/// Valence-density/effective-ion first moment, not an all-electron property.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpDipole {
    /// Versioned frozen-core and origin convention.
    pub convention: String,
    /// Cartesian components in e Bohr.
    pub au: [f64; 3],
    /// Cartesian components in Debye.
    pub debye: [f64; 3],
    /// Euclidean magnitude in Debye.
    pub magnitude_debye: f64,
    /// Physical nuclear-charge centre in Bohr, not the effective-ion centre.
    pub origin_bohr: [f64; 3],
    /// Actual density/overlap trace, counting valence electrons only.
    pub electron_count: f64,
}

/// Frozen-core traceless second moment, without property-error certification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpQuadrupole {
    /// Versioned frozen-core and origin convention.
    pub convention: String,
    /// Buckingham Theta = (3 M - identity trace(M))/2, in e Bohr squared.
    pub traceless_au: [[f64; 3]; 3],
    /// Same tensor in Debye Angstrom.
    pub debye_angstrom: [[f64; 3]; 3],
    /// Physical nuclear-charge centre in Bohr, not the effective-ion centre.
    pub origin_bohr: [f64; 3],
    /// Actual density/overlap trace, counting valence electrons only.
    pub electron_count: f64,
}

/// Traceless third moment of the valence model of a paired job; not an
/// all-electron octupole.
///
/// The electrons are the explicit valence electrons, described by
/// pseudo-orbitals; the nuclei are effective point ions of charge Z minus the
/// replaced core. A frozen spherical core has the exterior field of a point
/// charge at its nucleus, which the effective ion already is, so the replaced
/// electrons add nothing of their own. No core density is reconstructed and no
/// effective property-operator correction is applied to the pseudo-orbitals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpOctupole {
    /// Versioned frozen-core and origin convention, shared with the lower ranks.
    pub convention: String,
    /// Buckingham `Ω_klm = [5 T_klm - (δ_lm W_k + δ_km W_l + δ_kl W_m)]/2`,
    /// `W_a = Σ_d T_dda`, in e Bohr cubed; the ordinary `props.octupole` form.
    pub traceless_au: [[[f64; 3]; 3]; 3],
    /// Same tensor in Debye Angstrom squared.
    pub debye_angstrom_squared: [[[f64; 3]; 3]; 3],
    /// Physical nuclear-charge centre in Bohr, not the effective-ion centre.
    /// The tensor depends on it unless the model's charge, dipole and
    /// quadrupole all vanish.
    pub origin_bohr: [f64; 3],
    /// Actual density/overlap trace, counting valence electrons only.
    pub electron_count: f64,
    /// Electrons the potentials replace; they enter only as ion charges.
    pub replaced_core_electrons: u32,
    /// False: no core density, reconstructed or polarized, contributes.
    pub core_density: bool,
    /// False: the bare moment operator acts on the pseudo-orbitals.
    pub property_operator_correction: bool,
}

/// Traceless fourth moment of the valence model of a paired job; not an
/// all-electron hexadecapole. The model is that of [`EcpOctupole`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpHexadecapole {
    /// Versioned frozen-core and origin convention, shared with the lower ranks.
    pub convention: String,
    /// Buckingham `Φ_ijkl`, symmetric and traceless in every index pair, in
    /// e Bohr to the fourth; the ordinary `props.hexadecapole` form.
    pub traceless_au: [[[[f64; 3]; 3]; 3]; 3],
    /// Same tensor in Debye Angstrom cubed.
    pub debye_angstrom_cubed: [[[[f64; 3]; 3]; 3]; 3],
    /// Physical nuclear-charge centre in Bohr, not the effective-ion centre.
    /// The tensor depends on it unless every lower moment of the model vanishes.
    pub origin_bohr: [f64; 3],
    /// Actual density/overlap trace, counting valence electrons only.
    pub electron_count: f64,
    /// Electrons the potentials replace; they enter only as ion charges.
    pub replaced_core_electrons: u32,
    /// False: no core density, reconstructed or polarized, contributes.
    pub core_density: bool,
    /// False: the bare moment operator acts on the pseudo-orbitals.
    pub property_operator_correction: bool,
}

/// Static dipole polarizability of the explicit valence electrons of a paired
/// model; not an all-electron or experimental polarizability.
///
/// The uniform field acts through the position operator of the valence
/// electrons. The electrons each potential replaces are not electrons of this
/// model: they do not polarize, and no core-polarization potential or
/// effective property-operator correction stands in for them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpPolarizability {
    /// Versioned valence-model, replaced-core and origin convention.
    pub convention: String,
    /// Versioned response-solver identity, not an accuracy certificate.
    pub algorithm: String,
    /// `RHF`, `UHF` or `ROHF`: the valence reference the response was solved on.
    pub reference: String,
    /// Symmetrized `α_ij = ∂μ_i/∂F_j = −∂²E/∂F_i∂F_j` in e²a₀²/E_h, rows and
    /// columns `x`, `y`, `z`.
    pub au: [[f64; 3]; 3],
    /// Raw unsymmetrized response: applied-field row, dipole column.
    pub raw_au: [[f64; 3]; 3],
    /// `tr(α)/3`, the isotropic mean.
    pub isotropic_au: f64,
    /// `Δα`, the anisotropy; zero for a spherical valence shell.
    pub anisotropy_au: f64,
    /// Largest `|raw_ij − raw_ji|`: a solver diagnostic, not an error bound.
    pub asymmetry: f64,
    /// Conjugate-gradient iterations in x, y, z field order.
    pub iterations: Vec<usize>,
    /// Largest relative residual of the CG recurrence, not an independently
    /// recomputed true residual.
    pub relative_residual: f64,
    /// Required ceiling for that residual, not a property error bound.
    pub tolerance: f64,
    /// Absolute difference, in Ha, between the reference energy rebuilt from
    /// the operators the response was solved with and the reported one.
    pub reference_energy_change: f64,
    /// Origin of the position operators in Bohr: the physical nuclear-charge
    /// centre. The tensor does not depend on it, for ions included.
    pub origin_bohr: [f64; 3],
    /// Electrons the potentials replace; none of them responds to the field.
    pub replaced_core_electrons: u32,
    /// False: no core polarization or property-operator correction is added.
    pub core_response: bool,
}

/// One native analytic energy/gradient evaluation, including rejected trials.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpEvaluation {
    /// Exact ordered physical coordinates, Bohr.
    pub geometry: Vec<[f64; 3]>,
    /// Valence-Hamiltonian energy including effective-ion repulsion, Hartree.
    pub energy: f64,
    /// Complete Cartesian electronic energy gradient, Hartree/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Fingerprint of the actual geometry-specific ECP, SCF and uncertainty diagnostics.
    pub diagnostics_hash: String,
}

/// Bounded Cartesian search evidence, not a minimum or physical-error certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EcpOptimization {
    /// Versioned fixed-pair analytic-gradient Cartesian optimization route.
    pub convention: String,
    /// Original input coordinates before constraint enforcement, Bohr.
    pub requested_geometry: Vec<[f64; 3]>,
    /// Actual initial constrained evaluation and every trial, in native order.
    pub evaluations: Vec<EcpEvaluation>,
    /// Accepted cycles, with indices into `evaluations`; index zero is the start.
    pub cycles: Vec<super::interaction_optimization::Cycle>,
    /// Independently recomputed final evaluation, exactly equal to the last accepted one.
    pub final_evaluation: EcpEvaluation,
    /// Native BFGS residual estimate only when converged, not an error bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_energy: Option<f64>,
    /// Full-force stationarity and strictly positive non-rigid harmonic modes
    /// of the valence model, true only when `verification` ran and passed.
    /// A model-local compatibility check, not physical/electronic certification.
    pub minimum_verified: bool,
    /// Opt-in full-space harmonic evidence, absent for unverified/exhausted jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<frequency::EcpVerification>,
}

#[cfg(test)]
mod tests {
    #[test]
    fn higher_moment_blocks_state_the_valence_model_and_round_trip_additively() {
        let mut third = [[[0.; 3]; 3]; 3];
        third[0][0][2] = -0.5;
        let octupole = super::EcpOctupole {
            convention: "paired-ecp-frozen-spherical-core-moments/1".into(),
            traceless_au: third,
            debye_angstrom_squared: third,
            origin_bohr: [0., 0., 1.5],
            electron_count: 8.,
            replaced_core_electrons: 10,
            core_density: false,
            property_operator_correction: false,
        };
        let mut value = serde_json::to_value(&octupole).unwrap();
        assert_eq!(value["traceless_au"][0][0][2], -0.5);
        assert_eq!(value["replaced_core_electrons"], 10);
        assert_eq!(value["core_density"], false);
        assert_eq!(value["property_operator_correction"], false);
        value["future_field"] = true.into();
        assert_eq!(
            serde_json::from_value::<super::EcpOctupole>(value).unwrap(),
            octupole
        );
        let mut fourth = [[[[0.; 3]; 3]; 3]; 3];
        fourth[2][2][2][2] = 3.;
        let hexadecapole = super::EcpHexadecapole {
            convention: "paired-ecp-frozen-spherical-core-moments/1".into(),
            traceless_au: fourth,
            debye_angstrom_cubed: fourth,
            origin_bohr: [0.; 3],
            electron_count: 1.,
            replaced_core_electrons: 10,
            core_density: false,
            property_operator_correction: false,
        };
        let mut value = serde_json::to_value(&hexadecapole).unwrap();
        assert_eq!(value["debye_angstrom_cubed"][2][2][2][2], 3.);
        value["future_field"] = true.into();
        assert_eq!(
            serde_json::from_value::<super::EcpHexadecapole>(value).unwrap(),
            hexadecapole
        );
    }
}
