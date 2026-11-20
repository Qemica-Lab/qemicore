//! Complete-species isotope mixture thermochemistry and retained counting evidence.
use crate::{error::Warning, schema::result::ThermoBlock};
use serde::{Deserialize, Serialize};

/// Explicit geometry, complete-work and local model/agreement controls.
/// Thermal conditions/scales come from engine.thermo; no defaults are inferred here.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IsotopeThermoSpec {
    /// Proper fit RMS tolerance, Bohr.
    pub rms_tolerance_bohr: f64,
    /// Maximum eligible same-element target attempts in exhaustive search.
    pub max_search_nodes: u64,
    /// Retained full-group ceiling, also used for pre-SCF memory/work admission.
    pub max_group_order: usize,
    /// Maximum ordered closure products.
    pub max_group_products: u64,
    /// Maximum complete assignment/group action applications.
    pub max_action_applications: u64,
    /// Maximum entrywise Hessian covariance residual divided by max absolute H.
    pub hessian_relative_tolerance: f64,
    /// Maximum within-orbit sorted frequency difference, cm^-1.
    pub frequency_tolerance_cm1: f64,
    /// Maximum within-orbit principal-moment relative difference.
    pub inertia_relative_tolerance: f64,
    /// Maximum within-orbit ZPE/U/H/G difference, Hartree.
    pub energy_tolerance_hartree: f64,
    /// Maximum within-orbit difference in each entropy term, Hartree/K.
    pub entropy_tolerance_hartree_per_kelvin: f64,
    /// Positive ceiling on (G+2)*81*N^2 covariance work proxy.
    pub max_symmetry_work: u64,
}

/// One full-group geometric operation, in original lexicographic order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeThermoOperation {
    /// Target site of each original site.
    pub permutation: Vec<usize>,
    /// Unweighted RMS residual, Bohr.
    pub rms_error_bohr: f64,
    /// Largest site residual, Bohr.
    pub maximum_error_bohr: f64,
}

/// Complete original assignment correction and its exact species map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeThermoComponent {
    /// Index into the complete species array.
    pub species: usize,
    /// Original group operation mapping this assignment to its representative.
    pub operation_to_representative: usize,
    /// Every group operation fixing this assignment; no scalar-only inference.
    pub stabilizer_operations: Vec<usize>,
    /// Principal moments in electron-mass*Bohr^2, ascending.
    pub inertia_au: [f64; 3],
    /// Native pure-component correction at common total pressure, no mixing term.
    pub correction: ThermoBlock,
    /// Actual native component warnings, including harmonic soft-mode warnings.
    pub warnings: Vec<Warning>,
}

/// Complete species orbit plus observed numerical agreement with its representative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeThermoSpecies {
    /// Least original assignment index.
    pub representative: usize,
    /// Every original assignment in ascending order.
    pub members: Vec<usize>,
    /// Deterministic sum of original member weights, not renormalized.
    pub probability: f64,
    /// Maximum signed-mode frequency difference, cm^-1.
    pub frequency_difference_cm1: f64,
    /// Maximum relative principal-moment difference.
    pub inertia_relative_difference: f64,
    /// Maximum component energy difference, Hartree.
    pub energy_difference_hartree: f64,
    /// Maximum component entropy-term difference, Hartree/K.
    pub entropy_difference_hartree_per_kelvin: f64,
}

/// Local harmonic covariance check, not a whole electronic-model certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeThermoModelCheck {
    /// proper, linear-kernel or atomic-kernel.
    pub kind: String,
    /// Original proper operation index or kernel generator index (linear is zero).
    pub index: usize,
    /// Laboratory-frame proper rotation.
    pub rotation: [[f64; 3]; 3],
    /// Geometric RMS residual, Bohr.
    pub geometry_rms_error_bohr: f64,
    /// Maximum entrywise normalized Hessian covariance residual.
    pub hessian_relative_residual: f64,
}

/// Corrections to common electronic energy, Hartree; entropies Hartree/K.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeMixtureCorrection {
    /// Weighted ZPE correction.
    pub zero_point_energy: f64,
    /// Weighted U-E_elec, including ZPE.
    pub thermal_energy: f64,
    /// Weighted H-E_elec.
    pub enthalpy: f64,
    /// H correction minus temperature times full mixture entropy.
    pub gibbs: f64,
    /// Weighted translational entropy at common total pressure.
    pub entropy_translational: f64,
    /// Weighted rotational entropy with actual stabilizers.
    pub entropy_rotational: f64,
    /// Weighted native harmonic/quasi-RRHO vibrational entropy.
    pub entropy_vibrational: f64,
    /// Weighted native electronic multiplicity entropy.
    pub entropy_electronic: f64,
    /// Ideal species dilution, counted once over complete proper-action orbits.
    pub entropy_mixing: f64,
    /// Sum of all component terms plus mixing.
    pub entropy: f64,
}

/// Ordinary shared-reference complete isotope mixture correction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IsotopeThermoBlock {
    /// Workflow/reference convention.
    pub method: String,
    /// Native thermal composition convention.
    pub native_method: String,
    /// Native complete geometric action convention.
    pub symmetry_method: String,
    /// Native complete species action convention.
    pub species_method: String,
    /// Explicit model, empirical convention and physical-validation limitations.
    pub model_note: String,
    /// Resolved numerical/work controls; thermal conditions are in each component.
    pub request: IsotopeThermoSpec,
    /// Common unchanged primary electronic energy, Hartree, not included in corrections.
    pub reference_energy_hartree: f64,
    /// Zero; reuses primary reference and common derivative data.
    pub additional_scf_evaluations: usize,
    /// Complete proper geometric action.
    pub operations: Vec<IsotopeThermoOperation>,
    /// Actual eligible attempts, including pruned attempts.
    pub search_nodes: u64,
    /// Actual full closure products.
    pub group_products: u64,
    /// Actual K*G assignment action applications.
    pub action_applications: u64,
    /// Actual (G+2)*81*N^2 work proxy, not elapsed time or FLOPs.
    pub symmetry_work: u64,
    /// Original assignment order, aligned with sibling isotope_spectrum.components.
    pub components: Vec<IsotopeThermoComponent>,
    /// Complete species orbits and agreement evidence.
    pub species: Vec<IsotopeThermoSpecies>,
    /// Every proper operation and continuous-kernel covariance check.
    pub model_checks: Vec<IsotopeThermoModelCheck>,
    /// Grouped probability sum, without normalization.
    pub total_probability: f64,
    /// Grouped minus original probability total; numerical evidence only.
    pub probability_sum_difference: f64,
    /// Complete mixture corrections including species mixing once.
    pub correction: IsotopeMixtureCorrection,
}
