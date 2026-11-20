//! Opt-in full-motion counting and its complete fresh model-correspondence evidence.
use serde::{Deserialize, Serialize};

/// Explicit group, chart, polynomial and finite-work controls; no inferred gates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RotorCountingSpec {
    /// Maximum-atom axial displacement gate, Bohr.
    pub axial_position_tolerance_bohr: f64,
    /// Whole-reference proper-fit RMS gate, Bohr.
    pub external_rms_tolerance_bohr: f64,
    /// Augmented-fragment proper-fit RMS gate, Bohr.
    pub fragment_rms_tolerance_bohr: f64,
    /// Minimum eigenvalue of the unit mass-tangent Gram matrix.
    pub minimum_tangent_eigenvalue: f64,
    /// Minimum off-axis chart-arm sine, in (0, 1].
    pub minimum_chart_sine: f64,
    /// Circular action-composition gate, radians, in (0, pi).
    pub angular_tolerance_radians: f64,
    /// Whole summed-potential Fourier envelope gate, Hartree.
    pub potential_tolerance_hartree: f64,
    /// Inertia envelope / destination mean gate, in (0, 1).
    pub relative_inertia_tolerance: f64,
    /// Whole assignment ceiling for each native axial search.
    pub max_axial_search_nodes: u64,
    /// Whole-reference bijection assignment ceiling.
    pub max_external_search_nodes: u64,
    /// Whole-model bijection assignment ceiling.
    pub max_model_search_nodes: u64,
    /// Complete retained group-order ceiling, 1..=65536.
    pub max_group_order: u32,
    /// Shared external/joint permutation-product ceiling.
    pub max_group_products: u64,
    /// Generator-times-member angular-product ceiling.
    pub max_action_products: u64,
    /// Operation-times-coordinate polynomial-comparison ceiling.
    pub max_model_comparisons: u64,
}

/// Proper whole-reference permutation and its fit residuals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorProperOperation {
    /// Global input atom to target atom.
    pub permutation: Vec<usize>,
    /// Unweighted RMS residual, Bohr.
    pub rms_error_bohr: f64,
    /// Maximum residual of the same fit, Bohr.
    pub maximum_error_bohr: f64,
}

/// One complete model permutation with augmented-fragment fit residuals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorModelOperation {
    /// Global input atom to target atom.
    pub permutation: Vec<usize>,
    /// Per-augmented-fragment [RMS, maximum] residuals in Bohr.
    pub fragment_errors_bohr: Vec<[f64; 2]>,
}

/// One admitted cyclic generator and all of its powers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorCyclicGroup {
    /// Exact finite order.
    pub order: u32,
    /// Global target atom for each fragment atom.
    pub generator: Vec<usize>,
    /// Maximum atom residual of every power, starting with identity, Bohr.
    pub power_errors_bohr: Vec<f64>,
}

/// One decided candidate cyclic order, including rejected orders.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorCyclicTrial {
    /// Tested order.
    pub order: u32,
    /// First complete accepted witness, or absence after complete rejection.
    pub group: Option<RotorCyclicGroup>,
}

/// Complete axial evidence for one resolved fragment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorAxialFragment {
    /// Sorted global atom indices, including the fixed pivot.
    pub atoms: Vec<usize>,
    /// Maximum perpendicular extent from the axis, Bohr.
    pub radial_extent_bohr: f64,
    /// Every tested candidate order.
    pub trials: Vec<RotorCyclicTrial>,
    /// Resolved maximal cyclic order; unresolved fragments cannot reach a job result.
    pub order: u32,
}

/// Fresh all-power axial evidence; its repeat is not a thermal divisor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorAxialSymmetry {
    /// Canonical bridge axis.
    pub axis: [usize; 2],
    /// First- and second-pivot resolved fragments.
    pub fragments: [RotorAxialFragment; 2],
    /// Geometric least-common-multiple repeat only.
    pub relative_repeat_order: u32,
    /// Total assignment attempts across both fragments.
    pub search_nodes: u64,
}

/// Exact complete-group orders, not a per-axis factorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorGroupOrders {
    /// Reference proper rigid subgroup order.
    pub external: u32,
    /// Full rigid-torsion model group order.
    pub joint: u32,
    /// Joint/external subgroup index; the external subgroup need not be normal.
    pub internal_index: u32,
}

/// Complete freshly reconstructed geometric evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorGroupEvidence {
    /// All admitted whole-reference proper fits.
    pub external_operations: Vec<RotorProperOperation>,
    /// Rigid components augmented with opposite hinge pivots.
    pub augmented_fragments: Vec<Vec<usize>>,
    /// All admitted model permutations and their fragment fits.
    pub model_operations: Vec<RotorModelOperation>,
    /// Both axial groups for every canonical selected axis.
    pub axial_symmetries: Vec<RotorAxialSymmetry>,
    /// Complete unit mass-tangent Gram spectrum.
    pub tangent_eigenvalues: Vec<f64>,
    /// Canonical distinct joint generators.
    pub generators: Vec<Vec<usize>>,
    /// Additional combined-motion generators beyond reference symmetries.
    pub compound_generators: Vec<Vec<usize>>,
    /// Every joint permutation in canonical order.
    pub permutations: Vec<Vec<usize>>,
    /// Exact finite counts.
    pub orders: RotorGroupOrders,
    /// Whole-reference assignment attempts.
    pub external_search_nodes: u64,
    /// Whole-model assignment attempts.
    pub model_search_nodes: u64,
    /// All external/joint products audited during group construction.
    pub group_products: u64,
}

/// Canonical independent model whose coefficients were checked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorCountingModel {
    /// Canonical undirected axis.
    pub axis: [usize; 2],
    /// Explicit potential constant, Hartree.
    pub potential_offset_hartree: f64,
    /// Cosine/sine potential coefficients, Hartree, starting at harmonic one.
    pub potential_coefficients_hartree: Vec<[f64; 2]>,
    /// Inertia Fourier constant, electron-mass Bohr squared.
    pub inertia_mean_au: f64,
    /// Cosine/sine inertia coefficients in the same units.
    pub inertia_coefficients_au: Vec<[f64; 2]>,
}

/// One angular pullback per nuclear permutation, without deduplicating its kernel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorAngularAction {
    /// Output coordinate `i` reads input coordinate `axis_map[i]`.
    pub axis_map: Vec<usize>,
    /// Added reference phases, in [-pi, pi), radians.
    pub phases_radians: Vec<f64>,
}

/// Complete analytic polynomial comparison for one nuclear permutation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorModelCheck {
    /// Per-coordinate potential difference envelopes, Hartree.
    pub potential_errors_hartree: Vec<f64>,
    /// Sum over all coordinate potential errors, Hartree.
    pub total_potential_error_hartree: f64,
    /// Per-coordinate inertia difference envelopes / destination means.
    pub relative_inertia_errors: Vec<f64>,
    /// Every potential and inertia gate passed.
    pub accepted: bool,
}

/// Adopted joint counting and full fresh correspondence evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorCountingBlock {
    /// Exact requested gates and ceilings.
    pub settings: RotorCountingSpec,
    /// Canonical sorted undirected axes.
    pub axes: Vec<[usize; 2]>,
    /// Rebuilt group, including compound motions and all fits.
    pub group: RotorGroupEvidence,
    /// Canonical fitted models with full-circle individual spectra.
    pub models: Vec<RotorCountingModel>,
    /// [left arm, first pivot, second pivot, right arm] for each coordinate.
    pub charts: Vec<[usize; 4]>,
    /// One full action per nuclear permutation, in group-permutation order.
    pub actions: Vec<RotorAngularAction>,
    /// Maximum audited circular phase residual, radians.
    pub maximum_composition_error_radians: f64,
    /// Audited angular products.
    pub action_products: u64,
    /// All potential and inertia checks; none may be omitted or rejected.
    pub checks: Vec<RotorModelCheck>,
    /// Completed operation/coordinate comparisons.
    pub model_comparisons: u64,
    /// Rotational symmetry number from the pre-adoption harmonic calculation.
    pub previous_external_order: u32,
    /// Change to rotational entropy when adopting the native external order, Eh/K.
    pub external_entropy_adjustment_hartree_per_kelvin: f64,
    /// One joint/external-index adjustment to combined torsional entropy, Eh/K.
    pub internal_entropy_adjustment_hartree_per_kelvin: f64,
}
