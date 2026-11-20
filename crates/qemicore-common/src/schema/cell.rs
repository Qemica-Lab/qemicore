//! Periodic job/result data only. Geometry and electrostatics live in `pbc`.
use super::cell_fit::{CellFitResult, CellFitSettings, CellFitSpec};
use super::phonon_fit::{
    CellPhononConductivitySpec, CellPhononConvergenceSpec, CellPhononInvarianceSpec,
    CellPhononQhaSpec, CellPhononRegressionSpec, CellPhononTdepSpec, PhononAmplitudeConvergence,
    PhononConductivityResult, PhononInvarianceResult, PhononQhaResult, PhononRegressionReport,
    PhononTdepResult,
};
use super::space_group::{SpaceGroupResult, SpaceGroupSettings, SpaceGroupSpec};
use crate::units::{Charge, Energy, Length};
use serde::{Deserialize, Serialize};

/// Explicit crystal import and method-specific periodic calculation request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellSpec {
    /// Periodicity along the input cell's lattice vectors; never inferred from vacuum.
    pub periodic: [bool; 3],
    /// Cartesian matching tolerance in Bohr, required for CIF and refused for POSCAR.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cif_tolerance_bohr: Option<Length>,
    /// CIF data block, without `data_`; absent requires a single block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cif_block: Option<String>,
    /// One elementary charge per expanded site, in result site order: signed
    /// point charges for EWALD, nonnegative reference charges for PERIODIC-BADER.
    /// Neither nuclear charge nor `mol.charge` supplies these values. A
    /// plane-wave job has none and may leave the key out; it is always written.
    #[serde(default)]
    pub charges_e: Vec<Charge>,
    /// Explicit finite-sum controls, required only for EWALD jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ewald: Option<EwaldSpec>,
    /// Independent supplied-density population job, not an Ewald correction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bader: Option<super::periodic_bader::Spec>,
    /// Optional element-resolved geometric diagnostics; never changes the Ewald cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<CellSymmetrySpec>,
    /// Independent automatic noisy-symmetry diagnostics; never changes Ewald inputs.
    /// All physical/work controls and a positive native workspace quota are explicit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub automatic_symmetry: Option<super::automatic_symmetry::Spec>,
    /// Optional regular reciprocal mesh reduced by the natively detected structural
    /// group. Geometry only: nothing is sampled on it and Ewald inputs are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kmesh: Option<CellKmeshSpec>,
    /// Plane-wave Kohn–Sham controls: required by `method.method = "PW-DFT"`
    /// and refused by every other periodic method. Absent, key and all, from
    /// every job that is not plane-wave DFT, whose identity is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plane_wave: Option<PlaneWaveSpec>,
    /// Band-structure controls, for `task.prop = "bands"` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bands: Option<PlaneWaveBandsSpec>,
    /// Density-of-states controls, for `task.prop = "dos"` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dos: Option<PlaneWaveDosSpec>,
    /// Rung sequence of the measured `(cutoff, k-mesh)` ladder, for an energy
    /// job with `task.target` in meV/atom only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ladder: Option<PlaneWaveLadderSpec>,
    /// Wannierisation controls, for `task.prop = "downfold"` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wannier: Option<WannierSpec>,
    /// Interaction, measurement and export controls of a downfolded model,
    /// for `task.prop = "downfold"` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downfold: Option<DownfoldSpec>,
    /// Thresholds and constraints of a relaxation of the cell and the atoms
    /// in it, for `task.prop = "optimize"` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relax: Option<CellRelaxSpec>,
    /// Gaussian Bloch controls: required by the Gaussian periodic methods
    /// (`method.method = "GTO-HF"`, `"GTO-DFT"`, `"GTO-MP2"`) and refused by
    /// every other periodic method. Absent, key and all, from every other
    /// job, whose identity is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gaussian: Option<GaussianCellSpec>,
    /// Finite-displacement phonon controls, for `task.prop = "phonons"` of a
    /// plane-wave job only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phonons: Option<CellPhononSpec>,
    /// Controls of the macroscopic dielectric tensor, for
    /// `task.prop = "dielectric"` of a plane-wave job only. Every member is
    /// optional and enters the run id only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dielectric: Option<CellDielectricSpec>,
    /// The materials terms of the error budget of a plane-wave job: the
    /// calibrated pseudopotential term and, on a ladder, the extrapolated
    /// distance of the last rung from convergence. Opt-in: absent, key and
    /// all, from every job that does not ask, whose budget and identity are
    /// unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<CellBudgetSpec>,
    /// `"noncollinear"`: two-component spinor bands with a magnetisation
    /// vector (`qemicore_pw::noncollinear`), plane-wave energy jobs only.
    /// Absent, the spin is `cell.plane_wave.spin`'s. Enters the identity
    /// only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<String>,
    /// Starting moment vector of every atom of a non-collinear run, in site
    /// order, Cartesian, Bohr magnetons. Read with `spin = "noncollinear"`
    /// only; every moment zero when absent, and absence is that identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moments: Option<Vec<[f64; 3]>>,
    /// Spin–orbit coupling through the bundled fully relativistic
    /// pseudopotentials, chosen automatically. Read with `spin =
    /// "noncollinear"` only; `false` when absent (written back).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_orbit: Option<bool>,
    /// Controls of a plane-wave `task.prop = "gw"` (research track): the
    /// mesh, bands, dielectric cutoff and states of a periodic G₀W₀ run.
    /// Read by that property only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gw: Option<Box<super::gw::CellGwSpec>>,
    /// Controls of a plane-wave `task.prop = "qdet"` (research track): the
    /// point defect, its supercell and the quantum defect embedding over its
    /// localised orbitals. Read by that property only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qdet: Option<Box<super::quantum_solvers::CellQdetSpec>>,
}

/// The materials terms of a plane-wave budget (`qemicore_resource::materials`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellBudgetSpec {
    /// Quantile level `q` of the pseudopotential term, strictly between 0
    /// and 1: the `⌈(n + 1)q⌉`-th smallest of the `n` calibration Δ values.
    /// Default: 0.9.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pseudopotential_quantile: Option<f64>,
    /// The asymptotic form the ladder's cutoff and k-mesh sequences are
    /// extrapolated with: `"geometric"`, `"power_law"` or
    /// `{"fixed_power": p}`. Needs `task.target` (a ladder); absent, no
    /// extrapolation is made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extrapolate: Option<CellExtrapolateSpec>,
    /// The downfolding term (`qemicore_resource::materials::downfolding`) of
    /// a downfold job: the downfolded model's parameter uncertainties
    /// propagated into its energy per site by a model solver. Read by
    /// `task.prop = "downfold"` with interactions only; absent, nothing of it
    /// runs and the budget is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downfolding: Option<CellDownfoldingBudgetSpec>,
}

/// The model solver the downfolding term differentiates, and its model.
///
/// The one-band model is the downfold job's own: `U` its on-site element,
/// `t` its nearest-neighbour hopping. The solver is the caller's choice:
/// exact diagonalisation of a finite cluster (`"ed"`, with the cluster's
/// shape and filling) or single-site DMFT on the Bethe lattice of
/// half-bandwidth `2|t|` at half filling (`"dmft_bethe"`, with its bath).
/// A model of several functions per cell goes to exact diagonalisation of a
/// Hubbard–Kanamori cluster (`"kanamori"`, with its cells, filling and
/// form): `U` the mean on-site element, `U′` the mean off-diagonal
/// density–density element, `J` the mean off-diagonal exchange element, the
/// levels and hoppings the model's `H(R)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellDownfoldingBudgetSpec {
    /// `"ed"`, `"dmft_bethe"` or `"kanamori"`.
    pub solver: String,
    /// `"chain"` or `"rectangle"`: the cluster of `"ed"`, required by it and
    /// refused by `"dmft_bethe"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lattice: Option<String>,
    /// Sites along the first direction of the cluster (`"ed"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lx: Option<u32>,
    /// Sites along the second direction of a rectangle (`"ed"`); a chain
    /// takes none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ly: Option<u32>,
    /// `"open"` or `"periodic"` for every direction, or one per direction of
    /// a rectangle (`"ed"`). Default: open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary: Option<super::lattice_model::ModelBoundarySpec>,
    /// `[N↑, N↓]`, the sector the cluster is solved in (`"ed"`,
    /// `"kanamori"`), required by both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filling: Option<[u32; 2]>,
    /// Cells of the Kanamori cluster (`"kanamori"`), each holding every
    /// function of the model, joined along the first lattice vector with open
    /// ends. Default: one cell. Written into the canonical document only
    /// when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cells: Option<u32>,
    /// `"full"` (the default: density–density, spin-flip and pair-hopping
    /// terms) or `"density_density"` (`"kanamori"`). Written into the
    /// canonical document only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub form: Option<String>,
    /// Bath sites of the DMFT impurity (`"dmft_bethe"`), one to five.
    /// Default: the loop's own, 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bath_sites: Option<u32>,
    /// `"linear"` (the default: correlated errors) or `"quadrature"`
    /// (independence assumed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combination: Option<String>,
}

/// The form of a convergence extrapolation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum CellExtrapolateSpec {
    /// `"geometric"` or `"power_law"`.
    Named(String),
    /// `E∞ + A x^{−p}` with `p` given.
    FixedPower(CellFixedPowerSpec),
}

/// A power law of given exponent.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellFixedPowerSpec {
    /// The exponent `p`, finite and positive.
    pub fixed_power: f64,
}

/// The sampling of the independent-particle polarisation behind a
/// macroscopic dielectric tensor. Every member left out takes the job
/// layer's stated default and is not written into the canonical document.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellDielectricSpec {
    /// Divisions of the Γ-centred mesh the Bloch states are solved on.
    /// Default: `cell.plane_wave.kmesh.divisions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<[u32; 3]>,
    /// Number of lowest bands in the sum, occupied and empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bands: Option<u32>,
    /// Dielectric cutoff on `|q+G|²/2`, in Hartree: the local fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff_ha: Option<f64>,
    /// `"rpa"` (the random-phase tensor of Bloch states on a mesh, the
    /// default) or `"dfpt"` (`ε∞` and the Born charges by
    /// density-functional perturbation theory at Γ, which reads none of the
    /// members above). Enters the identity only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<DielectricMethod>,
}

/// How a plane-wave dielectric tensor is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DielectricMethod {
    /// The random-phase approximation from the k·p limit of the
    /// independent-particle polarisation, with local fields.
    Rpa,
    /// Density-functional perturbation theory at Γ: `ε∞` with the
    /// exchange–correlation kernel, and the Born effective charges.
    Dfpt,
}

/// Bounded native geometric search, independent of the supplied point charges.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellSymmetrySpec {
    /// Optional supplied-frame fit before detection; Ewald geometry is untouched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<CellFitSpec>,
    /// Positive Cartesian site-matching tolerance, in Bohr.
    pub tolerance_bohr: Length,
    /// Analyze a separately retained primitive cell instead of the input basis.
    #[serde(default)]
    pub primitive: bool,
    /// Optional conventional geometry derived from the retained primitive cell.
    /// Requires `primitive = true`; never changes the Ewald calculation basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conventional: Option<ConventionalCellSpec>,
    /// Optional Hall/Wyckoff reference assignment; requires primitive and conventional.
    /// A separate shifted diagnostic frame, never a replacement for Ewald geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space_group: Option<SpaceGroupSpec>,
    /// Maximum integer-vector trials in each native search.
    pub max_vector_trials: u64,
    /// Maximum candidate rotation triples in each native search.
    pub max_rotation_trials: u64,
    /// Maximum whole-motif candidate tests in each native search.
    pub max_site_tests: u64,
}

/// Result settings accept additive fields independently of strict job input.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellSymmetrySettings {
    /// Explicit fitting controls, absent for legacy unchanged-geometry diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<CellFitSettings>,
    /// Cartesian site-matching tolerance, in Bohr.
    pub tolerance_bohr: Length,
    /// Whether the analyzed basis is the separately retained primitive cell.
    pub primitive: bool,
    /// Explicit conventional-cell controls, absent for legacy diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conventional: Option<ConventionalCellSettings>,
    /// Explicit Hall/Wyckoff controls, absent for legacy diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space_group: Option<SpaceGroupSettings>,
    /// Integer-vector ceiling per search.
    pub max_vector_trials: u64,
    /// Candidate-rotation ceiling per search.
    pub max_rotation_trials: u64,
    /// Candidate whole-motif ceiling per search.
    pub max_site_tests: u64,
}

impl From<CellSymmetrySpec> for CellSymmetrySettings {
    fn from(s: CellSymmetrySpec) -> Self {
        Self {
            fit: s.fit.map(Into::into),
            tolerance_bohr: s.tolerance_bohr,
            primitive: s.primitive,
            conventional: s.conventional.map(Into::into),
            space_group: s.space_group.map(Into::into),
            max_vector_trials: s.max_vector_trials,
            max_rotation_trials: s.max_rotation_trials,
            max_site_tests: s.max_site_tests,
        }
    }
}

/// Element-resolved geometric diagnostics, not charge or electronic symmetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellSymmetryResult {
    /// Separate fitted source for detection/reduction, never calculation geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<CellFitResult>,
    /// Version of the workflow diagnostic convention.
    pub method: String,
    /// Explicit request that produced these diagnostics.
    pub settings: CellSymmetrySettings,
    /// Original calculation cell, which is never replaced by this analysis.
    pub input_crystal_hash: String,
    /// Cell basis in which the operations below act.
    pub analyzed_crystal_hash: String,
    /// Complete affine operations in the analyzed cell's fractional coordinates.
    pub operations: Vec<CellOperation>,
    /// Geometric rotational quotient of these operations.
    pub point_group: CellPointGroup,
    /// Search counts for the analyzed cell, not both primitive-reduction searches.
    pub work: CellSymmetryWork,
    /// Separate primitive representation and source relation, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primitive: Option<PrimitiveCellResult>,
    /// Separate conventional basis; its operations act only on its own sites.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conventional: Option<ConventionalCellResult>,
    /// Separately origin-shifted reference frame and physical Hall/Wyckoff labels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space_group: Option<SpaceGroupResult>,
}

/// Caller-specified conventional-cell tolerances and work ceilings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ConventionalCellSpec {
    /// Dimensionless Niggli metric tolerance, in `1e-14..=1e-6`.
    pub relative_metric_tolerance: f64,
    /// Maximum elementary Niggli transformations; zero permits an already reduced cell.
    pub max_niggli_steps: u32,
    /// Maximum basal-plane swaps/shears; zero permits an already reduced plane.
    pub max_plane_steps: u32,
    /// Positive Cartesian reconstruction and group-validation tolerance, in Bohr.
    pub site_tolerance_bohr: Length,
    /// Maximum conservative whole-group site-matching target visits.
    pub max_matching_steps: u64,
}

/// Additive result counterpart of strict conventional-cell input controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ConventionalCellSettings {
    /// Dimensionless Niggli metric tolerance.
    pub relative_metric_tolerance: f64,
    /// Niggli work ceiling.
    pub max_niggli_steps: u32,
    /// Basal-plane reduction work ceiling.
    pub max_plane_steps: u32,
    /// Cartesian reconstruction/group tolerance, in Bohr.
    pub site_tolerance_bohr: Length,
    /// Whole-group matching work ceiling.
    pub max_matching_steps: u64,
}

impl From<ConventionalCellSpec> for ConventionalCellSettings {
    fn from(s: ConventionalCellSpec) -> Self {
        Self {
            relative_metric_tolerance: s.relative_metric_tolerance,
            max_niggli_steps: s.max_niggli_steps,
            max_plane_steps: s.max_plane_steps,
            site_tolerance_bohr: s.site_tolerance_bohr,
            max_matching_steps: s.max_matching_steps,
        }
    }
}

/// Geometry-only conventional representation; no origin or space-group assignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ConventionalCellResult {
    /// Motif and affine-group transport convention.
    pub method: String,
    /// Lattice-basis convention.
    pub basis_method: String,
    /// Primitive representation to which the transform and sources refer.
    pub source_primitive_hash: String,
    /// Conventional representation identity, distinct from the calculation cell.
    pub crystal_hash: String,
    /// Right-handed ordered vectors in the unchanged Cartesian body frame.
    pub vectors_bohr: [[Length; 3]; 3],
    /// Primitive-site-major, centering-coset-minor sites; coordinates stay unwrapped.
    pub sites: Vec<CellSite>,
    /// Integer rows M: `conventional[i] = sum_j M[i][j] primitive[j]`.
    pub transform: [[i64; 3]; 3],
    /// Absolute determinant; conventional-to-primitive volume and site-count ratio.
    pub index: u32,
    /// Translation centering P, C, I, F or R; not a space-group symbol.
    pub centering: String,
    /// Exact centering translations, each numerator divided by `index`.
    pub translation_numerators: Vec<[i64; 3]>,
    /// One source relation per conventional site. Compose with the primitive
    /// result's representatives to recover an original input-site representative.
    pub sources: Vec<ConventionalSiteSource>,
    /// Complete affine group acting in this conventional fractional basis only.
    pub operations: Vec<CellOperation>,
    /// Maximum measured Cartesian reconstruction residual; not an error bound.
    pub max_cartesian_residual_bohr: Length,
    /// Measured volume discrepancy; not an outward-rounded certificate.
    pub relative_volume_residual: f64,
    /// Actual Niggli transformations.
    pub niggli_steps: usize,
    /// Actual basal-plane swaps/shears.
    pub plane_steps: usize,
    /// Admitted upper bound on matching work, not measured runtime.
    pub matching_steps_bound: u64,
}

/// Primitive site and exact centering coset producing one conventional site.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ConventionalSiteSource {
    /// Index into the retained primitive sites, not the original input sites.
    pub primitive_site: usize,
    /// Index into the conventional result's translation numerators.
    pub centering_index: usize,
}

/// Additive result view of the native crystallographic point-group classifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellPointGroup {
    /// Classifier version.
    pub method: String,
    /// Hermann–Mauguin point-group class, not a space-group symbol.
    pub symbol: String,
    /// Geometric crystal system, not a Bravais-lattice assignment.
    pub crystal_system: String,
    /// Distinct rotation count, excluding translation multiplicity.
    pub order: u32,
    /// Whether the quotient contains inversion.
    pub centrosymmetric: bool,
    /// Whether every rotation is proper; not a molecular chirality assertion.
    pub preserves_handedness: bool,
    /// Counts in the order [1, 2, 3, 4, 6, -1, m, -3, -4, -6].
    pub operation_counts: [u32; 10],
}

/// Deterministic counts for one completed cell-preserving search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellSymmetryWork {
    /// Integer vectors visited.
    pub vector_trials: u64,
    /// Length-compatible rotation triples visited.
    pub rotation_trials: u64,
    /// Candidate whole-motif tests, excluding final group validation.
    pub site_tests: u64,
}

/// Source-relative primitive geometry; point charges are intentionally absent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PrimitiveCellResult {
    /// Fitted source identity when fitting was requested; absence means the
    /// original calculation cell, preserving historical unchanged-geometry output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_crystal_hash: Option<String>,
    /// Native reduction algorithm version.
    pub method: String,
    /// Primitive representation identity.
    pub crystal_hash: String,
    /// Ordered primitive vectors, not a standardized setting.
    pub vectors_bohr: [[Length; 3]; 3],
    /// Ordered representative sites in the primitive basis.
    pub sites: Vec<CellSite>,
    /// Integer row matrix H: primitive vectors = H * source vectors / multiplicity.
    pub numerator: [[i64; 3]; 3],
    /// Source volume and site count divided by their primitive counterparts.
    pub multiplicity: u32,
    /// Original-site index to primitive-site index.
    pub mapping: Vec<usize>,
    /// First original-site representative for each primitive site.
    pub representatives: Vec<usize>,
    /// Largest measured source-to-representative distance; not a certified bound.
    pub max_site_residual_bohr: Length,
}

/// Finite Ewald settings in atomic units. `cell.periodic` selects the boundary:
/// three periodic axes give the bulk conducting-boundary sum, exactly two the
/// slab sum with vacuum along the plane normal, exactly one the wire sum with
/// vacuum all around the periodic axis. A cell with no periodic axis is refused.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EwaldSpec {
    /// Inverse screening parameter, in Bohr.
    pub screening_length_bohr: Length,
    /// Spherical real-space cutoff, in Bohr.
    pub real_cutoff_bohr: Length,
    /// Reciprocal cutoff |G|²/2, in Hartree; for a slab, over the two-dimensional
    /// reciprocal lattice of the periodic vectors; for a wire, over the
    /// wavevectors of the one periodic vector, each of which must satisfy
    /// `(|G| * screening_length / 2)² <= 700`.
    pub reciprocal_cutoff_hartree: Energy,
    /// Net-charge policy, explicit even for neutral inputs. A slab or wire
    /// accepts `require_neutral` only.
    pub charge_policy: ChargePolicy,
    /// Real-space candidate ceiling.
    pub max_real_trials: u64,
    /// Reciprocal-space candidate ceiling.
    pub max_reciprocal_trials: u64,
}

/// No net-charge compensation is implicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ChargePolicy {
    /// Exactly zero under the deterministic charge sum.
    RequireNeutral,
    /// Explicit compensating uniform background.
    UniformBackground,
}

/// A site in the result's ordered lattice basis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellSite {
    /// Atomic number, independent of the electrostatic point charge.
    pub z: u32,
    /// Fractional position, in stored site order.
    pub fractional: [f64; 3],
}

/// Crystal representation and import provenance retained in every periodic result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellResult {
    /// Hash of the native `crystal/0.1` representation.
    pub crystal_hash: String,
    /// Ordered Cartesian lattice vectors, in Bohr.
    pub vectors_bohr: [[Length; 3]; 3],
    /// Periodicity along those vectors.
    pub periodic: [bool; 3],
    /// Ordered, expanded sites; point charges and forces use this order.
    pub sites: Vec<CellSite>,
    /// Input format as resolved by the workflow.
    pub format: String,
    /// Source-text identity (`cif-source/0.1` or `poscar-source/0.1`).
    pub source_hash: String,
    /// Additional CIF provenance; absent for POSCAR.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cif: Option<CifImport>,
    /// Native Ewald decomposition and explicit point-charge forces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ewald: Option<EwaldResult>,
    /// Rigorous bound on the energy the two Ewald cutoffs omit. Beside the native
    /// document, never inside it, so that document and its identity are unchanged.
    /// Absent in older results, for the slab and wire boundaries and where the
    /// bound is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ewald_truncation_bound: Option<EwaldTruncationBound>,
    /// Supplied periodic electronic-density analysis; no SCF/energy is implied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bader: Option<super::periodic_bader::Report>,
    /// Optional native geometry-only diagnostics, in their own explicitly named basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<CellSymmetryResult>,
    /// Complete automatic history and decision, separate from calculation geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub automatic_symmetry: Option<super::automatic_symmetry::report::Report>,
    /// Optional regular reciprocal mesh and its irreducible representatives.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kmesh: Option<CellKmeshResult>,
}

/// Source CIF interpretation, not an archival replacement for the source text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CifImport {
    /// Selected block code.
    pub block: String,
    /// Source asymmetric-site row for each expanded site.
    pub source_rows: Vec<usize>,
    /// Validated direct-fractional group; not an international type assignment.
    pub operations: Vec<CellOperation>,
    /// Geometry measurements in source units, without covariance propagation.
    pub uncertainties: Vec<CellUncertainty>,
    /// Names of unconsumed metadata tags; retain the source for their values.
    pub omitted_tags: Vec<String>,
}

/// Direct-fractional affine symmetry `f' = rotation*f + translation`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellOperation {
    /// Integer unimodular rotation.
    pub rotation: [[i32; 3]; 3],
    /// Fractional translation.
    pub translation: [f64; 3],
}

/// One reported geometry measurement uncertainty in the source CIF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellUncertainty {
    /// Source tag: lengths Angstrom, angles degrees, positions fractional.
    pub tag: String,
    /// Zero-based source row, or scalar cell field.
    pub row: Option<usize>,
    /// Nominal source value.
    pub value: f64,
    /// Standard uncertainty, in the same source units.
    pub standard_uncertainty: f64,
}

/// Typed view of the native `ewald/0.1` (bulk), `ewald/0.2` (slab) or
/// `ewald/0.3` (wire) document, retained without loss.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EwaldResult {
    /// Native document schema.
    pub schema: String,
    /// Boundary convention: `3d_tin_foil` (bulk), `2d_vacuum` (slab) or
    /// `1d_vacuum` (wire).
    pub boundary: String,
    /// Native crystal representation identity.
    pub crystal_hash: String,
    /// Signed point charges, one per result site.
    pub charges_e: Vec<Charge>,
    /// Actual finite-sum settings.
    pub settings: EwaldSettingsResult,
    /// Finite-sum energy decomposition.
    pub components_hartree: EwaldComponents,
    /// Cartesian point-charge forces, not electronic/nuclear forces.
    pub forces_hartree_per_bohr: Vec<[f64; 3]>,
    /// Analytic configurational cell stress; absent in older result documents
    /// and for the slab and wire boundaries, which report none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stress: Option<EwaldStress>,
    /// Candidate and retained-term counts.
    pub work: EwaldWork,
}

/// Upper bound on the magnitude of the energy that the real and reciprocal
/// cutoffs of one bulk (`3d_tin_foil`) Ewald sum omit, in exact arithmetic at the
/// given screening length. It follows from the lattice, the charge magnitudes
/// and the three finite-sum controls alone. Rounding of the retained sums,
/// forces, stress and electronic structure are outside it; it is loose by
/// construction and is not an estimate of the actual error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EwaldTruncationBound {
    /// Native derivation identity.
    pub method: String,
    /// Boundary convention the bound was derived for; only `3d_tin_foil`.
    pub boundary: String,
    /// Bound on the omitted real-space pair energy, in Hartree.
    pub real_hartree: Energy,
    /// Bound on the omitted reciprocal structure-factor energy, in Hartree.
    pub reciprocal_hartree: Energy,
    /// Sum of the two parts, in Hartree: the bound on the energy error.
    pub total_hartree: Energy,
}

/// Point-charge Ewald cell derivative at fixed fractional sites and screening
/// width, away from cutoff crossings. Neither electronic nor kinetic stress.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EwaldStress {
    /// Native derivative implementation identity.
    pub algorithm: String,
    /// Positive dE/dstrain / volume; pressure has the opposite trace convention.
    pub convention: String,
    /// Symmetric Cartesian stress tensor, in Hartree/Bohr cubed.
    pub tensor_hartree_per_bohr3: [[f64; 3]; 3],
    /// -trace(stress)/3; excludes kinetic pressure.
    pub pressure_hartree_per_bohr3: f64,
}

/// Actual settings, accepting additive result fields independently of strict input.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EwaldSettingsResult {
    /// Inverse screening parameter in Bohr.
    pub screening_length_bohr: Length,
    /// Real-space cutoff in Bohr.
    pub real_cutoff_bohr: Length,
    /// Reciprocal kinetic cutoff in Hartree.
    pub reciprocal_cutoff_hartree: Energy,
    /// Explicit net-charge treatment.
    pub charge_policy: ChargePolicy,
    /// Real candidate ceiling.
    pub max_real_trials: u64,
    /// Reciprocal candidate ceiling.
    pub max_reciprocal_trials: u64,
}

/// Truncated energy components; not a cutoff-error certificate. For the bulk
/// boundary [`EwaldTruncationBound`] bounds what the total omits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EwaldComponents {
    /// Screened real-space pair sum.
    pub real: Energy,
    /// Reciprocal structure-factor sum; for a slab, the in-plane reciprocal sum
    /// plus the zero-wavevector planar term; for a wire, the axial reciprocal
    /// sum plus the zero-wavevector line term.
    pub reciprocal: Energy,
    /// Gaussian self correction.
    pub self_correction: Energy,
    /// Explicit uniform-background correction, if selected; zero for a slab or wire.
    pub background: Energy,
    /// Deterministically combined total.
    pub total: Energy,
}

/// Reproducible search accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EwaldWork {
    /// Real candidates.
    pub real_trials: u64,
    /// Reciprocal candidates.
    pub reciprocal_trials: u64,
    /// Included real terms.
    pub real_terms: u64,
    /// Included nonzero reciprocal vectors, counting both signs.
    pub reciprocal_vectors: u64,
}

/// Regular reciprocal mesh request. Every control is explicit; nothing here is a
/// default sampling density and no electronic quantity is evaluated on the mesh.
/// An axis is offset by half a grid step exactly when `(Monkhorst-Pack and an
/// even count) != half_shift`; job resolution rewrites equivalent
/// centering/half-shift spellings of one point set to a single one.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellKmeshSpec {
    /// Subdivisions along each reciprocal lattice direction; an open axis takes 1.
    pub divisions: [u32; 3],
    /// Gamma or Monkhorst-Pack centering.
    pub centering: KmeshCentering,
    /// Additional half-grid-step shift per axis, modulo a full grid step.
    #[serde(default)]
    pub half_shift: [bool; 3],
    /// Explicit assertion that the eventual observable permits `k -> -k`. The
    /// structure alone cannot establish it; false leaves the mesh unreduced by it.
    pub time_reversal: bool,
    /// Positive Cartesian site-matching tolerance of the symmetry search, in Bohr.
    pub tolerance_bohr: Length,
    /// Maximum integer-vector trials in the native search.
    pub max_vector_trials: u64,
    /// Maximum candidate rotation triples in the native search.
    pub max_rotation_trials: u64,
    /// Maximum whole-motif candidate tests in the native search.
    pub max_site_tests: u64,
}

/// Regular mesh centering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum KmeshCentering {
    /// Contains the reciprocal origin unless additionally half-shifted.
    Gamma,
    /// Half-step offset on even subdivision counts; odd counts equal Gamma.
    MonkhorstPack,
}

/// Result settings accept additive fields independently of strict job input.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellKmeshSettings {
    /// Subdivisions along each reciprocal lattice direction.
    pub divisions: [u32; 3],
    /// Gamma or Monkhorst-Pack centering.
    pub centering: KmeshCentering,
    /// Additional half-grid-step shift per axis.
    pub half_shift: [bool; 3],
    /// Whether `k -> -k` was asserted by the request.
    pub time_reversal: bool,
    /// Cartesian site-matching tolerance, in Bohr.
    pub tolerance_bohr: Length,
    /// Integer-vector ceiling of the search.
    pub max_vector_trials: u64,
    /// Candidate-rotation ceiling of the search.
    pub max_rotation_trials: u64,
    /// Candidate whole-motif ceiling of the search.
    pub max_site_tests: u64,
}

impl From<CellKmeshSpec> for CellKmeshSettings {
    fn from(s: CellKmeshSpec) -> Self {
        Self {
            divisions: s.divisions,
            centering: s.centering,
            half_shift: s.half_shift,
            time_reversal: s.time_reversal,
            tolerance_bohr: s.tolerance_bohr,
            max_vector_trials: s.max_vector_trials,
            max_rotation_trials: s.max_rotation_trials,
            max_site_tests: s.max_site_tests,
        }
    }
}

/// Irreducible representatives of a regular mesh under the detected structural
/// group of the calculation cell. No electronic energy, k-point convergence or
/// magnetic symmetry is implied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellKmeshResult {
    /// Version of the workflow diagnostic convention.
    pub method: String,
    /// Schema of the native mesh document that `mesh_hash` identifies.
    pub mesh_schema: String,
    /// Resolved request that produced this mesh. Centering and half shifts are
    /// the one spelling job resolution keeps for the point set, which can differ
    /// from an equivalent spelling that was written.
    pub settings: CellKmeshSettings,
    /// Calculation cell whose operations reduce the mesh; never replaced.
    pub input_crystal_hash: String,
    /// Identity of the complete native mesh document: crystal, controls, validated
    /// operations, representatives and the full-to-irreducible map.
    pub mesh_hash: String,
    /// Number of points of the unreduced mesh.
    pub full_points: u64,
    /// Affine operations of the detected group, in the calculation-cell basis.
    pub operations: u64,
    /// Representatives ordered by lowest full-grid index in each orbit.
    pub points: Vec<CellKmeshPoint>,
    /// Largest full mesh whose index map is stored below.
    pub full_to_irreducible_limit: u64,
    /// Index into `points` for every full-grid address, third axis fastest.
    /// Absent above the limit; `mesh_hash` covers the map either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_to_irreducible: Option<Vec<u64>>,
    /// Search counts of the detection that supplied the operations.
    pub work: CellSymmetryWork,
}

/// One orbit representative and its integration weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellKmeshPoint {
    /// Reciprocal fractional coordinates in `[0,1)`, not a first-zone wedge.
    pub fractional: [f64; 3],
    /// Exact count of full-mesh points in this orbit.
    pub multiplicity: u64,
    /// Multiplicity divided by the full mesh size; no spin factor.
    pub weight: f64,
}

/// Plane-wave Kohn–Sham controls of a `PW-DFT` job (`qemicore-pw`). Only the
/// cutoff and the mesh have no default; job resolution writes every other
/// member into the canonical document, so a default spelled out and a default
/// left out are one identity. `method.basis` means nothing here: the basis is
/// the cutoff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveSpec {
    /// Wavefunction kinetic-energy cutoff in Hartree; the first rung of a ladder.
    pub cutoff_ha: f64,
    /// Regular k mesh; the first rung of a ladder.
    pub kmesh: PlaneWaveMeshSpec,
    /// Band filling. Default: fixed occupations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occupations: Option<PlaneWaveOccupationsSpec>,
    /// Spin treatment. Default: unpolarised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<PlaneWaveSpinSpec>,
    /// Bands beyond those that hold the electrons. Default: the engine's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_bands: Option<u32>,
    /// Net cell charge in elementary charges, compensated by a uniform
    /// background. Default: zero. `mol.charge` is not read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charge: Option<f64>,
    /// What reduces the mesh. Default: time reversal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<PlaneWaveSymmetry>,
    /// Accept a cutoff below the pseudopotential source's low hint, with a
    /// warning. Default: false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_low_cutoff: Option<bool>,
    /// Hubbard corrections, one entry per `(element, shell)`. Default: none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hubbard: Option<Vec<PlaneWaveHubbardSpec>>,
    /// Dipole correction of a slab; without effect on a bulk cell. Default: true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dipole_correction: Option<bool>,
    /// Largest number of self-consistency cycles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Convergence threshold on the change of the energy, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_tolerance_ha: Option<f64>,
    /// Convergence threshold on `∫|ρ_out − ρ_in|`, in electrons.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density_tolerance: Option<f64>,
    /// Density mixing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixing: Option<PlaneWaveMixingSpec>,
    /// Eigensolver controls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub davidson: Option<PlaneWaveDavidsonSpec>,
    /// Record eigenvalues and occupations at every k point of the result.
    /// Default: true. A record above the stated size bound is refused before
    /// the run, never truncated; `false` omits it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eigenvalues: Option<bool>,
    /// Accept a functional of the kinetic-energy density (`SCAN`) on
    /// pseudopotentials generated with another functional, with a warning
    /// and an omitted error term. No such functional runs without it: every
    /// bundled pseudopotential was generated with PBE. Enters the identity
    /// only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_functional_mismatch: Option<bool>,
    /// What stands for the core kinetic-energy density when a functional of
    /// the kinetic-energy density meets a species with a nonlinear core
    /// correction: `"weizsaecker"` or `"valence_only"`. Both are models the
    /// engine states are unvalidated; absent, such a run is refused. Enters
    /// the identity only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core_kinetic: Option<String>,
    /// Multiple of the density cutoff the FFT grid is sized from; absent,
    /// the engine's own (one). Enters the identity only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density_grid_factor: Option<f64>,
    /// The outer (exact-exchange) cycle of a global hybrid (`PBE0`,
    /// `B3LYP`): how the exchange operator is applied and when the cycle
    /// stops. Read by a hybrid and refused on every other functional;
    /// resolved and written back on a hybrid job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange: Option<PlaneWaveExchangeSpec>,
    /// The bundled pseudopotential set of chosen elements; every other
    /// element takes the standard PseudoDojo v0.4 set. `"semicore"` (the
    /// n = 2 shell in valence: Al, Si, P, S, Cl) at several times the cutoff
    /// and bands, or `"refit"` (refitted model core: Al) at the standard
    /// cost. Written back in atomic-number order without `"standard"`
    /// entries, and only when one remains: a job that chooses nothing keeps
    /// the identity it had.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pseudopotentials: Option<Vec<PlaneWavePseudopotentialSpec>>,
    /// A self-consistent continuum solvent around the cell
    /// (`qemicore_pw::solvation`, the SCCS dielectric of Andreussi, Dabo and
    /// Marzari 2012), with an optional Poisson–Boltzmann electrolyte. Absent,
    /// the run is in vacuum and keeps the identity it had; present, it is
    /// written back fully resolved, so an empty block and its defaults
    /// spelled out are one job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation: Option<PlaneWaveSolvationSpec>,
    /// A grand-canonical (fixed electrode potential) run: the cell charge is
    /// adjusted until the Fermi level, measured from the bulk electrolyte,
    /// is on target (`qemicore_pw::fixed_potential`). Needs
    /// [`PlaneWaveSpec::solvation`] with an electrolyte, a smearing and an
    /// unpolarised run. Written back fully resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_potential: Option<PlaneWaveFixedPotentialSpec>,
}

/// The continuum solvent of a plane-wave job ([`PlaneWaveSpec::solvation`]).
/// Every member is optional and defaults to the engine's own value; the
/// written-back block spells every one out.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveSolvationSpec {
    /// The parameter set the five model parameters start from: `"water"`
    /// (the `fitg03+β` set, the default), `"water_cation"`, `"water_anion"`
    /// (Dupont, Andreussi and Marzari 2013), `"electrostatic"` (the water
    /// dielectric without cavitation or pressure terms), or `"custom"` (no
    /// base: `permittivity`, `rho_min` and `rho_max` are then required, and
    /// the surface tension and pressure default to zero).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Bulk static permittivity `ε₀`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permittivity: Option<f64>,
    /// Density at and below which the medium is bulk solvent, electrons/Bohr³.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho_min: Option<f64>,
    /// Density at and above which the medium is vacuum, electrons/Bohr³.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho_max: Option<f64>,
    /// `α + γ`, multiplying the quantum surface, in dyn/cm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_tension_dyn_cm: Option<f64>,
    /// `β`, multiplying the quantum volume, in GPa.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_gpa: Option<f64>,
    /// Width of the Gaussian ionic charges, Bohr; default 0.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ion_spread_bohr: Option<f64>,
    /// Tolerance of each generalised Poisson solve, Hartree; default 1e-10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_ha: Option<f64>,
    /// Width of the Gaussian the cavity density is convolved with, Bohr;
    /// default 0 (the local density the presets were fitted to).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smoothing_bohr: Option<f64>,
    /// `η` of the regularised quantum surface, electrons/Bohr⁴; default 0
    /// (the exact surface).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_floor: Option<f64>,
    /// A CANDLE-type charge-asymmetric cavity; present (even empty) asks for
    /// it, with CANDLE's water values for every member left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asymmetry: Option<PlaneWaveSolvationAsymmetrySpec>,
    /// The boundary condition of the reported solvation energy; default
    /// `"periodic"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary: Option<PlaneWaveSolvationBoundary>,
    /// When the continuum enters the cycle: `"immediate"` (the default) or
    /// `"delayed"` (vacuum cycles until the density residual falls below
    /// `start_residual`, then the continuum).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<String>,
    /// The density residual, in electrons, that switches a delayed
    /// continuum on; required with `start = "delayed"` and refused
    /// otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_residual: Option<f64>,
    /// A symmetric `z:z` electrolyte in the bulk solvent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub electrolyte: Option<PlaneWaveElectrolyteSpec>,
    /// Also converge the same cell in vacuum and report the solvation free
    /// energy `E_solv − E_vac` (plus the isolated-boundary correction);
    /// default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vacuum_reference: Option<bool>,
}

/// The charge-asymmetric cavity of a plane-wave continuum
/// ([`PlaneWaveSolvationSpec::asymmetry`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveSolvationAsymmetrySpec {
    /// `p`, elementary charges × Bohr per Hartree; default 36.5 (CANDLE).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensitivity: Option<f64>,
    /// `D_max`, the largest shift of the log-thresholds; default 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<f64>,
    /// Width of the smoothing Gaussian, Bohr; default 0.994.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width_bohr: Option<f64>,
}

/// The boundary condition of a plane-wave continuum's reported energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PlaneWaveSolvationBoundary {
    /// The periodic cell, with a uniform background for a charged cell.
    Periodic,
    /// An isolated solute in a cubic box: the point-countercharge correction
    /// is reported beside the periodic energy.
    Isolated,
}

/// The electrolyte of a plane-wave continuum
/// ([`PlaneWaveSolvationSpec::electrolyte`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveElectrolyteSpec {
    /// Molar concentration of each ion, mol/L.
    pub concentration_molar: f64,
    /// Magnitude of the charge of each ion; default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valence: Option<f64>,
    /// Temperature, K; default 298.15.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_k: Option<f64>,
    /// How the ions respond to the potential: `"linear"` (the linearised
    /// Poisson–Boltzmann equation, the default), `"nonlinear"` (point ions)
    /// or `"size_modified"` (the lattice-gas form, ions of radius
    /// `ion_radius_bohr`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<String>,
    /// Radius of one ion, Bohr, of a size-modified electrolyte: one ion per
    /// sphere of this radius. Required with `response = "size_modified"` and
    /// refused otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ion_radius_bohr: Option<f64>,
    /// `[rho_min, rho_max]` of the ions' own switch, electrons/Bohr³;
    /// default the dielectric's (written back as those two numbers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclusion: Option<[f64; 2]>,
    /// Width of the Gaussian the density is convolved with before the ions'
    /// switch reads it, Bohr; default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smoothing_bohr: Option<f64>,
}

/// A grand-canonical plane-wave run ([`PlaneWaveSpec::fixed_potential`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveFixedPotentialSpec {
    /// The target electron potential `μ̄ = ε_F − (−φ_solvent)`: the Fermi
    /// level measured from the electrostatic potential energy of an electron
    /// in the bulk electrolyte, eV. The electrode potential against the
    /// solvent far field is `−μ̄/e`.
    pub electron_potential_ev: f64,
    /// Accepted distance from the target, eV; default 0.001.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_ev: Option<f64>,
    /// Largest number of ground states; default 12.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cycles: Option<u32>,
    /// The first capacitance guess, electrons per eV; default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacitance_e_per_ev: Option<f64>,
    /// Largest change of the cell charge per cycle, electrons; default 0.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_step_e: Option<f64>,
    /// A named absolute electrode reference to report the potential against
    /// beside the solvent far field: `"she-kelly2006"` (4.28 V, Kelly, Cramer
    /// and Truhlar 2006). Absent, only the potential against the solvent is
    /// reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub electrode_reference: Option<String>,
}

/// The bundled pseudopotential set one element takes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWavePseudopotentialSpec {
    /// Element symbol.
    pub element: String,
    /// The set.
    pub set: PlaneWavePseudopotentialSet,
}

/// Bundled pseudopotential sets of the plane-wave engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PlaneWavePseudopotentialSet {
    /// PseudoDojo v0.4 PBE standard, scalar-relativistic.
    Standard,
    /// The n = 2 shell in valence, generated from PseudoDojo v0.4 inputs.
    Semicore,
    /// The standard input with a refitted Teter model core.
    Refit,
}

/// Controls of the exact-exchange outer cycle of a plane-wave hybrid.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveExchangeSpec {
    /// The cycle stops when the exact-exchange energy moves by less than
    /// this between outer cycles and the inner energy agrees with the
    /// hybrid one to it, in Hartree. The engine's default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// `"ace"` (adaptively compressed exchange, the default) or `"full"`
    /// (the full operator in every application: the reference ACE is
    /// checked against, at many times the cost).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub application: Option<String>,
    /// Largest number of outer cycles; the engine's default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cycles: Option<u32>,
}

/// A regular mesh as the plane-wave engine takes it. The symmetry-search
/// controls of [`CellKmeshSpec`] have no counterpart in the engine, which fixes
/// them, so that block is not reused here.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveMeshSpec {
    /// Subdivisions along each reciprocal lattice direction; the open axis of
    /// a slab takes 1.
    pub divisions: [u32; 3],
    /// Centering. Default: Γ-centred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centering: Option<KmeshCentering>,
    /// Additional half-grid-step shift per axis. Default: none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_shift: Option<[bool; 3]>,
}

/// How bands are filled.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveOccupationsSpec {
    /// The scheme.
    pub kind: PlaneWaveSmearing,
    /// Smearing width in Hartree: required by every scheme but `fixed`, which
    /// refuses it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width_ha: Option<f64>,
    /// Order of a Methfessel–Paxton expansion, `1..=4`: required by the
    /// Gaussian periodic engine, whose scheme has every order; the plane-wave
    /// engine's is first order and accepts `1` only. Refused by every other
    /// scheme. Absent from every document that does not state it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<u32>,
}

/// Band-filling schemes of the plane-wave engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PlaneWaveSmearing {
    /// The lowest bands filled at every k point: an insulator.
    Fixed,
    /// Fermi–Dirac distribution.
    FermiDirac,
    /// Gaussian smearing.
    Gaussian,
    /// Methfessel–Paxton smearing: first order on the plane-wave engine, of
    /// the stated order on the Gaussian periodic engine.
    MethfesselPaxton,
    /// Cold smearing of Marzari, Vanderbilt, De Vita and Payne.
    Cold,
}

/// Collinear spin controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveSpinSpec {
    /// Two spin channels instead of one doubly occupied set of bands.
    pub polarised: bool,
    /// Starting moment `N_up − N_down` in Bohr magnetons; the fixed moment
    /// when only that is given. Refused on an unpolarised run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_moment: Option<f64>,
    /// Hold the moment at this value, with one Fermi level per spin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_moment: Option<f64>,
}

/// What reduces the k mesh of a plane-wave run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PlaneWaveSymmetry {
    /// Time reversal only; nothing is symmetrised.
    TimeReversal,
    /// The detected space-group operations the FFT grid shares; the density,
    /// forces and stress are symmetrised.
    SpaceGroup,
}

/// A Hubbard correction on one shell of every atom of one element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveHubbardSpec {
    /// Element symbol.
    pub element: String,
    /// Pseudo-atomic shell, principal quantum number then letter: `"2p"`.
    pub shell: String,
    /// Effective `U − J` in Hartree.
    pub u_ha: f64,
}

/// Pulay–Kerker density mixing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveMixingSpec {
    /// Linear mixing fraction in `(0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// Kerker wavevector in inverse Bohr; zero disables the damping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kerker: Option<f64>,
    /// Previous iterations the Pulay step uses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<u32>,
    /// The step preconditioner: `"kerker"` (the default) or `"ldos"` (the
    /// local-density-of-states preconditioner, for slabs, vacuum and
    /// metal–insulator cells; unpolarised collinear runs only). Written back
    /// only when `"ldos"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preconditioner: Option<PlaneWavePreconditioner>,
}

/// Step preconditioners of plane-wave density mixing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PlaneWavePreconditioner {
    /// Kerker damping of long wavelengths.
    Kerker,
    /// The local-density-of-states preconditioner of Herbst and Levitt.
    Ldos,
}

/// Block-Davidson eigensolver controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveDavidsonSpec {
    /// Largest number of Rayleigh–Ritz cycles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Residual-norm tolerance per band, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_ha: Option<f64>,
    /// The search space is collapsed above this many times the band count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subspace_factor: Option<u32>,
}

/// A k path: the standard path of a named Bravais lattice, or explicit points.
/// Exactly one of `standard_path` and `kpoints`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveBandsSpec {
    /// `"cubic"`, `"fcc"`, `"bcc"` or `"hexagonal"`: the Setyawan–Curtarolo
    /// path, refused unless the lattice is in that primitive setting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_path: Option<String>,
    /// Equal steps between consecutive special points. Default: 10; refused
    /// with `kpoints`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subdivisions: Option<u32>,
    /// Caller-supplied k points in reciprocal fractional coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kpoints: Option<Vec<[f64; 3]>>,
    /// Number of lowest bands. Default: the band count of the ground state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bands: Option<u32>,
}

/// Gaussian-broadened density of states on the self-consistent mesh.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveDosSpec {
    /// Broadening width in Hartree: a plotting width, independent of smearing.
    pub width_ha: f64,
    /// Energy window in Hartree. Absent: from the lowest level less
    /// `margin_widths` widths to the highest plus as many.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_ha: Option<[f64; 2]>,
    /// Margin of the automatic window, in widths. Default: 5; refused with
    /// `window_ha`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_widths: Option<f64>,
    /// Samples of the uniform energy grid. Default: 501.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<u32>,
}

/// The rung sequence the accuracy contract climbs for a cell: first the
/// cutoff at the first mesh, then the mesh at the cutoff that passed. The
/// first rung is `cell.plane_wave.{cutoff_ha, kmesh}`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneWaveLadderSpec {
    /// Each cutoff rung is the one before it times this factor (above one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff_factor: Option<f64>,
    /// Each mesh rung adds this many divisions along every axis that has more
    /// than one k point or is periodic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_step: Option<u32>,
    /// Largest number of rungs along the cutoff axis, the first included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cutoff_rungs: Option<u32>,
    /// Largest number of rungs along the mesh axis, the first included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mesh_rungs: Option<u32>,
}

/// Wannierisation of a band group of the ground state (`qemicore-wannier`).
/// Exactly one of `group` (isolated bands) and `outer_window_ha` (entangled
/// bands, disentangled first).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WannierSpec {
    /// Full Γ-centred mesh the Bloch states are computed on.
    pub mesh: [u32; 3],
    /// Number of lowest bands computed at every mesh point.
    pub bands: u32,
    /// Isolated group: first band and one past the last, counted from zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<[u32; 2]>,
    /// Outer energy window in Hartree; without an upper edge it is open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outer_window_ha: Option<WannierWindowSpec>,
    /// Frozen energy window in Hartree, inside the outer one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_window_ha: Option<[f64; 2]>,
    /// Trial functions; their expanded number is the number of Wannier functions.
    pub trials: Vec<WannierTrialSpec>,
    /// Spread minimisation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub localise: Option<WannierLocaliseSpec>,
    /// Disentanglement iteration; refused with `group`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disentangle: Option<WannierDisentangleSpec>,
}

/// An energy window whose upper edge may be left open.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WannierWindowSpec {
    /// Lower edge in Hartree.
    pub min: f64,
    /// Upper edge in Hartree; absent is open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
}

/// One trial function, or the four hybrids of one centre.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WannierTrialSpec {
    /// `r^l exp(−r²/2σ²) Y_lm`, normalised.
    Gaussian {
        /// Centre in fractional coordinates of the cell.
        centre: [f64; 3],
        /// Angular momentum, at most 2.
        l: u32,
        /// Index `0..2l+1` of the real harmonic.
        m: u32,
        /// Width `σ` in Bohr.
        width_bohr: f64,
    },
    /// A pseudo-atomic orbital of the pseudopotential of one atom.
    Atomic {
        /// Index of the atom, in result site order.
        site: u32,
        /// Index into the pseudo-atomic orbitals of its species.
        orbital: u32,
        /// Index `0..2l+1` of the real harmonic.
        m: u32,
    },
    /// The four sp³ hybrids of Gaussians at one centre: four functions.
    Sp3 {
        /// Centre in fractional coordinates of the cell.
        centre: [f64; 3],
        /// Width `σ` in Bohr.
        width_bohr: f64,
        /// `1` or `−1`: the sublattice orientation of the hybrids.
        orientation: f64,
    },
}

/// Spread-minimisation controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WannierLocaliseSpec {
    /// `"conjugate_gradient"` or `"steepest_descent"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Largest number of steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Convergence threshold on the change of the spread per step, in Bohr².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_bohr2: Option<f64>,
    /// The step in units of `1/4w`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    /// Build every function on the supercell grid and report its
    /// imaginary-to-real ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reality_check: Option<bool>,
}

/// Disentanglement iteration controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WannierDisentangleSpec {
    /// Largest number of iterations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Convergence threshold on the change of `Ω_I` per iteration, in Bohr².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_bohr2: Option<f64>,
    /// Mixing fraction of the new `Z` matrices, in `(0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixing: Option<f64>,
}

/// What a downfold job computes beyond the Wannier functions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DownfoldSpec {
    /// `"none"`, `"bare"`, `"crpa"` or `"rpa"`. Default: `"bare"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interactions: Option<String>,
    /// Shells of lattice vectors with inter-site elements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shells: Option<u32>,
    /// Whether exchange elements are computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange: Option<bool>,
    /// Polarisation controls: required by `"crpa"` and `"rpa"`, refused otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screening: Option<DownfoldScreeningSpec>,
    /// k points outside the mesh at which interpolated bands are measured
    /// against first-principles ones. Its `bands` member is the number of
    /// reference bands (default: `cell.wannier.bands`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_path: Option<PlaneWaveBandsSpec>,
    /// A coarser mesh on which the same functions are rebuilt, to measure the
    /// convergence of the interactions with the mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coarser_mesh: Option<[u32; 3]>,
    /// Files to write beside the result: `"json"` (the model) and `"hr_dat"`
    /// (`H(R)` in the Wannier90 layout). The caller places them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export: Option<Vec<String>>,
    /// Imaginary frequencies `ω`, in Hartree, at which the screened
    /// interaction is computed besides the static model: finite,
    /// non-negative, strictly ascending, at most 64. Include `0` for the
    /// static point. Read by `"crpa"` and `"rpa"` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequencies: Option<Vec<f64>>,
    /// Bands in the polarisation at those frequencies; default the static
    /// `screening.bands`. Read only with `frequencies`. A count that splits a
    /// degenerate multiplet is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_bands: Option<u32>,
    /// Real frequencies `ω`, in Hartree, at which the screened interaction is
    /// computed just above the real axis, `ω + iη` with `η` =
    /// `broadening_ha`: finite, non-negative, strictly ascending, at most 64.
    /// Real and imaginary parts of every element are reported; there is no
    /// analytic continuation. Read by `"crpa"` and `"rpa"` only, with
    /// `frequency_bands` as the band count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub real_frequencies: Option<Vec<f64>>,
    /// The broadening `η` of `real_frequencies`, in Hartree, positive and
    /// finite; required by them and refused without them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broadening_ha: Option<f64>,
    /// The Coulomb interaction of the static elements: `"periodic"`
    /// (`1/|r − r'|` on the periodic supercell) or `"slab"` (truncated at
    /// half the cell height along the third lattice vector: an isolated
    /// sheet, periodic in the plane). Default: `"periodic"`. `"slab"` needs a
    /// mesh of one division along the third vector, a third vector
    /// perpendicular to the first two, and Wannier densities confined to the
    /// sheet; it is refused with `frequencies` and `real_frequencies`, which
    /// use the periodic interaction only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coulomb: Option<String>,
}

/// Static polarisation controls of a screened interaction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DownfoldScreeningSpec {
    /// Number of lowest bands of the Bloch set in the polarisation.
    pub bands: u32,
    /// Dielectric cutoff on `|q+G|²/2`, in Hartree.
    pub cutoff_ha: f64,
    /// Step of the band convergence sequence.
    pub band_step: u32,
    /// Step of the cutoff convergence sequence, in Hartree.
    pub cutoff_step_ha: f64,
    /// `"automatic"`, `"transform"` or `"coefficients"`. Default: automatic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elements: Option<String>,
}

/// What a `PW-DFT` job computed (`CalcResult::plane_wave`). Energies in
/// Hartree, lengths in Bohr, k points in reciprocal fractional coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveResult {
    /// Functional as the engine names it.
    pub functional: String,
    /// The pseudopotential of every element of the cell.
    pub pseudopotentials: Vec<PlaneWavePseudopotential>,
    /// Wavefunction cutoff of the reported state, in Hartree.
    pub cutoff_ha: f64,
    /// Mesh divisions of the reported state.
    pub divisions: [u32; 3],
    /// FFT grid of the density.
    pub grid: [usize; 3],
    /// Largest number of plane waves over the k points.
    pub plane_waves: usize,
    /// Bands per k point and spin.
    pub bands: usize,
    /// Electrons per cell.
    pub electrons: f64,
    /// Spin channels: one, or two for a polarised run.
    pub spin_channels: usize,
    /// Space-group operations used to reduce the mesh; absent under
    /// time-reversal reduction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry_operations: Option<usize>,
    /// Whether the self-consistency criteria were met.
    pub converged: bool,
    /// The energy decomposition of the last cycle.
    pub energies: PlaneWaveEnergies,
    /// Which member of `energies` is `energy.total` of the result: `"total"`
    /// for fixed occupations, `"free"` with smearing.
    pub reported: String,
    /// Why that member.
    pub reported_because: String,
    /// Fermi level in Hartree: one, or one per spin at a fixed moment. For
    /// fixed occupations the highest occupied eigenvalue.
    pub fermi_levels_ha: Vec<f64>,
    /// `∫(ρ↑ − ρ↓)` and `∫|ρ↑ − ρ↓|` of a polarised run, in Bohr magnetons.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magnetisation: Option<PlaneWaveMagnetisation>,
    /// The k points actually used, with their weights.
    pub kpoints: Vec<PlaneWaveKPoint>,
    /// Band edges over the self-consistent mesh, one entry per spin channel;
    /// empty when `gap_note` says why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gaps: Vec<PlaneWaveGap>,
    /// Why no gap is reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_note: Option<String>,
    /// Summary of the self-consistency history.
    pub history: PlaneWaveHistory,
    /// Cell dipole along the normal of a slab, in e·Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slab_dipole: Option<f64>,
    /// Occupations of every Hubbard shell.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hubbard: Vec<PlaneWaveHubbardOccupation>,
    /// The engine's own warnings, verbatim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Forces, for `task.prop = "gradient"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forces: Option<PlaneWaveForces>,
    /// Stress, for `task.prop = "gradient"` on a cell the engine has one for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stress: Option<PlaneWaveStress>,
    /// The engine's refusal of the stress, verbatim, when it has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stress_refusal: Option<String>,
    /// Bands along the path, for `task.prop = "bands"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band_structure: Option<PlaneWaveBands>,
    /// Density of states, for `task.prop = "dos"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dos: Option<PlaneWaveDos>,
    /// Every rung the contract ran, for a job with `task.target`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ladder: Option<PlaneWaveLadder>,
    /// The downfolded model, for `task.prop = "downfold"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downfold: Option<DownfoldResult>,
    /// The relaxed cell and how it was reached, for `task.prop = "optimize"`.
    /// Every other member of this block then describes the ground state of
    /// the structure reached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxation: Option<CellRelaxation>,
    /// Phonons by finite displacement in a supercell, for
    /// `task.prop = "phonons"`. Every other member of this block then
    /// describes the ground state of the undisplaced primitive cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phonons: Option<PhononResult>,
    /// The macroscopic dielectric tensor, for `task.prop = "dielectric"`.
    /// Every other member of this block then describes the ground state the
    /// Bloch states were solved in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dielectric: Option<DielectricResult>,
    /// The materials terms `cell.budget` asked for, with what produced them.
    /// Absent, key and all, from every job that did not ask.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<PlaneWaveBudget>,
    /// The exact-exchange outer cycle of a hybrid functional. Absent, key
    /// and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange: Option<PlaneWaveExchange>,
    /// `ε∞` and the Born charges by density-functional perturbation theory,
    /// for `cell.dielectric.method = "dfpt"` and `cell.phonons.born =
    /// "dfpt"`. Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dfpt: Option<super::materials::DfptResult>,
    /// Phonons by density-functional perturbation theory on a wave-vector
    /// grid (`cell.phonons.method = "dfpt"`). Absent, key and all, from
    /// every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dfpt_phonons: Option<DfptPhononResult>,
    /// The magnetisation of a non-collinear ground state (`cell.spin =
    /// "noncollinear"`). Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noncollinear: Option<super::materials::NoncollinearResult>,
    /// Periodic G₀W₀ quasiparticle energies, for `task.prop = "gw"`
    /// (research track). Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gw: Option<Box<super::gw::PlaneWaveGw>>,
    /// Quantum defect embedding of a point defect, for `task.prop = "qdet"`
    /// (research track). Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qdet: Option<Box<super::quantum_solvers::PlaneWaveQdet>>,
    /// The continuum solvent of a job with `cell.plane_wave.solvation`: the
    /// decomposition of `energies.solvation` at the final density, the
    /// solve's certificate and, on request, the vacuum reference and the
    /// solvation free energy. Absent, key and all, from every job in vacuum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation: Option<Box<PlaneWaveSolvation>>,
    /// The grand-canonical loop of a job with
    /// `cell.plane_wave.fixed_potential`. Absent, key and all, from every
    /// other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_potential: Option<Box<PlaneWaveFixedPotential>>,
}

/// The continuum solvent of a plane-wave ground state
/// ([`PlaneWaveResult::solvation`]), re-evaluated at the converged density
/// with a cold solve to the full tolerance. Energies in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveSolvation {
    /// The parameter set the model started from, as the job names it.
    pub preset: String,
    /// Bulk static permittivity.
    pub permittivity: f64,
    /// Electrostatic solvation energy `E_el` (dielectric and electrolyte,
    /// less vacuum) of the iterate the solve returned.
    pub electrostatic: f64,
    /// `(α + γ) S`.
    pub cavitation: f64,
    /// `β V`.
    pub pressure_volume: f64,
    /// `electrostatic + cavitation + pressure_volume`.
    pub total: f64,
    /// Quantum surface `S`, Bohr².
    pub surface_bohr2: f64,
    /// Quantum volume `V`, Bohr³.
    pub volume_bohr3: f64,
    /// What `electrostatic` may miss of the converged solve: a bound when
    /// `poisson_error_rigorous`, an estimate with an electrolyte.
    pub poisson_error: f64,
    /// Whether `poisson_error` is a bound.
    pub poisson_error_rigorous: bool,
    /// Conjugate-gradient iterations of the solve.
    pub iterations: u32,
    /// Charge carried by the electrolyte, elementary charges; absent without
    /// one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub electrolyte_charge: Option<f64>,
    /// Mean electrostatic potential energy of an electron where the medium
    /// is bulk solvent, Hartree: the reference a Fermi level is measured
    /// from in solution. Absent when no grid point is bulk solvent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvent_potential_ha: Option<f64>,
    /// Fraction of the Gaussian ionic charge that lies in the solvent; the
    /// model assumes it negligible.
    pub ion_overlap: f64,
    /// The isolated-boundary (point-countercharge) correction, with
    /// `boundary = "isolated"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isolated: Option<PlaneWaveSolvationIsolated>,
    /// The vacuum reference and the solvation free energy, with
    /// `vacuum_reference = true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vacuum: Option<PlaneWaveSolvationVacuum>,
}

/// The point-countercharge correction of a charged solute in a cubic box,
/// Hartree.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveSolvationIsolated {
    /// What to add to the periodic electrostatic solvation energy for that
    /// of the isolated solute.
    pub correction: f64,
    /// Its leading term `(α₀q²/2L)(1/ε₀ − 1)`.
    pub monopole: f64,
    /// Charge the expansion could not place, elementary charges.
    pub lost_charge: f64,
}

/// The vacuum reference of a solvated plane-wave job and the solvation free
/// energy it gives. Energies are the job's reported member (the free energy
/// with smearing), Hartree.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveSolvationVacuum {
    /// The same cell, settings and member converged in vacuum.
    pub energy: f64,
    /// Self-consistency cycles of the vacuum run.
    pub iterations: u32,
    /// The solvated energy, the job's `energy.total`.
    pub energy_solvated: f64,
    /// `energy_solvated − energy` plus the isolated-boundary correction when
    /// one was asked for.
    pub free_energy_solvation: f64,
}

/// The grand-canonical loop of a plane-wave job
/// ([`PlaneWaveResult::fixed_potential`]). The potential is measured from
/// the solvent far field (the electrostatic potential energy of an electron
/// in the bulk electrolyte), not from vacuum or a reference electrode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveFixedPotential {
    /// The target electron potential, eV.
    pub target_ev: f64,
    /// The accepted distance from it, eV.
    pub tolerance_ev: f64,
    /// Whether the last ground state is within the tolerance.
    pub converged: bool,
    /// One entry per ground state, in order.
    pub cycles: Vec<PlaneWaveFixedPotentialCycle>,
    /// Net cell charge of the reported state, elementary charges (positive:
    /// electrons removed).
    pub charge: f64,
    /// Electrons per cell of the reported state.
    pub electrons: f64,
    /// Electron potential of the reported state, eV.
    pub electron_potential_ev: f64,
    /// Electrode potential against the solvent far field, `−μ̄/e`, V.
    pub electrode_potential_v: f64,
    /// What the potentials are measured from, and what converting them to a
    /// reference electrode would assume.
    pub reference: String,
    /// The potential against a named reference electrode, with
    /// `electrode_reference`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub against_reference: Option<PlaneWaveElectrodeReference>,
}

/// The potential of a grand-canonical run against a named absolute
/// electrode reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveElectrodeReference {
    /// The reference as the job names it.
    pub name: String,
    /// Its label and source.
    pub label: String,
    /// Its absolute potential, V.
    pub absolute_potential_v: f64,
    /// `electrode_potential_v − absolute_potential_v`, V.
    pub electrode_potential_v: f64,
    /// The reference's literature range below and above, V.
    pub range_v: [f64; 2],
}

/// One ground state of a grand-canonical loop.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveFixedPotentialCycle {
    /// Net cell charge, elementary charges.
    pub charge: f64,
    /// Fermi level, Hartree.
    pub fermi_level_ha: f64,
    /// Mean potential energy of an electron in the bulk solvent, Hartree.
    pub solvent_potential_ha: f64,
    /// `fermi_level − solvent_potential`, eV.
    pub electron_potential_ev: f64,
    /// Free energy of the cell, Hartree.
    pub free_energy: f64,
    /// Grand potential `F − N ε_F`, Hartree.
    pub grand_potential: f64,
}

/// The materials terms of a plane-wave budget, as computed. The terms
/// themselves are in the result's `unc`, and what could not be estimated is
/// named in `unc.omitted`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveBudget {
    /// The calibrated pseudopotential term, when every element of the cell
    /// is in the calibration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pseudopotential: Option<PlaneWavePseudopotentialTerm>,
    /// One extrapolation per ladder axis that ran three or more rungs and
    /// followed the form.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extrapolations: Vec<PlaneWaveExtrapolation>,
    /// The downfolding term, when `cell.budget.downfolding` asked for it and
    /// the model had a number to give.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downfolding: Option<PlaneWaveDownfoldingTerm>,
}

/// The downfolding term of a downfold job
/// (`qemicore_resource::materials::downfolding`): the model, the parameter
/// uncertainties read from its error terms, and the sensitivities they were
/// propagated through. Energies in Hartree, per site.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveDownfoldingTerm {
    /// The solver, as the library describes it.
    pub solver: String,
    /// The nearest-neighbour hopping `t` of the model (`H = −t c†c`); for
    /// `"kanamori"` the mean amplitude of the cluster's bonds (zero without
    /// bonds).
    pub hopping_ha: f64,
    /// The on-site `U` of the model; for `"kanamori"` the mean on-site
    /// element.
    pub u_ha: f64,
    /// `δt`, and the error terms it was read from.
    pub hopping_uncertainty_ha: f64,
    /// Where `δt` comes from.
    pub hopping_source: String,
    /// `δU`, the linear sum of the error terms it was read from.
    pub u_uncertainty_ha: f64,
    /// Where `δU` comes from.
    pub u_source: String,
    /// Ground-state energy per site at the model's parameters.
    pub energy_per_site_ha: f64,
    /// Sites of the cluster; one for the Bethe lattice.
    pub sites: usize,
    /// `"linear"` or `"quadrature"`.
    pub combination: String,
    /// Solver runs made.
    pub solves: usize,
    /// One entry per parameter: `t`, then `U`; for `"kanamori"` then `U′`
    /// and `J` (with more than one function), `t` only when the cluster has
    /// bonds.
    pub sensitivities: Vec<PlaneWaveDownfoldingSensitivity>,
    /// The library's statements about the term, verbatim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// The term, Hartree per site: what `unc.terms` carries.
    pub term_ha: f64,
    /// The multi-orbital model of solver `"kanamori"`: `U′`, `J` and their
    /// uncertainties beside `U` above. Absent for the one-band solvers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kanamori: Option<PlaneWaveKanamoriModel>,
}

/// The Hubbard–Kanamori cluster the downfolding term of a multi-orbital
/// model was computed on. Energies in Hartree; a site of the cluster is a
/// cell of the model, holding every function.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveKanamoriModel {
    /// Cells of the cluster.
    pub cells: usize,
    /// Orbitals per cell: the model's functions.
    pub orbitals: usize,
    /// `"full"` or `"density_density"`.
    pub form: String,
    /// `[N↑, N↓]`, the sector solved.
    pub filling: [usize; 2],
    /// Hopping bonds of the cluster (inside a cell and between neighbouring
    /// cells), each `t = −H_ab(R)`.
    pub bonds: usize,
    /// `U′`: the mean off-diagonal density–density element.
    pub u_prime_ha: f64,
    /// `J`: the mean off-diagonal exchange element.
    pub j_ha: f64,
    /// `δU′`.
    pub u_prime_uncertainty_ha: f64,
    /// `δJ`.
    pub j_uncertainty_ha: f64,
    /// Where `δU′` and `δJ` come from.
    pub uncertainty_source: String,
    /// The largest departure of an element from the mean it enters (`U_ii`
    /// from `U`, `U_ij` from `U′`, `J_ij` from `J`): how far the functions
    /// are from equivalent, which the one-`U` model averages over.
    pub element_spread_ha: f64,
}

/// The sensitivity of the model's energy to one parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveDownfoldingSensitivity {
    /// `"t"`, `"U"`, `"U′"` or `"J"`.
    pub name: String,
    /// The parameter's value.
    pub value: f64,
    /// The finite-difference step.
    pub step: f64,
    /// Richardson's combination `S = ∂E/∂p`, per site.
    pub derivative: f64,
    /// The stated error of `S`.
    pub derivative_error: f64,
    /// The Hellmann–Feynman value, where the solver gives one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hellmann_feynman: Option<f64>,
    /// Second derivative `C`.
    pub curvature: f64,
    /// `δp`.
    pub uncertainty: f64,
    /// `c_p = (|S| + σ) δp + ½|C| δp²`.
    pub contribution: f64,
}

/// The pseudopotential term of a cell (`qemicore_resource::materials::pseudopotential`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWavePseudopotentialTerm {
    /// The quantile level.
    pub quantile: f64,
    /// The order statistic, meV per atom.
    pub per_atom_mev: f64,
    /// Its rank among the sorted calibration values, from one.
    pub rank: usize,
    /// Calibration systems.
    pub sample: usize,
    /// Atoms of the cell.
    pub atoms: usize,
    /// Elements of the cell.
    pub elements: Vec<String>,
    /// The term, Hartree, for the cell.
    pub term_ha: f64,
}

/// One ladder axis extrapolated to its limit (`qemicore_resource::materials::convergence`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveExtrapolation {
    /// `"cutoff"` or `"kmesh"`.
    pub axis: String,
    /// `"geometric"`, `"power_law"` or `"fixed_power"`.
    pub form: String,
    /// The convergence parameter of every rung of the axis: the cutoff in
    /// Hartree, or the divisions along the first axis the mesh step grows.
    pub parameters: Vec<f64>,
    /// The free energy of the cell at each, Hartree.
    pub energies_ha: Vec<f64>,
    /// The extrapolated limit, Hartree.
    pub limit_ha: f64,
    /// `limit − last`, Hartree.
    pub tail_ha: f64,
    /// The exponent used, for the power forms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exponent: Option<f64>,
    /// The step ratio, for the geometric form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<f64>,
    /// The limit from the window ending one rung earlier, when there was a
    /// rung to spare and the form fitted it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_limit_ha: Option<f64>,
}

/// The static macroscopic dielectric tensor of a bulk insulator in the
/// random-phase approximation, from the limit `q → 0` of the
/// independent-particle polarisation (`qemicore_wannier::head`) and its
/// local fields (`qemicore_wannier::crpa::macroscopic_dielectric`).
/// Cartesian, dimensionless.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DielectricResult {
    /// The level of theory, stated.
    pub theory: String,
    /// The velocity operator of the k·p limit: `"pseudopotential"` (the
    /// nonlocal commutator included) or `"local"`.
    pub velocities: String,
    /// Divisions of the Γ-centred mesh of the Bloch states.
    pub mesh: [usize; 3],
    /// Bands in the sum, occupied and empty.
    pub bands: usize,
    /// Dielectric cutoff on `|q+G|²/2`, in Hartree.
    pub cutoff_ha: f64,
    /// Plane waves of the dielectric matrix at `q = 0`, `G = 0` included.
    pub plane_waves: usize,
    /// Forward transitions summed in the limit `q → 0`.
    pub transitions: usize,
    /// Smallest gap of a summed transition, in Hartree.
    pub smallest_gap_ha: f64,
    /// Largest eigenpair residual of the Bloch states, in Hartree.
    pub bloch_residual_ha: f64,
    /// The tensor with local fields.
    pub tensor: [[f64; 3]; 3],
    /// The tensor without local fields, `1 − 4πΠ`.
    pub tensor_without_local_fields: [[f64; 3]; 3],
    /// Eigenvalues of `tensor`, ascending.
    pub principal: [f64; 3],
    /// Eigenvalues of `tensor_without_local_fields`, ascending.
    pub principal_without_local_fields: [f64; 3],
    /// `⟨1/(q̂·ε·q̂)⟩` over the unit sphere.
    pub average_inverse: f64,
    /// What the numbers are converged in, stated.
    pub convergence: String,
}

/// One bundled norm-conserving pseudopotential.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWavePseudopotential {
    /// Element symbol.
    pub symbol: String,
    /// Valence charge it represents.
    pub z_valence: f64,
    /// Functional it was generated with, as its header states.
    pub functional: String,
    /// Low, normal and high cutoff hints of the source, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff_hints_ha: Option<[f64; 3]>,
}

/// Total-energy decomposition in Hartree, as the engine defines each term.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveEnergies {
    /// Kinetic energy of the occupied bands.
    pub kinetic: f64,
    /// `∫V_ion ρ`, including the `G = 0` term.
    pub local: f64,
    /// The `G = 0` part of `local`.
    pub alpha_z: f64,
    /// Nonlocal pseudopotential energy.
    pub nonlocal: f64,
    /// Hartree energy without its `G = 0` component.
    pub hartree: f64,
    /// Exchange–correlation energy.
    pub xc: f64,
    /// Ion–ion Ewald energy.
    pub ewald: f64,
    /// `−σS`; zero for fixed occupations.
    pub entropy: f64,
    /// Hubbard energy; zero without DFT+U.
    pub hubbard: f64,
    /// Dipole-correction energy of a slab; zero otherwise.
    pub dipole: f64,
    /// Internal energy.
    pub total: f64,
    /// Free energy `total + entropy`.
    pub free: f64,
    /// The `σ → 0` estimate; equal to `total` for fixed occupations.
    pub zero_width: f64,
    /// Harris–Foulkes energy of the last input density.
    pub harris_foulkes: f64,
    /// Exact-exchange energy of a hybrid, already inside `total`; absent
    /// (zero) for every other functional.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub exact_exchange: f64,
    /// Continuum-solvation term `E_solv` of a job with
    /// `cell.plane_wave.solvation`, already inside `total`; absent (zero) for
    /// every job in vacuum.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub solvation: f64,
}

#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "the signature serde's skip_serializing_if calls"
)]
fn is_zero(value: &f64) -> bool {
    value.to_bits() == 0
}

/// How a plane-wave hybrid ground state was reached: Lin's outer cycle of
/// exact-exchange operator rebuilds around inner density cycles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveExchange {
    /// Fraction of exact exchange.
    pub fraction: f64,
    /// The interaction kernel: `"truncated"` (Spencer–Alavi) or `"screened"`.
    pub kernel: String,
    /// `"ace"` or `"full"`.
    pub application: String,
    /// The outer-cycle tolerance it ran to, in Hartree.
    pub tolerance: f64,
    /// Every outer cycle, the first (without exact exchange) included.
    pub cycles: Vec<PlaneWaveExchangeCycle>,
}

/// One outer cycle of a plane-wave hybrid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveExchangeCycle {
    /// Exact-exchange energy of this cycle's orbitals, Hartree.
    pub exchange_energy: f64,
    /// Hybrid total energy of this cycle's orbitals and density, Hartree.
    pub energy: f64,
    /// Inner minus hybrid energy of the same state, Hartree; absent for the
    /// first cycle, which had no exchange operator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<f64>,
    /// Density cycles of the inner loop.
    pub inner_cycles: usize,
}

/// Integrated magnetisation of a polarised run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveMagnetisation {
    /// `∫(ρ↑ − ρ↓)`.
    pub total: f64,
    /// `∫|ρ↑ − ρ↓|`.
    pub absolute: f64,
}

/// One k point of the reduced mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveKPoint {
    /// Reciprocal fractional coordinates.
    pub fractional: [f64; 3],
    /// Integration weight; the weights sum to one.
    pub weight: f64,
    /// Eigenvalues in Hartree, `[spin][band]`; absent when the job omitted them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eigenvalues_ha: Option<Vec<Vec<f64>>>,
    /// Occupations in `[0, 1]`, `[spin][band]`, without spin degeneracy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occupations: Option<Vec<Vec<f64>>>,
}

/// Band edges over a set of sampled k points; an extremum between sampled
/// points is not found.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveGap {
    /// Spin channel.
    pub spin: usize,
    /// Number of filled bands in that channel.
    pub occupied: usize,
    /// Valence maximum in Hartree.
    pub valence_maximum_ha: f64,
    /// Index of the sampled k point holding it.
    pub valence_kpoint: usize,
    /// Conduction minimum in Hartree.
    pub conduction_minimum_ha: f64,
    /// Index of the sampled k point holding it.
    pub conduction_kpoint: usize,
    /// Conduction minimum less valence maximum, in Hartree.
    pub indirect_ha: f64,
    /// Smallest gap at a single k point, in Hartree.
    pub direct_ha: f64,
    /// Index of the sampled k point holding the smallest direct gap.
    pub direct_kpoint: usize,
    /// Whether the edges overlap on the sampled points.
    pub metallic: bool,
    /// Whether the two edges sit at different sampled points.
    pub indirect: bool,
}

/// What the self-consistency cycle did.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveHistory {
    /// Cycles run.
    pub cycles: usize,
    /// Direct energy of the first cycle, in Hartree.
    pub first_energy_ha: f64,
    /// Change of the direct energy over the last cycle, in Hartree; zero
    /// after a single cycle.
    pub last_energy_change_ha: f64,
    /// `∫|ρ_out − ρ_in|` of the last cycle, in electrons.
    pub last_density_residual: f64,
    /// Direct less Harris–Foulkes energy of the last cycle, in Hartree.
    pub harris_foulkes_gap_ha: f64,
    /// Single-band Hamiltonian applications over the whole run.
    pub applications: u64,
}

/// Occupation of one Hubbard shell on one atom.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveHubbardOccupation {
    /// Index of the atom, in result site order.
    pub site: usize,
    /// Angular momentum of the shell.
    pub l: usize,
    /// `U − J` in Hartree.
    pub u_ha: f64,
    /// Trace of the occupation matrix, per spin channel.
    pub traces: Vec<f64>,
    /// The shell's Hubbard energy in Hartree.
    pub energy_ha: f64,
}

/// Hellmann–Feynman forces in Hartree/Bohr, one triple per atom in result
/// site order: the derivative of the free energy with smearing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveForces {
    /// The total force on every atom.
    pub total: Vec<[f64; 3]>,
    /// Local pseudopotential part.
    pub local: Vec<[f64; 3]>,
    /// Nonlocal pseudopotential part.
    pub nonlocal: Vec<[f64; 3]>,
    /// Core-correction part.
    pub core: Vec<[f64; 3]>,
    /// Ion–ion Ewald part.
    pub ewald: Vec<[f64; 3]>,
    /// Hubbard part; zero without DFT+U.
    pub hubbard: Vec<[f64; 3]>,
    /// Dipole-correction part of a slab.
    pub dipole: Vec<[f64; 3]>,
    /// Continuum-solvent part (the reaction field on the Gaussian ionic
    /// charges) of a job with `cell.plane_wave.solvation`; absent, key and
    /// all, in vacuum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation: Option<Vec<[f64; 3]>>,
    /// Sum over atoms: the residual of the real-space grid, not zero exactly.
    pub net: [f64; 3],
}

/// Stress `(1/Ω) dE/dε` at a fixed set of integer reciprocal vectors,
/// positive under tension; no Pulay correction is applied or estimated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveStress {
    /// Total tensor in Hartree/Bohr³.
    pub total_ha_per_bohr3: [[f64; 3]; 3],
    /// The same tensor in GPa.
    pub total_gpa: [[f64; 3]; 3],
    /// Kinetic part, Hartree/Bohr³.
    pub kinetic: [[f64; 3]; 3],
    /// Hartree part.
    pub hartree: [[f64; 3]; 3],
    /// Exchange–correlation part.
    pub xc: [[f64; 3]; 3],
    /// Local pseudopotential part.
    pub local: [[f64; 3]; 3],
    /// Nonlocal pseudopotential part.
    pub nonlocal: [[f64; 3]; 3],
    /// Ion–ion Ewald part.
    pub ewald: [[f64; 3]; 3],
    /// Exact-exchange part of a hybrid functional, `α (1/Ω) ∂E_x/∂ε`;
    /// `xc` then holds the semilocal part only. Absent, key and all, for
    /// every other functional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_exchange: Option<[[f64; 3]; 3]>,
    /// Continuum-solvent part of a job with `cell.plane_wave.solvation`,
    /// Hartree/Bohr³; absent, key and all, in vacuum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation: Option<[[f64; 3]; 3]>,
    /// Pressure, minus a third of the trace, in Hartree/Bohr³.
    pub pressure_ha_per_bohr3: f64,
    /// The pressure in GPa.
    pub pressure_gpa: f64,
}

/// Non-self-consistent bands at fixed density.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveBands {
    /// The Bravais lattice of a standard path; absent for supplied points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_path: Option<String>,
    /// Special-point label at the path indices that are special points.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<PlaneWavePathLabel>,
    /// The k points.
    pub kpoints: Vec<[f64; 3]>,
    /// Cumulative Cartesian path length in inverse Bohr.
    pub distance_per_bohr: Vec<f64>,
    /// Eigenvalues in Hartree, `[k][spin][band]`.
    pub eigenvalues_ha: Vec<Vec<Vec<f64>>>,
    /// Largest eigenpair residual norm, in Hartree.
    pub largest_residual_ha: f64,
    /// Band edges over the path, per spin channel; empty when `gap_note`
    /// says why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gaps: Vec<PlaneWaveGap>,
    /// Why no gap is reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_note: Option<String>,
}

/// A special point on a path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWavePathLabel {
    /// Index into the k points of the path.
    pub index: usize,
    /// The label, as Setyawan and Curtarolo name it.
    pub label: String,
}

/// A Gaussian-broadened density of states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveDos {
    /// Broadening width in Hartree.
    pub width_ha: f64,
    /// The window actually sampled, in Hartree.
    pub window_ha: [f64; 2],
    /// Energies in Hartree.
    pub energies_ha: Vec<f64>,
    /// States per Hartree per cell, `[spin][energy]`.
    pub density_per_ha: Vec<Vec<f64>>,
    /// Integrated number of states below each energy, `[spin][energy]`.
    pub integrated: Vec<Vec<f64>>,
    /// States the computed bands hold, per spin channel: what `integrated`
    /// tends to above the highest level.
    pub states: f64,
    /// `integrated` at the top of the window, per spin channel.
    pub integrated_at_top: Vec<f64>,
    /// Electrons per cell, for comparison at a level inside a gap.
    pub electrons: f64,
}

/// The ladder the accuracy contract climbed for a cell, rung by rung. The
/// compared quantity is the free energy; nothing is extrapolated, and the
/// last rung's own distance from convergence is not known.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveLadder {
    /// The target, in meV per atom.
    pub target_mev_per_atom: f64,
    /// The share of the target each axis must meet, in meV per atom.
    pub axis_share_mev_per_atom: f64,
    /// Atoms in the cell.
    pub atoms: usize,
    /// Every rung the plan allowed, in order, whether or not it was run.
    pub planned: Vec<PlaneWavePlannedRung>,
    /// Every rung that was run, in order.
    pub rungs: Vec<PlaneWaveRung>,
    /// `|ΔF|` per atom of the last cutoff step, in meV; absent before one ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff_step_mev_per_atom: Option<f64>,
    /// `|ΔF|` per atom of the last mesh step, in meV; absent before one ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kmesh_step_mev_per_atom: Option<f64>,
    /// Whether both axes met their share.
    pub reached: bool,
}

/// One rung of the planned sequence.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWavePlannedRung {
    /// `"cutoff"` or `"kmesh"`: the axis the rung climbs; `"base"` for the first.
    pub axis: PlaneWaveLadderAxis,
    /// Cutoff in Hartree. A mesh rung is planned at the first cutoff and run
    /// at the cutoff that passed.
    pub cutoff_ha: f64,
    /// Mesh divisions.
    pub divisions: [u32; 3],
}

/// Which knob a rung turns relative to the one before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PlaneWaveLadderAxis {
    /// The first rung.
    Base,
    /// A higher cutoff at the first mesh.
    Cutoff,
    /// A denser mesh at the cutoff that passed.
    Kmesh,
}

/// One rung that was run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveRung {
    /// The axis the rung climbs.
    pub axis: PlaneWaveLadderAxis,
    /// Cutoff in Hartree.
    pub cutoff_ha: f64,
    /// Mesh divisions.
    pub divisions: [u32; 3],
    /// k points after reduction.
    pub kpoints: usize,
    /// Largest plane-wave count over the k points.
    pub plane_waves: usize,
    /// Internal energy in Hartree.
    pub total_ha: f64,
    /// Free energy in Hartree, the compared quantity.
    pub free_ha: f64,
    /// Self-consistency cycles used.
    pub cycles: usize,
    /// Whether the rung started from the state of the rung before it.
    pub warm: bool,
    /// `(F − F_previous)/N_atoms` in meV; absent for the first rung.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_mev_per_atom: Option<f64>,
}

/// A downfolded model: Wannier functions, their Hamiltonian, interactions and
/// what the reduction lost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldResult {
    /// The mesh the model was built on.
    pub mesh: [usize; 3],
    /// Bands computed at every mesh point.
    pub bands: usize,
    /// `"isolated"` or `"entangled"`.
    pub subspace: String,
    /// Number of Wannier functions per cell.
    pub wannier: usize,
    /// Electrons per cell in the Wannier subspace, both spins.
    pub filling: f64,
    /// Largest eigenpair residual of the Bloch states, in Hartree.
    pub bloch_residual_ha: f64,
    /// Centres, Cartesian, in Bohr.
    pub centres_bohr: Vec<[f64; 3]>,
    /// Spreads in Bohr².
    pub spreads_bohr2: Vec<f64>,
    /// The total spread and its parts, in Bohr².
    pub spread: WannierSpread,
    /// How the localisation went.
    pub localisation: WannierLocalisation,
    /// How the disentanglement went, for entangled bands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disentanglement: Option<WannierDisentanglement>,
    /// Number of lattice vectors of `H(R)`.
    pub lattice_vectors: usize,
    /// Largest `|H_ij(R) − H_ji(−R)*|`, in Hartree.
    pub hermiticity_ha: f64,
    /// Largest `|H_ij(R)|` at every distance: the decay of `H(R)`.
    pub decay: Vec<WannierDecay>,
    /// Number of k points of the reference path the interpolation was
    /// measured on; zero when none was given.
    pub reference_kpoints: usize,
    /// Coulomb interactions, when computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interactions: Option<DownfoldInteractions>,
    /// The Hubbard-class reduction.
    pub hubbard: DownfoldHubbard,
    /// The model's typed error terms, as the crate measured them.
    pub errors: Vec<DownfoldErrorTerm>,
    /// The model's warnings, verbatim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// The files the job asked for beside the result.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exports: Vec<String>,
    /// The screened interaction at imaginary frequencies, when
    /// `cell.downfold.frequencies` asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency: Option<DownfoldFrequency>,
    /// The screened interaction on the real axis, when
    /// `cell.downfold.real_frequencies` asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub real_axis: Option<DownfoldSpectral>,
    /// The screened interaction at imaginary frequencies of a smeared metal
    /// in full RPA, with its Drude limit (`qemicore_wannier::spectral`), in
    /// place of `frequency`, which a metal's limit `q → 0` is refused by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imaginary_axis: Option<DownfoldSpectral>,
    /// The engine's refusal of the static full-RPA interaction of a smeared
    /// metal, verbatim, when the job went on to the dynamic one: the static
    /// model then carries no interactions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub static_refusal: Option<String>,
}

/// Screened interactions at complex frequencies
/// (`qemicore_wannier::spectral::run`): real and imaginary parts of every
/// element, nothing assumed of the states, no analytic continuation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldSpectral {
    /// `"real"` (`z = ω + iη`) or `"imaginary"` (`z = iω`).
    pub axis: String,
    /// `η` in Hartree on the real axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broadening_ha: Option<f64>,
    /// `"crpa_real"`, `"rpa_real"`, `"crpa_imaginary"` or `"rpa_imaginary"`.
    pub kind: String,
    /// Bands in the polarisation.
    pub bands: usize,
    /// Dielectric cutoff in Hartree.
    pub cutoff_ha: f64,
    /// One point per frequency, in the order given.
    pub points: Vec<DownfoldSpectralPoint>,
    /// Reality, symmetry and absorption, measured.
    pub analytic: DownfoldSpectralAnalytic,
    /// The Drude limit of the states, when the limit `q → 0` was computed;
    /// zero for an insulator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drude: Option<DownfoldDrude>,
    /// `v_F q_min` in Hartree for a metal: below it the Drude limit at fixed
    /// `ω` does not describe the `Γ` cell of the mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crossover_ha: Option<f64>,
    /// What a reader must know before using the numbers, verbatim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// The interaction at one complex frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldSpectralPoint {
    /// `ω` in Hartree.
    pub frequency_ha: f64,
    /// The larger relative odd part of the polarisation or of its limit,
    /// measured and kept.
    pub odd: f64,
    /// The real parts of `U_ij` (both orders), `J_ij` (both orders) and
    /// `V_ij(R)`, with the screening record.
    pub interactions: DownfoldInteractions,
    /// The imaginary parts of the same elements.
    pub imaginary: DownfoldImaginary,
    /// How the `Q = 0` term was screened at this frequency.
    pub dielectric: DownfoldDielectric,
    /// The screening's own statements at this frequency, verbatim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Imaginary parts of the elements at one complex frequency, in Hartree,
/// matrices row-major `J × J`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldImaginary {
    /// `Im U_ij`.
    pub density_ha: Vec<f64>,
    /// `Im J_ij`, each order from its own pair density; empty when exchange
    /// was not requested.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exchange_ha: Vec<f64>,
    /// `Im V_ij(R)`, by the lattice vectors of the real parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intersite: Vec<DownfoldIntersite>,
}

/// How the `Q = 0` term was screened at one complex frequency. Complex
/// numbers are `[re, im]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldDielectric {
    /// `"bare"`, `"real_tensor"`, `"isotropic"` or `"screened_completely"`.
    pub treatment: String,
    /// For `"isotropic"`: `max |ε_ab − ε̄ δ_ab| / |ε̄|`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anisotropy: Option<f64>,
    /// `ε(z)` with local fields, Cartesian; absent when the term was left
    /// bare or screened completely.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor: Option<[[[f64; 2]; 3]; 3]>,
    /// `1 − 4πΠ(z)`, the Drude term included; absent likewise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub without_local_fields: Option<[[[f64; 2]; 3]; 3]>,
    /// `ξ_ε(z)` in Hartree.
    pub madelung_ha: [f64; 2],
    /// `ξ_ε(z) − ξ` in Hartree.
    pub shift_ha: [f64; 2],
}

/// The measured analytic properties of a spectral result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldSpectralAnalytic {
    /// Largest odd part over the frequencies.
    pub odd: f64,
    /// On the real axis, the largest `Im U_ii(ω)` at `ω > 0`, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absorption_ha: Option<f64>,
    /// On the imaginary axis, the largest `|Im U_ij|`, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reality_ha: Option<f64>,
    /// Largest `|U_ij(z) − U_ji(z)|`, complex, in Hartree.
    pub asymmetry_ha: f64,
}

/// The Drude limit of a set of states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldDrude {
    /// The squared plasma frequency tensor `Ω²`, in Hartree².
    pub plasma_ha2: [[f64; 3]; 3],
    /// Eigenvalues of `plasma_ha2`, ascending.
    pub principal_ha2: [f64; 3],
    /// Partially filled states that entered.
    pub states: usize,
    /// The smeared density of states at the Fermi level per volume, both
    /// spins, Hartree⁻¹ Bohr⁻³.
    pub density_of_states: f64,
    /// Largest `|v_nm|` between distinct degenerate Fermi-surface states, in
    /// Hartree Bohr.
    pub multiplet_velocity: f64,
}

/// The interactions between the Wannier functions screened dynamically, on
/// the imaginary-frequency grid of the job: `U(iω)`, `U′(iω)`, `J(iω)` and
/// `V(R, iω)`. No real-frequency value and no analytic continuation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldFrequency {
    /// `"crpa_imaginary"` or `"rpa_imaginary"`.
    pub kind: String,
    /// Bands in the polarisation.
    pub bands: usize,
    /// Dielectric cutoff in Hartree.
    pub cutoff_ha: f64,
    /// One point per frequency, in the order given.
    pub points: Vec<DownfoldFrequencyPoint>,
    /// Reality, monotonicity and the approach to the bare interaction,
    /// measured.
    pub analytic: DownfoldAnalytic,
    /// What a reader must know before using the numbers, verbatim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// The interaction at one imaginary frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldFrequencyPoint {
    /// `ω` in Hartree.
    pub frequency_ha: f64,
    /// The larger relative odd part, of the polarisation or of the wings of
    /// its limit `q → 0`, at this frequency: zero at `ω = 0`. Discarded; a
    /// set above the engine's tolerance is refused.
    pub odd: f64,
    /// The elements at this frequency, with their screening record.
    pub interactions: DownfoldInteractions,
    /// The screening's own statements at this frequency, verbatim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// The measured analytic properties of a frequency-dependent interaction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldAnalytic {
    /// Largest imaginary part discarded from any element at any frequency,
    /// in Hartree.
    pub imaginary_ha: f64,
    /// Largest odd part over the frequencies.
    pub odd: f64,
    /// Largest fall of an on-site `U_ii` between neighbouring frequencies,
    /// in Hartree: at most rounding when `U` rises monotonically.
    pub largest_fall_ha: f64,
    /// `U_bare,ii − U_ii(iω)` at the last frequency, per function, in
    /// Hartree.
    pub remaining_ha: Vec<f64>,
    /// `ω² (U_bare,ii − U_ii(iω))` at the last frequency, per function, in
    /// Hartree³: the coefficient of the `ω⁻²` tail once it is reached.
    pub tail_ha3: Vec<f64>,
    /// Largest relative change of that coefficient from the frequency before
    /// the last; absent when fewer than two frequencies are positive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_change: Option<f64>,
}

/// The spread and its three parts, in Bohr².
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WannierSpread {
    /// Gauge-invariant part.
    pub invariant: f64,
    /// Band-off-diagonal part.
    pub off_diagonal: f64,
    /// Band-diagonal part.
    pub diagonal: f64,
    /// Their sum.
    pub total: f64,
}

/// Summary of the spread minimisation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WannierLocalisation {
    /// Whether the convergence criterion was met.
    pub converged: bool,
    /// Accepted steps.
    pub steps: usize,
    /// Total spread of the projected gauge, in Bohr².
    pub initial_spread_bohr2: f64,
    /// Total spread at the end, in Bohr².
    pub final_spread_bohr2: f64,
    /// Norm of the gradient at the end.
    pub gradient_norm: f64,
    /// Imaginary-to-real ratio of every function, when checked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reality: Option<Vec<f64>>,
}

/// Summary of the disentanglement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WannierDisentanglement {
    /// Whether the convergence criterion was met.
    pub converged: bool,
    /// Iterations run.
    pub iterations: usize,
    /// The final `Ω_I` in Bohr².
    pub invariant_spread_bohr2: f64,
    /// Largest deviation of the subspace from orthonormality.
    pub orthonormality: f64,
}

/// The largest matrix element of `H(R)` at one distance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WannierDecay {
    /// `|R|` in Bohr.
    pub distance_bohr: f64,
    /// Largest `|H_ij(R)|` at that distance, in Hartree.
    pub largest_ha: f64,
}

/// Coulomb interactions between the Wannier functions, in Hartree, matrices
/// row-major `J × J`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldInteractions {
    /// `"bare"`, `"crpa_static"` or `"rpa_static"`; at an imaginary frequency
    /// (`DownfoldFrequencyPoint`) `"crpa_imaginary"` or `"rpa_imaginary"`.
    pub kind: String,
    /// Density–density elements `U_ij`: the diagonal is `U`, the rest `U′`.
    pub density_ha: Vec<f64>,
    /// Finite-size estimate of every element of `density_ha`.
    pub density_finite_size_ha: Vec<f64>,
    /// Exchange elements `J_ij`; empty when not requested.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exchange_ha: Vec<f64>,
    /// Inter-site elements `V_ij(R)`, by increasing `|R|`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intersite: Vec<DownfoldIntersite>,
    /// The Madelung constant of the supercell lattice; for the slab
    /// interaction the two-dimensional constant `ξ_2D` of the sheet.
    pub madelung_ha: f64,
    /// How a screened interaction was obtained; absent for the bare one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screening: Option<DownfoldScreening>,
    /// `"slab"` for the slab-truncated interaction of an isolated sheet;
    /// absent for the periodic interaction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coulomb: Option<String>,
    /// For the slab interaction, the largest fraction `f` of any Wannier
    /// density farther than a quarter of the cell height from its centre
    /// along the normal: a bare density–density element misses at most
    /// `2f/z_c` Hartree by the truncation, `z_c` half the cell height.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confinement: Option<f64>,
}

/// Density–density elements between the home cell and one lattice vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldIntersite {
    /// The lattice vector, in units of the lattice vectors.
    pub vector: [i32; 3],
    /// `V_ij(R)` in Hartree, row-major.
    pub values_ha: Vec<f64>,
}

/// How a screened interaction was obtained and how converged it is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldScreening {
    /// Bands in the polarisation.
    pub bands: usize,
    /// Dielectric cutoff in Hartree.
    pub cutoff_ha: f64,
    /// Band indices whose internal transitions were removed; empty for RPA.
    pub target: Vec<usize>,
    /// Whether nothing was removed, so that the result is the RPA one.
    pub equals_rpa: bool,
    /// The bare on-site elements from the same assembly.
    pub bare_onsite_ha: Vec<f64>,
    /// On-site elements along the band sequence: `(bands, U_ii)`.
    pub band_sequence: Vec<(usize, Vec<f64>)>,
    /// On-site elements along the cutoff sequence: `(cutoff, U_ii)`.
    pub cutoff_sequence: Vec<(f64, Vec<f64>)>,
    /// Mean head of the inverse dielectric matrix at the shortest
    /// wavevectors of the mesh; absent on a mesh of one point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_inverse_dielectric: Option<f64>,
    /// The engine's estimate of what the unscreened `Q = 0` term leaves in
    /// every density–density element, in Hartree; zero when that term was
    /// screened by the limit `q → 0` (`long_wavelength`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_excess_ha: Option<f64>,
    /// How the `Q = 0` term was treated: `"kp_head"` (screened by the k·p
    /// limit `q → 0`, `long_wavelength`), `"thomas_fermi"` (screened
    /// completely by the static limit of a metal that conducts in three
    /// directions, `thomas_fermi`) or `"unscreened"` (the bare Madelung
    /// term). Absent from results written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q0_treatment: Option<String>,
    /// The limit `q → 0` that screened the `Q = 0` term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_wavelength: Option<DownfoldLongWavelength>,
    /// The static (Thomas–Fermi) limit of a metal that screened the `Q = 0`
    /// term completely. Absent for an insulator, a metal whose Fermi surface
    /// lies inside the target, and results written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thomas_fermi: Option<DownfoldThomasFermi>,
    /// How the transitions of an entangled subspace were weighted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projected: Option<DownfoldProjected>,
}

/// The limit `q → 0` of the constrained polarisation that screened the
/// `Q = 0` term of a screened interaction. Tensors Cartesian and
/// dimensionless, energies in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldLongWavelength {
    /// The velocity operator of the k·p head and wings: `"pseudopotential"`
    /// (the nonlocal commutator included) or `"local"`.
    pub velocities: String,
    /// The macroscopic tensor of the constrained polarisation, with local
    /// fields.
    pub tensor: [[f64; 3]; 3],
    /// The same without local fields.
    pub tensor_without_local_fields: [[f64; 3]; 3],
    /// Eigenvalues of `tensor`, ascending.
    pub principal: [f64; 3],
    /// Eigenvalues of `tensor_without_local_fields`, ascending.
    pub principal_without_local_fields: [f64; 3],
    /// `ξ`: the Madelung constant of the supercell lattice.
    pub madelung_ha: f64,
    /// `ξ_ε`: the Madelung constant of the screened kernel on the supercell.
    pub screened_madelung_ha: f64,
    /// `ξ_ε − ξ`: what screening the `Q = 0` term added to every
    /// density–density element (per unit charge squared).
    pub shift_ha: f64,
    /// How much the `Q = 0` term would change were it screened by the head
    /// at the shortest wavevectors of the mesh instead of its limit: a
    /// heuristic measure of how well the mesh resolves the screening near
    /// `q = 0`. Absent on a mesh of one point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spread_ha: Option<f64>,
}

/// The static (Thomas–Fermi) limit `q → 0` of a smeared metal that conducts
/// in three directions (`qemicore_wannier::crpa`): the `Q = 0` term screened
/// completely, its Madelung term `ξ` replaced by zero, the `q = 0` body the
/// Schur complement of the diverging head. Energies in Hartree, lengths in
/// Bohr.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldThomasFermi {
    /// The velocity operator of the plasma tensor that established that the
    /// metal conducts in three directions: `"pseudopotential"` or `"local"`.
    pub velocities: String,
    /// Eigenvalues of the squared plasma frequency tensor `Ω²`, ascending,
    /// in Hartree²: every one positive.
    pub plasma_principal_ha2: [f64; 3],
    /// Partially filled states at the Fermi surface that screen.
    pub states: usize,
    /// `D = −P₀₀(q = 0)`, in Hartree⁻¹ Bohr⁻³: the smeared density of states
    /// at the Fermi level per volume, both spins.
    pub density_of_states: f64,
    /// `D_eff`, the density of states with local fields (the Fermi-surface
    /// wings eliminated through the body), in Hartree⁻¹ Bohr⁻³; equal to `D`
    /// without local fields.
    pub effective_density_of_states: f64,
    /// `k_TF = √(4π D_eff)`, in Bohr⁻¹.
    pub wavevector_per_bohr: f64,
    /// `−ξ`: what screening the `Q = 0` term completely added to every
    /// density–density element (per unit charge squared).
    pub shift_ha: f64,
    /// `1/(D_eff Ω_sc)`: the value the `q = 0` term of the sum would take
    /// with `W₀₀(q = 0) = 1/D_eff` instead of zero — the size of the
    /// finite-mesh error of screening that term completely, which falls as
    /// `1/N_k`.
    pub cell_term_ha: f64,
    /// `ξ ⟨[ε̃⁻¹]₀₀(q_min)⟩`: how much the `Q = 0` term would be were it
    /// screened by the head at the shortest wavevectors of the mesh instead
    /// of its limit. Absent on a mesh of one point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spread_ha: Option<f64>,
}

/// The weighted (projected) constrained polarisation of an entangled
/// subspace: every transition carries `1 − p_nk p_mk'`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldProjected {
    /// Bands with any weight in the subspace at some mesh point.
    pub bands: Vec<usize>,
    /// States that lie partly in the subspace.
    pub mixed_states: usize,
    /// Transitions whose weight was reduced but not removed.
    pub reduced_transitions: usize,
}

/// The Hubbard-class reduction of the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldHubbard {
    /// On-site energies `H_ii(0)` in Hartree.
    pub energies_ha: Vec<f64>,
    /// On-site `U_ii` in Hartree, when interactions were computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub u_ha: Option<Vec<f64>>,
    /// Smallest inter-site centre distance, in Bohr.
    pub nearest_distance_bohr: f64,
    /// Nearest-neighbour hopping elements kept.
    pub kept_hoppings: usize,
    /// Root of the summed squares of the dropped hoppings, in Hartree.
    pub dropped_hopping_norm_ha: f64,
    /// Largest dropped hopping, in Hartree.
    pub dropped_hopping_max_ha: f64,
    /// Largest dropped interaction element, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dropped_interaction_max_ha: Option<f64>,
    /// Largest band deviation of the reduced model on the sampled points.
    pub band_deviation_ha: f64,
}

/// One typed error term of a downfolded model, as `qemicore-wannier` reports it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DownfoldErrorTerm {
    /// The term's name.
    pub name: String,
    /// The number, when one was obtained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Unit of the number.
    pub unit: String,
    /// `"measured"`, `"bound"` or `"heuristic"`.
    pub basis: String,
    /// What was compared, or why there is no number.
    pub detail: String,
}

/// Thresholds and constraints of a cell relaxation (`qemicore_opt::cell`).
/// Every member has a default, written into the canonical document. What is
/// not listed here — the trust radius, the strain step, the model Hessian —
/// is the driver's own default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellRelaxSpec {
    /// External pressure in GPa; the enthalpy `E + pΩ` is minimised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_gpa: Option<f64>,
    /// Largest force component that counts as converged, Hartree per Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_force_ha_per_bohr: Option<f64>,
    /// Largest stress component that counts as converged, in GPa.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_stress_gpa: Option<f64>,
    /// Accepted steps allowed over all macro-cycles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cycles: Option<u32>,
    /// Reference lattices allowed, the first included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_macro_cycles: Option<u32>,
    /// Mismatch between a relaxed lattice and the reference lattice its plane
    /// waves were chosen for that ends the macro-cycles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_tolerance: Option<f64>,
    /// Hold the cell volume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_volume: Option<bool>,
    /// Hold the cell shape: a uniform scaling only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_shape: Option<bool>,
    /// Hold Cartesian strain components, in the order `xx, yy, zz, yz, xz,
    /// xy`; all six hold the cell and relax the atoms alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strain_mask: Option<[bool; 6]>,
    /// Hold ratios of lattice-vector lengths: `[2, 0]` is `c/a`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_ratios: Option<Vec<[u32; 2]>>,
    /// Hold the angles `α`, `β`, `γ`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_angles: Option<[bool; 3]>,
    /// Hold these atoms (result site order) at their fractional positions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_atoms: Option<Vec<u32>>,
    /// Space-group symmetry held as constraints: `"detect"` finds the
    /// operations of the starting structure and holds them through the
    /// relaxation; `"none"`, or absent, holds none. Enters the identity only
    /// as `"detect"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<String>,
}

/// A relaxed cell (`qemicore_opt::cell`), with the history that led to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellRelaxation {
    /// Lattice reached, rows in Bohr.
    pub lattice_bohr: [[f64; 3]; 3],
    /// `|a|`, `|b|`, `|c|` in Bohr.
    pub lengths_bohr: [f64; 3],
    /// `α`, `β`, `γ` in degrees.
    pub angles_deg: [f64; 3],
    /// Fractional positions reached, unwrapped, in result site order.
    pub fractional: Vec<[f64; 3]>,
    /// Cell volume in Bohr³.
    pub volume_bohr3: f64,
    /// Energy per cell at that structure, in Hartree: the free energy with
    /// smearing, which the forces and stress differentiate.
    pub energy_ha: f64,
    /// `E + pΩ` at that structure, in Hartree.
    pub enthalpy_ha: f64,
    /// External pressure, in GPa.
    pub pressure_gpa: f64,
    /// Largest force component in the free subspace, Hartree per Bohr.
    pub max_force_ha_per_bohr: f64,
    /// Largest stress component in the free subspace with the external
    /// pressure included, in Hartree per Bohr³.
    pub max_stress_ha_per_bohr3: f64,
    /// The same in GPa.
    pub max_stress_gpa: f64,
    /// Whether every criterion was met.
    pub converged: bool,
    /// `"converged"`, `"cycle_limit"` or `"macro_cycle_limit"`.
    pub stop: String,
    /// Calls of the engine, rejected trials included.
    pub evaluations: usize,
    /// Reference lattices used: a plane-wave energy is smooth in the cell
    /// only at a fixed set of plane waves, so the cell is relaxed at one
    /// reference, re-referenced, and relaxed again.
    pub macro_cycles: usize,
    /// Mismatch left between the final lattice and the reference its plane
    /// waves were chosen for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_mismatch: Option<f64>,
    /// What the last change of reference did to the energy (Hartree), the
    /// largest force (Hartree/Bohr) and the largest stress (Hartree/Bohr³).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_jump: Option<[f64; 3]>,
    /// Curvature of the optimiser's final model Hessian along a uniform
    /// dilation, Hartree per Bohr³. A by-product of the optimiser and not a
    /// bulk modulus.
    pub optimizer_cell_curvature_ha_per_bohr3: f64,
    /// The constraints in force, by name.
    pub held: Vec<String>,
    /// Coordinates left free, of the `3N + 6`.
    pub free_dimension: usize,
    /// Largest `|Ω/Ω₀ − 1|` over the history when the volume is held.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_drift: Option<f64>,
    /// Largest residual of a held volume, ratio or angle at the end.
    pub max_violation: f64,
    /// Largest force component the constraints hold against, Hartree per Bohr.
    pub held_force_ha_per_bohr: f64,
    /// Largest stress component the constraints hold against, Hartree per Bohr³.
    pub held_stress_ha_per_bohr3: f64,
    /// Every evaluation the walk moved to, the start included.
    pub history: Vec<CellRelaxationStep>,
    /// The space-group symmetry held, when `cell.relax.symmetry = "detect"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<CellRelaxationSymmetry>,
    /// Why no stress was evaluated, for the atoms of a held cell relaxed
    /// where the engine has none (a slab, a Hubbard term): the engine's
    /// refusal. The driver was given a zero stress, so
    /// `held_stress_ha_per_bohr3` is zero by construction, not measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stress_unavailable: Option<String>,
}

/// The symmetry a cell relaxation held (`cell.relax.symmetry = "detect"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellRelaxationSymmetry {
    /// Operations found for the starting structure and held.
    pub operations: usize,
    /// Hermann–Mauguin class of their point group.
    pub point_group: String,
    /// Its crystal system.
    pub crystal_system: String,
    /// Site tolerance of the search, in Bohr.
    pub detection_tolerance_bohr: f64,
    /// Largest distance by which an operation missed an atom of the start, in
    /// Bohr; the start is not symmetrised, so this much asymmetry is kept.
    pub start_residual_bohr: f64,
    /// Largest drift off the group of any structure evaluated, in Bohr; the
    /// walk stops with an error beyond `drift_tolerance_bohr`.
    pub max_drift_bohr: f64,
    /// The drift that stops the walk, in Bohr.
    pub drift_tolerance_bohr: f64,
    /// Free internal parameters: the reduced atomic coordinates.
    pub free_internal: usize,
    /// Free strain components: the strains the point group leaves, less what
    /// the other constraints hold.
    pub free_strain: usize,
    /// Coordinates the walk would have had without the operations, under the
    /// same other constraints.
    pub unconstrained_dimension: usize,
    /// Operations the engine's own space-group reduction found at the final
    /// structure, with `cell.plane_wave.symmetry = "space_group"`; it is
    /// recomputed at every structure, so the mesh always belongs to the
    /// geometry it is used for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_operations: Option<usize>,
}

/// One record of a relaxation's history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CellRelaxationStep {
    /// `"start"`, `"accepted"` or `"rereference"`.
    pub kind: String,
    /// Macro-cycle it belongs to, from zero.
    pub macro_cycle: usize,
    /// Energy per cell, in Hartree.
    pub energy_ha: f64,
    /// `E + pΩ`, in Hartree.
    pub enthalpy_ha: f64,
    /// Lattice vectors as rows, in Bohr.
    pub lattice_bohr: [[f64; 3]; 3],
    /// Cell volume, in Bohr³.
    pub volume_bohr3: f64,
    /// Largest free force component, Hartree per Bohr.
    pub max_force_ha_per_bohr: f64,
    /// Largest free stress component, Hartree per Bohr³.
    pub max_stress_ha_per_bohr3: f64,
    /// Largest displacement taken, in Bohr.
    pub max_displacement_bohr: f64,
    /// Uphill trials discarded before the step was accepted.
    pub rejected: usize,
}

/// Controls of the Gaussian Bloch engine (`qemicore-gbloch`): the k-mesh, the
/// auxiliary basis, and every truncation of a lattice sum. Only the mesh has
/// no default; every other member is the engine's own default, written into
/// the canonical document. The orbital basis is `method.basis`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GaussianCellSpec {
    /// Divisions of the uniform Γ-centred mesh along the three reciprocal
    /// vectors, unreduced: every point of weight `1/N_k`. No default.
    pub kmesh: [u32; 3],
    /// Auxiliary basis of the density fit, by its vendored name. A set
    /// fitted for Coulomb and exchange; a correlation-fitting set is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<String>,
    /// Exponent of the compensating Gaussians that separate the Coulomb
    /// interaction into a short-range and a smooth part, in Bohr⁻².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta: Option<f64>,
    /// An orbital shell pair enters every lattice sum while its rigorous
    /// overlap or kinetic bound is at least this, in atomic units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_threshold: Option<f64>,
    /// A short-range three- or two-centre term enters while its estimate is
    /// at least this, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_range_threshold: Option<f64>,
    /// The reciprocal sum of the smooth part runs to the wavevector at which
    /// its Gaussian weight has fallen to this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reciprocal_threshold: Option<f64>,
    /// Pivot floor of the Coulomb metric relative to its largest diagonal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_threshold: Option<f64>,
    /// Eigenvalues of `S(k)` below this are projected out and counted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_dependency_threshold: Option<f64>,
    /// Largest orbital-gradient element at convergence, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<f64>,
    /// Fock builds allowed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// The cell quadrature of a Kohn–Sham job; refused on every other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<GaussianCellGridSpec>,
    /// A second quadrature on which the exchange–correlation energy of the
    /// converged density is evaluated again, to measure the quadrature term.
    /// Kohn–Sham only; absent, nothing is measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_grid: Option<GaussianCellGridSpec>,
    /// Whether the result carries the band energies at every k-point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eigenvalues: Option<bool>,
    /// Band filling: fixed (the default, written as absent), or Fermi–Dirac,
    /// Gaussian, Methfessel–Paxton (with its order) or cold smearing of a
    /// stated width. Smearing on `GTO-MP2` is refused by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occupations: Option<PlaneWaveOccupationsSpec>,
    /// Collinear spin: the unrestricted cycles of `GTO-HF` and `GTO-DFT`.
    /// Absent, the cell is restricted. Refused on `GTO-MP2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<GaussianCellSpinSpec>,
    /// Site moments of the unrestricted start, in Bohr magnetons, one per
    /// atom of the cell in the structure's order, summing to
    /// `spin.unpaired`: the start of a broken-symmetry state such as an
    /// antiferromagnet. Requires `spin`; absent, both channels start from the
    /// core Hamiltonian.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_moments: Option<Vec<f64>>,
    /// The finite-difference stencil of `task.prop = "gradient"`; refused on
    /// every other property. Resolved and written whole on a gradient job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forces: Option<GaussianCellForcesSpec>,
    /// How the fitted exchange matrix is contracted: `"density"` (the
    /// default) with the full density matrix, or `"orbitals"` with the
    /// occupied orbitals, which costs `N² N_occ` per auxiliary function and
    /// k-pair in place of `2 N³`. The two are one matrix up to the order of
    /// the floating-point sums (energies agree to about `1e-13` Hartree),
    /// not bit for bit, so the default is unchanged. Written into the
    /// canonical document only when it names `"orbitals"`; refused on a
    /// functional without exact exchange, which builds no exchange matrix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange_contraction: Option<String>,
    /// Which fitted k-pair tensors are kept in memory: `"every"` (the
    /// default) keeps one for every ordered pair of k-points the job reads,
    /// `"unique"` one for each set of pairs related by transposition and
    /// time reversal and rebuilds the others when they are read: about a
    /// quarter of the tensors on a large mesh. The rebuilt tensors agree
    /// with the stored ones to rounding, not bit for bit (energies within
    /// about `1e-15` Hartree), so the default is unchanged. Written into the
    /// canonical document only when it names `"unique"`; refused on
    /// `task.prop = "gradient"`, where it was not measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_storage: Option<String>,
    /// How the Coulomb interaction of the density fit is divided between
    /// the real-space and the reciprocal lattice sum: `"compensated"` (the
    /// default), with compensating Gaussians of exponent `eta`, or
    /// `"range_separated"`, with the kernel divided as
    /// `erfc(ωr)/r + erf(ωr)/r` and every diffuse primitive summed in
    /// reciprocal space alone. Both sum the same integrals and cut
    /// different terms, so energies differ at the level of the lattice-sum
    /// truncation, not of rounding: the default is unchanged. Written into
    /// the canonical document only when it names `"range_separated"`, with
    /// `fit_omega`; `eta`, which that fit does not read, is then refused
    /// and left out. Refused on `task.prop = "gradient"` and with
    /// `reference_grid`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<String>,
    /// The range-separation parameter `ω` of `fit = "range_separated"`, in
    /// Bohr⁻¹, between 0.1 and 3; `0.6` when absent. Refused without that
    /// fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_omega: Option<f64>,
    /// Options of `GTO-MP2`: a named variant (spin-component scaling or an
    /// energy-gap regulariser), a frozen core, and a correlation-fitting
    /// auxiliary set for the correlation integrals. Refused on every other
    /// method. Absent, the job is conventional all-electron MP2 over the
    /// mean field's own fit, with the identity it had before the block
    /// existed; a block that asks for nothing but that is written as absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mp2: Option<GaussianCellMp2Spec>,
    /// A second, coarser mesh of the same shape: the job runs on both and
    /// extrapolates the energy per cell linearly in `1/N_k`, reporting both
    /// runs and the size of the step as a heuristic uncertainty. Read by
    /// `GTO-HF`, `GTO-MP2` and a hybrid `GTO-DFT` energy with fixed
    /// occupations; refused elsewhere by name. Absent, one mesh runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finite_size: Option<GaussianCellFiniteSizeSpec>,
    /// A fragment correction of a `GTO-MP2` energy: the atoms of the
    /// primitive cell are embedded in the Born–von Kármán supercell the
    /// mesh folds to, solved with a coupled-cluster solver and with MP2 in
    /// the same clusters, and the difference is added to the k-point MP2
    /// energy per cell (`qemicore_embed::periodic_sie`). Toy scale: the
    /// supercell's two-electron integrals are held dense, at most 64
    /// functions. Refused on every other method and with every other MP2
    /// option. Absent, the job is the job it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragment_correction: Option<GaussianCellFragmentCorrectionSpec>,
}

/// The fragment correction of a `GTO-MP2` job
/// ([`GaussianCellSpec::fragment_correction`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GaussianCellFragmentCorrectionSpec {
    /// The fragments: lists of atoms of the primitive cell, numbered from
    /// one in the structure's order, disjoint and together holding every
    /// atom of the cell, so that the correction is that of one cell. No
    /// default: `[[1, 2]]` is one fragment of a two-atom cell.
    #[serde(default)]
    pub fragments: Vec<Vec<u32>>,
    /// The high-level solver: `"ccsd(t)"` (the default) or `"ccsd"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
    /// Entanglement threshold of the fragment–environment bath; `1e-6`
    /// when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bath_threshold: Option<f64>,
    /// Occupation threshold of the bath natural orbitals added to each
    /// cluster; `1e-6` when absent, and zero makes every cluster the whole
    /// supercell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bno_threshold: Option<f64>,
}

/// Options of a `GTO-MP2` job ([`GaussianCellSpec::mp2`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GaussianCellMp2Spec {
    /// `"MP2"` (the default), `"SCS-MP2"`, `"SOS-MP2"`, `"kappa-MP2"` or
    /// `"sigma2-MP2"`: the names and the definitions of the molecular
    /// variants. Written back in its canonical spelling, and only when it is
    /// not `"MP2"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    /// `κ` of `kappa-MP2`, in inverse Hartree; default 1.1, the published
    /// recommendation. Refused on every other variant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa: Option<f64>,
    /// `σ` of `sigma2-MP2`, in inverse Hartree squared; default 0.4, the
    /// published recommendation. Refused on every other variant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    /// Bands per cell left out of the correlation, from the lowest: a count,
    /// `"conventional"` (the molecular table summed over the atoms of the
    /// cell) or `"none"`. The frozen bands must be separated in energy from
    /// the correlated ones over the whole mesh; a job whose bands are not is
    /// a failed result. Written back as given, and only when it freezes
    /// something or names the convention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_core: Option<super::job::FrozenCoreSpec>,
    /// A correlation-fitting (RI) auxiliary set for the correlation
    /// integrals alone: a second fit of the cell over it, beside the fit of
    /// the mean field over `cell.gaussian.auxiliary`. Absent, the
    /// correlation integrals read the mean field's fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<String>,
}

/// The second mesh of a two-mesh extrapolation
/// ([`GaussianCellSpec::finite_size`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GaussianCellFiniteSizeSpec {
    /// Divisions of the coarser mesh. `cell.gaussian.kmesh` must stand in
    /// one ratio to it, greater than one, along every axis (2×2×2 with 3×3×3
    /// or 4×4×4), so that the two meshes fold to supercells of one shape.
    pub coarse_kmesh: [u32; 3],
}

/// The finite-difference stencil of a Gaussian periodic gradient job.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GaussianCellForcesSpec {
    /// Displacement `h` of each Cartesian coordinate, in Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_bohr: Option<f64>,
    /// Whether the points at `±2h` are added and the difference
    /// Richardson-extrapolated, which gives each component an error estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub richardson: Option<bool>,
}

/// The spin state of a Gaussian cell job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GaussianCellSpinSpec {
    /// `N_α − N_β` per cell: the moment held, or the moment the cycle starts
    /// from when it is free.
    pub unpaired: u32,
    /// Whether the moment is held. Default: held. A free moment needs
    /// smearing; fixed occupations hold the moment by construction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_moment: Option<bool>,
}

/// One atom-centred quadrature of a Gaussian cell job, pruned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GaussianCellGridSpec {
    /// Radial shells per atom.
    pub radial: u32,
    /// Largest spherical-harmonic degree integrated exactly.
    pub angular_degree: u32,
}

/// The fitted tensors a job with `cell.gaussian.pair_storage = "unique"`
/// kept ([`GaussianBlochResult::pair_storage`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochPairStorage {
    /// `"unique"`: one tensor for each set of k-pairs related by
    /// transposition and time reversal.
    pub storage: String,
    /// The k-pairs the mean field's fit holds: `"every pair"` or `"the
    /// diagonal pairs"`.
    pub pairs: String,
    /// How many k-pairs that is.
    pub pairs_held: usize,
    /// Tensors kept in memory for them.
    pub stored_pairs: usize,
    /// Bytes of the kept tensors, `16 (N_aux + 1) N²` each.
    pub tensor_bytes: u64,
    /// Bytes the default storage would have kept for the same pairs.
    pub every_pair_bytes: u64,
}

/// The cutoffs of a range-separated density fit and the bound they give
/// ([`GaussianBlochResult::fit`]), for the fit of the mean field on the
/// job's own mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochFit {
    /// `"range_separated"`.
    pub scheme: String,
    /// The range-separation parameter `ω`, in Bohr⁻¹.
    pub omega: f64,
    /// Largest distance, in Bohr, between an auxiliary centre and an
    /// orbital pair at which a short-range term was summed.
    pub real_space_cutoff_bohr: f64,
    /// Wavevector length at which the reciprocal sum stopped, in Bohr⁻¹.
    pub plane_wave_cutoff: f64,
    /// Auxiliary primitives of exponent above `ω²`, divided between the two
    /// sums.
    pub compact_primitives: usize,
    /// Auxiliary primitives of exponent at most `ω²`, summed in reciprocal
    /// space alone.
    pub diffuse_primitives: usize,
    /// What the real-space cutoff leaves out of one fitted integral between
    /// distributions of unit integrated magnitude, in Hartree.
    pub short_range_bound_ha: f64,
    /// What the reciprocal cutoff leaves out of it, in Hartree.
    pub long_range_bound_ha: f64,
    /// Their sum.
    pub bound_ha: f64,
    /// What the bound is a bound on, and what it is not.
    pub statement: String,
}

/// What a Gaussian periodic job computed (`CalcResult::gaussian_bloch`).
/// Energies in Hartree **per unit cell**, k-points in reciprocal fractional
/// coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochResult {
    /// The method that ran: `"GTO-HF"`, `"GTO-DFT"` or `"GTO-MP2"`.
    pub method: String,
    /// The functional of a Kohn–Sham job, as the engine names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub functional: Option<String>,
    /// Fraction of exact exchange of a Kohn–Sham job; the Madelung term of
    /// the exchange divergence is scaled by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange_fraction: Option<f64>,
    /// `"orbitals"` when the job asked for the fitted exchange matrix to be
    /// contracted with the occupied orbitals
    /// (`cell.gaussian.exchange_contraction`). Absent, key and all, for the
    /// default contraction with the density.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange_contraction: Option<String>,
    /// What the fit kept in memory when the job asked for one tensor per
    /// set of related k-pairs (`cell.gaussian.pair_storage = "unique"`).
    /// Absent, key and all, for the default storage of every pair.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_storage: Option<GaussianBlochPairStorage>,
    /// The cutoffs and the bound of a range-separated density fit
    /// (`cell.gaussian.fit = "range_separated"`). Absent, key and all, for
    /// the default compensated fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<GaussianBlochFit>,
    /// Orbital basis, by its vendored name.
    pub basis: String,
    /// Auxiliary basis of the fit, by its vendored name.
    pub auxiliary: String,
    /// Orbital functions per cell.
    pub basis_functions: usize,
    /// Auxiliary functions per cell offered to the fit.
    pub auxiliary_functions: usize,
    /// Mesh divisions.
    pub divisions: [u32; 3],
    /// Electrons per cell the density holds, `(1/N_k) Σ_k Re tr[P(k) S(k)]`.
    pub electrons: f64,
    /// Doubly occupied bands per k-point.
    pub occupied_bands: usize,
    /// Whether the orbital gradient met the convergence threshold.
    pub converged: bool,
    /// Fock builds made.
    pub iterations: usize,
    /// Largest orbital-gradient element of the last build, in Hartree.
    pub residual: f64,
    /// The energy decomposition of the last build.
    pub energies: GaussianBlochEnergies,
    /// What `energy.total` of the result is.
    pub reported: String,
    /// Madelung constant `ξ` of the supercell the mesh folds to, in Hartree:
    /// the probe-charge treatment of the exchange divergence.
    pub madelung_ha: f64,
    /// Highest occupied band over the mesh, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valence_maximum_ha: Option<f64>,
    /// Lowest empty band over the mesh, in Hartree; absent when every band
    /// is occupied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conduction_minimum_ha: Option<f64>,
    /// Their difference, in Hartree, over the sampled points only; absent
    /// when every band is occupied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_ha: Option<f64>,
    /// The k-points, each of weight `1/N_k`, with the directions projected
    /// out of `S(k)` and, unless omitted, the band energies.
    pub kpoints: Vec<GaussianBlochKPoint>,
    /// Auxiliary functions the fit kept for each momentum transfer.
    pub auxiliary_retained: Vec<usize>,
    /// The Ewald truncation of the nuclear energy: a rigorous bound, when
    /// the Ewald sum states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nuclear_ewald_bound: Option<GaussianBlochFigure>,
    /// The effect of the lattice-sum truncations on the energy: an estimate.
    pub lattice_sum_estimate: GaussianBlochFigure,
    /// The cell quadrature of a Kohn–Sham job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadrature: Option<GaussianBlochQuadrature>,
    /// The second-order correlation energy of a `GTO-MP2` job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mp2: Option<GaussianBlochMp2>,
    /// The smearing of a state with fractional occupations: the Fermi
    /// levels, the entropy and the free energy, which is `energy.total`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smearing: Option<GaussianBlochSmearing>,
    /// The two spin channels of an unrestricted state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<GaussianBlochSpin>,
    /// Finite-difference nuclear forces, for `task.prop = "gradient"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forces: Option<GaussianBlochForces>,
    /// The two-mesh `1/N_k` extrapolation, when the job asked for one
    /// (`cell.gaussian.finite_size`). The rest of this block then describes
    /// the finer mesh, and `energy` of the result is the extrapolated one.
    /// Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finite_size: Option<GaussianBlochFiniteSize>,
    /// The fragment correction of a `GTO-MP2` job
    /// (`cell.gaussian.fragment_correction`): every term of the composite
    /// energy per primitive cell, the clusters, and what the bridge
    /// measured. `energy` of the result is then the composite. Absent, key
    /// and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragment_correction: Option<GaussianBlochFragmentCorrection>,
}

/// The composite of a periodic MP2 energy and a fragment correction
/// ([`GaussianBlochResult::fragment_correction`]):
/// `E/cell = E_HF + E_MP2(k-mesh) + Σ_x [E_x(high) − E_x(MP2)]`, the
/// fragments `x` holding the atoms of one primitive cell. Energies in
/// Hartree per primitive cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochFragmentCorrection {
    /// The high-level solver: `"ccsd(t)"` or `"ccsd"`.
    pub solver: String,
    /// The bath threshold used.
    pub bath_threshold: f64,
    /// The bath natural orbital threshold used.
    pub bno_threshold: f64,
    /// Hartree–Fock energy per cell.
    pub reference_ha: f64,
    /// Periodic (k-point) MP2 correlation energy per cell.
    pub periodic_mp2_ha: f64,
    /// The fragments' high-level correlation energy, `(T)` included.
    pub fragment_high_ha: f64,
    /// The `(T)` part of it, for CCSD(T).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragment_triples_ha: Option<f64>,
    /// The fragments' MP2 correlation energy in the same clusters.
    pub fragment_mp2_ha: f64,
    /// `fragment_high_ha − fragment_mp2_ha`.
    pub correction_ha: f64,
    /// `periodic_mp2_ha + correction_ha`.
    pub correlation_ha: f64,
    /// `reference_ha + correlation_ha`: `energy.total` of the result.
    pub total_ha: f64,
    /// One entry per fragment, in the order given.
    pub fragments: Vec<GaussianBlochFragment>,
    /// Primitive cells of the supercell: the k-points of the mesh.
    pub supercell_cells: usize,
    /// Basis functions of the supercell.
    pub supercell_functions: usize,
    /// Whether every cluster is the whole supercell.
    pub full_bath: bool,
    /// Largest element of the difference between the folded periodic Fock
    /// matrix and the Hartree–Fock one of the folded Hamiltonian, in
    /// Hartree: the measured consistency of the bridge.
    pub fock_defect_ha: f64,
    /// Gap of the supercell's orbital energies, in Hartree.
    pub gap_ha: f64,
    /// Madelung constant `ξ` of the supercell lattice, in Hartree, added as
    /// `ξ S⊗S` to every two-electron integral.
    pub madelung_ha: f64,
    /// What the composite is and is not.
    pub statement: String,
}

/// One fragment of a fragment correction
/// ([`GaussianBlochFragmentCorrection::fragments`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochFragment {
    /// The fragment's atoms of the primitive cell, numbered from one.
    pub atoms: Vec<usize>,
    /// Fragment orbitals (Löwdin orbitals of the supercell on those atoms).
    pub orbitals: usize,
    /// Occupied orbitals in the cluster.
    pub cluster_occupied: usize,
    /// Virtual orbitals in the cluster.
    pub cluster_virtual: usize,
    /// Occupied environment orbitals frozen outside the cluster.
    pub frozen_occupied: usize,
    /// Virtual environment orbitals left out of the cluster.
    pub discarded_virtual: usize,
    /// The fragment's share of the high-level correlation energy.
    pub high_ha: f64,
    /// Its share of the MP2 correlation energy in the same cluster.
    pub mp2_ha: f64,
    /// Their difference.
    pub correction_ha: f64,
}

/// A two-mesh extrapolation of the energy per cell in `1/N_k`
/// ([`GaussianBlochResult::finite_size`]):
/// `E_∞ = E_fine + (E_fine − E_coarse) · N_coarse / (N_fine − N_coarse)`,
/// for the self-consistent energy and the correlation energy separately.
/// Energies in Hartree per cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochFiniteSize {
    /// The coarser calculation.
    pub coarse: GaussianBlochMeshEnergy,
    /// The finer calculation: the job's own mesh.
    pub fine: GaussianBlochMeshEnergy,
    /// The extrapolated self-consistent energy: `energy.scf`.
    pub scf_ha: f64,
    /// The step taken beyond the finer self-consistent energy.
    pub scf_step_ha: f64,
    /// The extrapolated correlation energy of a `GTO-MP2` job:
    /// `energy.correlation`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_ha: Option<f64>,
    /// The step taken beyond the finer correlation energy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_step_ha: Option<f64>,
    /// The extrapolated energy per cell: `energy.total`.
    pub total_ha: f64,
    /// The size of the step beyond the finer mesh, the self-consistent and
    /// the correlation steps added in magnitude: a heuristic statement of
    /// the extrapolation's uncertainty.
    pub uncertainty_ha: f64,
    /// How that statement was arrived at: `"heuristic"`.
    pub evidence: String,
    /// What the extrapolation assumes.
    pub note: String,
}

/// One calculation of a two-mesh extrapolation, in Hartree per cell.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochMeshEnergy {
    /// Mesh divisions.
    pub divisions: [u32; 3],
    /// Number of k-points.
    pub kpoints: usize,
    /// Its self-consistent energy.
    pub scf_ha: f64,
    /// Its correlation energy, for `GTO-MP2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_ha: Option<f64>,
    /// Their sum.
    pub total_ha: f64,
    /// Fock builds its cycle made.
    pub iterations: usize,
    /// Largest orbital-gradient element of its last build, in Hartree.
    pub residual: f64,
}

/// The smeared occupations of a Gaussian periodic state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochSmearing {
    /// `"fermi_dirac"`, `"gaussian"`, `"methfessel_paxton"` or `"cold"`.
    pub kind: String,
    /// The order of a Methfessel–Paxton expansion; absent for every other
    /// scheme.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<u32>,
    /// Smearing width `σ`, in Hartree.
    pub width_ha: f64,
    /// Fermi level in Hartree: one, or one per spin channel when the moment
    /// is held.
    pub fermi_levels_ha: Vec<f64>,
    /// Entropy per cell `S`, dimensionless.
    pub entropy: f64,
    /// `−σS`, in Hartree per cell.
    pub entropy_energy_ha: f64,
    /// The internal energy `E` the cycle's energy terms sum to, Hartree per
    /// cell (`energies.total`).
    pub energy_internal_ha: f64,
    /// The free energy `F = E − σS` the cycle minimises, Hartree per cell:
    /// `energy.total` of the result.
    pub energy_free_ha: f64,
    /// The zero-width estimate `(E + F)/2`, Hartree per cell. An estimate.
    pub energy_zero_width_ha: f64,
    /// Which energy `energy.total` is: `"free"`.
    pub reported: String,
    /// Why.
    pub reported_because: String,
    /// Occupation in `[0, 1]` of every band, `[channel][k][band]`, without
    /// the electrons per state; absent when the job omits band energies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occupations: Option<Vec<Vec<Vec<f64>>>>,
}

/// The spin channels of an unrestricted Gaussian periodic state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochSpin {
    /// `N_α − N_β` per cell asked for.
    pub unpaired: u32,
    /// Whether the moment was held.
    pub fixed_moment: bool,
    /// `N_α − N_β` per cell the converged densities hold, in Bohr magnetons.
    pub moment: f64,
    /// The spin-up channel.
    pub alpha: GaussianBlochChannel,
    /// The spin-down channel.
    pub beta: GaussianBlochChannel,
    /// The site moments the start was built from, as the job gave them;
    /// absent for the core start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_moments: Option<Vec<f64>>,
    /// Mulliken spin population of each atom of the cell, in Bohr magnetons,
    /// summing to `moment`: whether the start's moments survived.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub site_moments: Vec<f64>,
    /// Spin contamination per cell, `δ = N_β − (1/N_k) Σ_k Re tr[P_α S P_β S]`;
    /// absent with smearing, where the state is not one determinant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_contamination: Option<f64>,
    /// `⟨S²⟩` of the Born–von Kármán crystal of `N_k` cells; absent with
    /// smearing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s_squared: Option<f64>,
}

/// Nuclear forces of a Gaussian periodic cell by finite differences of the
/// converged energy (`qemicore_gbloch::forces`): not analytic, and labelled
/// so.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochForces {
    /// `finite-difference`.
    pub method: String,
    /// The energy differentiated: `energy` with fixed occupations,
    /// `free_energy` (`E − σS`) with smearing.
    pub differentiated: String,
    /// That energy at the reference structure, Hartree per cell.
    pub energy_ha: f64,
    /// `−dE/dR` on each atom of the cell, Cartesian, Hartree per Bohr:
    /// Richardson-extrapolated when asked, the central difference otherwise.
    pub forces: Vec<[f64; 3]>,
    /// The central difference at `h` of each component.
    pub central: Vec<[f64; 3]>,
    /// `|D(h) − D(2h)|/3` of each component with Richardson extrapolation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_estimate: Option<Vec<[f64; 3]>>,
    /// Sum of the forces, Hartree per Bohr: zero for the exact energy by
    /// translational invariance, so a measure of the truncation noise.
    pub net_force: [f64; 3],
    /// Displacement `h`, Bohr.
    pub step_bohr: f64,
    /// Whether the points at `±2h` were added.
    pub richardson: bool,
    /// Complete calculations made, the reference included.
    pub evaluations: usize,
    /// Largest final residual over every calculation, Hartree.
    pub worst_residual: f64,
    /// What the numbers are and are not.
    pub statement: String,
}

/// One spin channel of an unrestricted Gaussian periodic state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochChannel {
    /// Electrons of this spin per cell the density holds.
    pub electrons: f64,
    /// Bands occupied at every k-point with fixed occupations; absent with
    /// smearing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occupied_bands: Option<usize>,
    /// Lowest empty band minus highest occupied band of this channel over
    /// the mesh, in Hartree; with smearing, about the channel's Fermi level.
    /// Absent when the channel has no occupied or no empty band.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_ha: Option<f64>,
    /// Band energies at each k-point, in Hartree, ascending; absent when the
    /// job omits band energies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eigenvalues_ha: Option<Vec<Vec<f64>>>,
}

/// Energy decomposition of a Gaussian periodic state, Hartree per cell.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochEnergies {
    /// Kinetic energy.
    pub kinetic: f64,
    /// Electron–nucleus attraction, lattice-summed exactly.
    pub nuclear_attraction: f64,
    /// Hartree energy, fitted.
    pub coulomb: f64,
    /// Exact exchange with its Madelung term, times the fraction kept; zero
    /// for a pure functional.
    pub exchange: f64,
    /// Semilocal exchange–correlation energy of a Kohn–Sham job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xc: Option<f64>,
    /// Ewald energy of the nuclei in a uniform background.
    pub nuclear_repulsion: f64,
    /// Their sum: the self-consistent energy per cell.
    pub total: f64,
}

/// One k-point of a Gaussian periodic result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochKPoint {
    /// Reciprocal fractional coordinates.
    pub fractional: [f64; 3],
    /// Integration weight, `1/N_k`.
    pub weight: f64,
    /// Directions projected out of `S(k)` as linearly dependent.
    pub overlap_dropped: usize,
    /// Band energies in Hartree, ascending; absent when the job omitted them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eigenvalues_ha: Option<Vec<f64>>,
}

/// One accuracy figure of a Gaussian periodic result with what it is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochFigure {
    /// `"rigorous_bound"` or `"estimate"`.
    pub kind: String,
    /// The figure, in Hartree per cell.
    pub value_ha: f64,
    /// What it covers and what it does not.
    pub statement: String,
}

/// The cell quadrature of a Gaussian Kohn–Sham result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochQuadrature {
    /// Radial shells per atom.
    pub radial: u32,
    /// Largest angular degree.
    pub angular_degree: u32,
    /// Points of the quadrature.
    pub points: usize,
    /// Largest distance of a point from its atom, in Bohr.
    pub reach_bohr: f64,
    /// Electrons per cell the quadrature recovers from the final density.
    pub electrons: f64,
    /// Largest imaginary part of the density on the grid before it was
    /// dropped.
    pub density_imaginary: f64,
    /// Rigorous bound on what the lattice sum of one basis-function value
    /// leaves out.
    pub value_tail: f64,
    /// The measured change on a second grid, when one was asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<GaussianBlochReferenceGrid>,
}

/// The exchange–correlation energy of the converged density on a second grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochReferenceGrid {
    /// Radial shells per atom of the second grid.
    pub radial: u32,
    /// Its largest angular degree.
    pub angular_degree: u32,
    /// Its points.
    pub points: usize,
    /// `E_xc` on the second grid minus that on the grid of the cycle, in
    /// Hartree per cell: a measured difference of two quadratures, not a
    /// bound on the distance of either from the integral.
    pub energy_change_ha: f64,
    /// Electrons per cell the second grid recovers.
    pub electrons: f64,
}

/// The second-order correlation energy of a Gaussian periodic job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GaussianBlochMp2 {
    /// Correlation energy per cell, in Hartree.
    pub correlation_ha: f64,
    /// Hartree–Fock plus correlation energy per cell, in Hartree.
    pub total_ha: f64,
    /// Doubly occupied bands per k-point.
    pub occupied: usize,
    /// Fewest empty bands at any k-point.
    pub virtuals: usize,
    /// Which auxiliary set fitted the correlation integrals, and what that
    /// means for the number.
    pub fitting: String,
    /// Same-spin component per cell before any coefficient, in Hartree; the
    /// regularised one for a regularised variant. Absent only from results
    /// stored before the components were recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub same_spin_ha: Option<f64>,
    /// Opposite-spin component per cell before any coefficient, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opposite_spin_ha: Option<f64>,
    /// The named variant that produced `correlation_ha`
    /// (`cell.gaussian.mp2.variant`): its coefficients, its strength and,
    /// for a regularised one, the conventional components of the same pair
    /// sum. Absent, key and all, for conventional MP2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<super::result::Mp2VariantInfo>,
    /// Bands per cell left out of the correlation
    /// (`cell.gaussian.mp2.frozen_core`); absent when every band was
    /// correlated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_bands: Option<usize>,
    /// The correlation-fitting set of the correlation integrals
    /// (`cell.gaussian.mp2.auxiliary`); absent when they read the mean
    /// field's fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_auxiliary: Option<String>,
    /// Auxiliary functions of that set the second fit kept for each momentum
    /// transfer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_auxiliary_retained: Option<Vec<usize>>,
}

/// Controls of a phonon calculation on a plane-wave ground state: by finite
/// displacement in a supercell (`qemicore_opt::phonons`, the default), or
/// with `method = "dfpt"` by density-functional perturbation theory on a
/// commensurate wave-vector grid (`qemicore_pw::dfpt::phonon`) interpolated
/// by `qemicore_opt::phonons::reciprocal`. The supercell (finite
/// displacement) or `q_grid` (DFPT), the mesh and the broadening have no
/// default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononSpec {
    /// Repeats of the primitive cell along its three lattice vectors. Each
    /// must divide the corresponding division of `cell.plane_wave.kmesh`.
    /// Required by finite displacement, refused with `method = "dfpt"`;
    /// absent is written `[0, 0, 0]` and left out of the document.
    #[serde(default, skip_serializing_if = "no_supercell")]
    pub supercell: [u32; 3],
    /// Divisions of the uniform mesh of wave vectors the density of states
    /// and the thermodynamic functions are taken on.
    pub mesh: [u32; 3],
    /// Gaussian width of the density of states, in Hartree.
    pub broadening_ha: f64,
    /// Displacement of the central difference, in Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_bohr: Option<f64>,
    /// Whether the acoustic sum rule is imposed by the translation
    /// projection; the defect is measured and reported either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acoustic_sum_rule: Option<bool>,
    /// Temperatures of the thermodynamic functions, in Kelvin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperatures_k: Option<Vec<f64>>,
    /// A path of wave vectors for the dispersion; absent, none is computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<CellPhononPathSpec>,
    /// Cartesian directions sound velocities are wanted along.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sound_directions: Option<Vec<[f64; 3]>>,
    /// Masses of the primitive-cell atoms in unified atomic mass units, in
    /// result site order. Absent, the element table's (H to Ar).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub masses_u: Option<Vec<f64>>,
    /// `"detect"`: displace only the atoms and axes the space group of the
    /// structure cannot generate, and rebuild the rest by its operations.
    /// Absent (or `"none"`): all `6 N_prim` displacements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<String>,
    /// `"dfpt"`: compute the Born charges and `ε∞` of the non-analytic term
    /// by density-functional perturbation theory at Γ on the primitive
    /// cell's ground state, instead of reading `born_charges` and
    /// `epsilon_infinity` (which are then refused). Read with
    /// `nac_directions`. Enters the identity only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub born: Option<String>,
    /// Born effective charges `Z*_κ,γα` (field index first), one 3×3 tensor
    /// per primitive-cell atom in result site order, elementary charges.
    /// Supplied, or computed with `born = "dfpt"`; read with
    /// `epsilon_infinity` and `nac_directions` for the non-analytic term at
    /// the zone centre.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub born_charges: Option<Vec<[[f64; 3]; 3]>>,
    /// The high-frequency dielectric tensor, Cartesian, dimensionless.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon_infinity: Option<[[f64; 3]; 3]>,
    /// Cartesian directions along which the zone centre is approached, one
    /// `zone_centre` record each.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nac_directions: Option<Vec<[f64; 3]>>,
    /// `"dfpt"`: the dynamical matrices by density-functional perturbation
    /// theory at every wave vector of `q_grid`, transformed to force
    /// constants. Absent (or `"finite_displacement"`): displaced supercells.
    /// Enters the identity only when `"dfpt"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Divisions `n₁ × n₂ × n₃` of the commensurate wave-vector grid of a
    /// DFPT phonon job; read with `method = "dfpt"` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_grid: Option<[u32; 3]>,
    /// Force constants fitted by least squares to a displacement design
    /// (systematic or random), of orders up to four. Absent, they are
    /// differenced one displaced atom at a time. Finite displacement only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regression: Option<CellPhononRegressionSpec>,
    /// Rotational invariance and equilibrium imposed on the force constants
    /// of a two-dimensional crystal (a slab: exactly one open direction),
    /// which also admits a slab to a phonon job. Refused on a bulk cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invariance: Option<CellPhononInvarianceSpec>,
    /// The displacement amplitude as a measured rung, its `numeric` terms
    /// in the budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<CellPhononConvergenceSpec>,
    /// The quasi-harmonic approximation over a scan of volumes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qha: Option<CellPhononQhaSpec>,
    /// Effective force constants at a temperature by the self-consistent
    /// sampling loop of TDEP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tdep: Option<CellPhononTdepSpec>,
    /// The three-phonon thermal conductivity, from the second- and
    /// third-order force constants of `regression`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductivity: Option<CellPhononConductivitySpec>,
    /// The dynamical quadrupoles of a polar crystal in the long-range model
    /// of a DFPT phonon job (`qemicore_pw::dfpt::quadrupole`), computed on
    /// the ground state of the Born charges and `ε∞`. Read with
    /// `method = "dfpt"` on a cell of more than one element only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadrupoles: Option<CellPhononQuadrupolesSpec>,
}

/// Dynamical quadrupoles by finite differences of finite-`q` charge
/// responses (`qemicore_pw::dfpt::quadrupole`), added to the dipole–dipole
/// term of a DFPT phonon interpolation
/// (`qemicore_opt::phonons::reciprocal::run_with_quadrupoles`). Every member
/// has a default; an empty block asks for them at the defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononQuadrupolesSpec {
    /// The step `h` of the differences in the wave vector, in inverse Bohr:
    /// the responses are taken at `h n̂` (and `2h n̂` with `richardson`).
    /// Default 0.02.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_per_bohr: Option<f64>,
    /// Whether every direction is computed at `h` and `2h` and the two
    /// Richardson-extrapolated, which removes the `O(h²)` term and gives each
    /// component its step-error estimate. Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub richardson: Option<bool>,
}

/// Whether a phonon block names no supercell (a DFPT job).
#[allow(clippy::trivially_copy_pass_by_ref)] // serde's skip_serializing_if signature.
fn no_supercell(supercell: &[u32; 3]) -> bool {
    *supercell == [0; 3]
}

/// A path of wave vectors: consecutive vertices are joined.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononPathSpec {
    /// The vertices, at least two.
    pub vertices: Vec<CellPhononVertex>,
    /// Intervals each segment is divided into.
    pub intervals: u32,
}

/// A named wave vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononVertex {
    /// Label, e.g. `Γ`.
    pub label: String,
    /// Reduced coordinates of the primitive reciprocal lattice.
    pub q: [f64; 3],
}

/// Phonons of a crystal by finite displacement in a supercell
/// (`PlaneWaveResult::phonons`). Frequencies are `ħω`; an imaginary frequency
/// is a negative number. Thermodynamic functions are per primitive cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononResult {
    /// Repeats of the primitive cell along its lattice vectors.
    pub supercell: [u32; 3],
    /// Atoms of the supercell.
    pub supercell_atoms: usize,
    /// The k-mesh every displaced supercell was sampled on.
    pub supercell_kmesh: [u32; 3],
    /// The rule that mesh follows from.
    pub kmesh_rule: String,
    /// How the k-points of the displaced supercells were reduced, and why.
    pub displaced_symmetry: String,
    /// Displacement used, in Bohr.
    pub step_bohr: f64,
    /// Ground states of displaced supercells computed: `6 N_prim`.
    pub evaluations: usize,
    /// Masses of the primitive-cell atoms, unified atomic mass units.
    pub masses_u: Vec<f64>,
    /// Where the masses came from.
    pub masses_source: String,
    /// Diagnostics of the force constants.
    pub force_constants: PhononForceConstants,
    /// The modes at the zone centre.
    pub gamma: PhononModes,
    /// The uniform mesh the density of states and thermodynamics are from.
    pub mesh: PhononMesh,
    /// Gaussian-broadened density of states; absent with `dos_omitted`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dos: Option<PhononDos>,
    /// Why the density of states is not in the document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dos_omitted: Option<String>,
    /// Harmonic thermodynamic functions per primitive cell.
    pub thermodynamics: PhononThermodynamics,
    /// Frequencies along the path, when one was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispersion: Option<PhononDispersion>,
    /// Sound velocities, one entry per requested direction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sound: Vec<PhononSound>,
    /// What a reader must know before using the numbers, in the method's
    /// own words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// What these results do not contain, verbatim from the method.
    pub omitted: Vec<String>,
    /// The symmetry-reduced displacements, when the space group was used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<PhononSymmetry>,
    /// The modes at the zone centre with the non-analytic term of the
    /// supplied charges, one record per requested direction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zone_centre: Vec<PhononZoneCentre>,
    /// How well the fitted force constants describe their forces, with
    /// `cell.phonons.regression`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regression: Option<PhononRegressionReport>,
    /// What the invariance conditions changed, with
    /// `cell.phonons.invariance`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invariance: Option<PhononInvarianceResult>,
    /// The displacement-amplitude rung, with `cell.phonons.convergence`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amplitude_convergence: Option<PhononAmplitudeConvergence>,
    /// The quasi-harmonic approximation, with `cell.phonons.qha`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qha: Option<PhononQhaResult>,
    /// Effective force constants at a temperature, with `cell.phonons.tdep`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tdep: Option<PhononTdepResult>,
    /// The thermal conductivity, with `cell.phonons.conductivity`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductivity: Option<PhononConductivityResult>,
}

/// Phonons by density-functional perturbation theory at finite wave vector
/// (`PlaneWaveResult::dfpt_phonons`): the dynamical matrices of
/// `qemicore_pw::dfpt::phonon::on_grid` on the commensurate grid, their
/// force constants by `qemicore_opt::phonons::reciprocal::run` with the
/// dipole–dipole term of a polar crystal separated out and restored, and
/// what is built on them. Frequencies are `ħω`; an imaginary frequency is a
/// negative number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfptPhononResult {
    /// The level of theory.
    pub theory: String,
    /// Divisions of the wave-vector grid.
    pub q_grid: [u32; 3],
    /// Every wave vector of the grid and how its matrix was obtained.
    pub points: Vec<DfptPhononPoint>,
    /// Masses of the primitive-cell atoms, unified atomic mass units.
    pub masses_u: Vec<f64>,
    /// Where the masses came from.
    pub masses_source: String,
    /// Diagnostics of the force constants (`step_bohr`-free: no
    /// displacement was made).
    pub force_constants: PhononForceConstants,
    /// Largest `|C_ij − C_ji*|` of a grid matrix before it was made
    /// Hermitian, Hartree per Bohr².
    pub hermitian_defect: f64,
    /// Largest `|C(−q) − C(q)*|` over wave vectors given with their partner.
    pub time_reversal_defect: f64,
    /// Largest `|Im Φ|` the transform left, Hartree per Bohr².
    pub imaginary_residual: f64,
    /// The dipole–dipole term of a polar crystal, from the Born charges and
    /// `ε∞` of the zone-centre field response (`plane_wave.dfpt`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dipoles: Option<DfptPhononDipoles>,
    /// The dynamical quadrupoles of the long-range term, when
    /// `cell.phonons.quadrupoles` asked for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadrupoles: Option<DfptPhononQuadrupoles>,
    /// The analytic modes at the zone centre.
    pub gamma: PhononModes,
    /// Frequencies along the path, the dipole–dipole term restored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispersion: Option<PhononDispersion>,
    /// The uniform mesh, from the force constants; absent with
    /// `mesh_omitted`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<PhononMesh>,
    /// Gaussian-broadened density of states from that mesh; absent with
    /// `mesh_omitted` or `dos_omitted`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dos: Option<PhononDos>,
    /// Why the density of states of a computed mesh is not in the document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dos_omitted: Option<String>,
    /// Harmonic thermodynamic functions per primitive cell from that mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermodynamics: Option<PhononThermodynamics>,
    /// Why the mesh, density of states and thermodynamics are absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_omitted: Option<String>,
    /// What a reader must know before using the numbers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// What these results do not contain, verbatim from the methods.
    pub omitted: Vec<String>,
}

/// One wave vector of a DFPT phonon grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfptPhononPoint {
    /// Reduced coordinates of the primitive reciprocal lattice.
    pub q: [f64; 3],
    /// Taken as the conjugate of the matrix at `−q`, not computed.
    pub time_reversed: bool,
    /// Every `k+q` is a point of the ground state's mesh.
    pub commensurate: bool,
    /// Hermiticity defect of the computed columns, Hartree per Bohr².
    pub hermitian_defect: f64,
    /// Acoustic-sum-rule defect at the zone centre; absent elsewhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acoustic_defect: Option<f64>,
    /// Smallest gap between an empty state at `k+q` and an occupied one at
    /// `k`, Hartree.
    pub gap_ha: f64,
    /// Largest Davidson residual of the recomputed occupied states, Hartree.
    pub state_residual_ha: f64,
}

/// The dipole–dipole term of a DFPT phonon interpolation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfptPhononDipoles {
    /// The charges after the neutrality correction, `[κ][γ][α]`.
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// `ε∞`, exactly symmetric.
    pub epsilon_infinity: [[f64; 3]; 3],
    /// Largest `|Σ_κ Z*_κ,αβ|` of the computed charges.
    pub neutrality_defect: f64,
    /// Largest change the neutrality correction made.
    pub neutrality_correction: f64,
    /// The Ewald splitting `Λ` of the sum, Bohr⁻¹.
    pub splitting_per_bohr: f64,
}

/// The dynamical quadrupoles of a DFPT phonon interpolation, from finite
/// differences of finite-`q` charge responses on the same ground state as the
/// Born charges and `ε∞`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfptPhononQuadrupoles {
    /// `Q^γδ_κβ` in elementary charges times Bohr, `[κ][γ][δ][β]` (the
    /// derivative axes before the displacement), symmetric in `γδ`: the
    /// values handed to the long-range term.
    pub tensors: Vec<[[[f64; 3]; 3]; 3]>,
    /// The change the Richardson extrapolation made to each component, in
    /// the layout of `tensors`: an estimate of the step error (it bounds the
    /// leading term removed, not the error left). Absent without the
    /// extrapolation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_errors: Option<Vec<[[[f64; 3]; 3]; 3]>>,
    /// The largest of `step_errors`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest_step_error: Option<f64>,
    /// The step `h`, inverse Bohr.
    pub step_per_bohr: f64,
    /// Whether the values are extrapolated from `h` and `2h`.
    pub richardson: bool,
    /// Finite-`q` wave vectors solved.
    pub wave_vectors: usize,
    /// Self-consistent linear responses solved over them.
    pub responses: usize,
    /// Largest density residual of those responses.
    pub max_density_residual: f64,
    /// Largest difference between a Born charge from the odd part of the
    /// same responses and the zone-centre field response's
    /// (`plane_wave.dfpt`), elementary charges: a check of the two routes.
    pub born_charge_deviation: f64,
    /// Smallest gap between an empty state at `k+q` and an occupied one at
    /// `k` over every wave vector, Hartree.
    pub gap_ha: f64,
    /// Largest Davidson residual of the recomputed states, Hartree.
    pub state_residual_ha: f64,
    /// What the quadrupoles neither contain nor estimate, verbatim from the
    /// method.
    pub omitted: Vec<String>,
}

/// What the space group of a phonon job saved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononSymmetry {
    /// Space-group operations used, identity included.
    pub operations: usize,
    /// Point group of the detected operations.
    pub point_group: String,
    /// Site tolerance of the detection, in Bohr.
    pub detection_tolerance_bohr: f64,
    /// Engine calls the full scheme would make: `6 N_prim`.
    pub full_evaluations: usize,
    /// Engine calls made.
    pub evaluations: usize,
    /// Largest distance, Bohr, by which an operation misses an atom of the
    /// crystal. The structure is not symmetrised.
    pub symmetry_residual_bohr: f64,
    /// For each primitive-cell atom, the representative of its orbit.
    pub representatives: Vec<usize>,
}

/// The modes at Γ approached along one direction, with the non-analytic
/// term of supplied Born charges and dielectric tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononZoneCentre {
    /// The Cartesian unit vector the limit is taken along.
    pub direction: [f64; 3],
    /// The modes with the term: longitudinal and transverse optical modes
    /// split.
    pub modes: PhononModes,
    /// The modes of the force constants alone.
    pub analytic: PhononModes,
    /// Largest `|Σ_κ Z*_κ,αβ|` of the supplied charges, elementary charges.
    pub neutrality_defect: f64,
    /// Largest change the neutrality correction made to a charge element.
    pub neutrality_correction: f64,
    /// `q̂·ε∞·q̂`.
    pub screening: f64,
    /// What these modes do not contain, verbatim from the method.
    pub omitted: Vec<String>,
}

/// What the force constants of a phonon calculation say about themselves.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononForceConstants {
    /// Largest `|Φ_αβ(0κ; lκ′) − Φ_βα(lκ′; 0κ)|` before symmetrisation,
    /// Hartree per Bohr². It diagnoses disagreement and bounds nothing.
    pub index_symmetry_defect: f64,
    /// Largest `|Σ Φ|` over a row after symmetrisation and before any
    /// correction, Hartree per Bohr².
    pub acoustic_sum_defect: f64,
    /// Whether the translation projection was applied.
    pub acoustic_sum_corrected: bool,
    /// Largest change the projection made to any force constant.
    pub acoustic_sum_correction: f64,
    /// Largest `|Σ Φ|` over a row of the force constants used.
    pub acoustic_sum_residual: f64,
    /// Largest component of the force the displaced pairs imply at the
    /// undisplaced structure, Hartree per Bohr.
    pub residual_force: f64,
    /// Half the length of the shortest supercell vector, in Bohr.
    pub inscribed_radius_bohr: f64,
    /// Largest absolute force constant, Hartree per Bohr².
    pub largest: f64,
    /// Largest absolute force constant between atoms at or beyond the
    /// inscribed radius; absent when the supercell holds no such pair.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary: Option<f64>,
    /// Relative size of `boundary` above which the method warns.
    pub boundary_threshold: f64,
}

/// The modes at one wave vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononModes {
    /// Wave vector, reduced coordinates.
    pub q: [f64; 3],
    /// Whether it is commensurate with the supercell: exact, not interpolated.
    pub exact: bool,
    /// `ħω` in Hartree, ascending.
    pub frequencies_ha: Vec<f64>,
    /// The same in cm⁻¹.
    pub wavenumbers_cm1: Vec<f64>,
    /// The same as `ω/2π` in THz.
    pub terahertz: Vec<f64>,
    /// The same in meV.
    pub millielectronvolts: Vec<f64>,
}

/// The uniform mesh of a phonon calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononMesh {
    /// Divisions along the three reciprocal lattice vectors.
    pub divisions: [u32; 3],
    /// Wave vectors sampled.
    pub points: usize,
    /// How many are commensurate with the supercell.
    pub exact_points: usize,
    /// Modes at each point, `3 N_prim`.
    pub modes: usize,
    /// Lowest frequency on the mesh, in Hartree; negative when imaginary.
    pub lowest_ha: f64,
}

/// A Gaussian-broadened phonon density of states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononDos {
    /// Grid of `ħω`, Hartree, uniform and ascending.
    pub energies_ha: Vec<f64>,
    /// States per Hartree per primitive cell at each grid point.
    pub density: Vec<f64>,
    /// Gaussian width, Hartree.
    pub width_ha: f64,
    /// Grid spacing, Hartree.
    pub spacing_ha: f64,
    /// `∫ g dE` by the trapezoid rule; `3 N_prim`.
    pub integral: f64,
    /// The part of that integral at negative energy.
    pub negative_weight: f64,
}

/// Harmonic thermodynamic functions per primitive cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononThermodynamics {
    /// Zero-point energy, Hartree.
    pub zero_point_energy_ha: f64,
    /// One entry per requested temperature.
    pub states: Vec<PhononThermalState>,
    /// Mesh points averaged over.
    pub points: usize,
    /// Modes of the mesh excluded as zero modes.
    pub zero_modes: usize,
    /// Modes of the mesh excluded as imaginary.
    pub imaginary_modes: usize,
    /// The most negative frequency among them, Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowest_imaginary_ha: Option<f64>,
    /// The zero-mode threshold used, cm⁻¹.
    pub zero_wavenumber_cm1: f64,
}

/// The thermodynamic functions at one temperature.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononThermalState {
    /// Temperature, Kelvin.
    pub temperature_k: f64,
    /// Helmholtz free energy, Hartree, zero-point energy included.
    pub free_energy_ha: f64,
    /// Internal energy, Hartree, zero-point energy included.
    pub internal_energy_ha: f64,
    /// Entropy, Hartree per Kelvin.
    pub entropy_ha_per_k: f64,
    /// Heat capacity at constant volume, Hartree per Kelvin.
    pub heat_capacity_ha_per_k: f64,
}

/// Phonon frequencies along a path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononDispersion {
    /// Wave vectors, reduced coordinates.
    pub points: Vec<[f64; 3]>,
    /// Distance along the path to each point, Bohr⁻¹.
    pub distance: Vec<f64>,
    /// Index into `points` of each vertex, with its label.
    pub vertices: Vec<PhononPathVertex>,
    /// `[point][mode]`, `ħω` in Hartree, ascending at each point.
    pub frequencies_ha: Vec<Vec<f64>>,
    /// Whether each point is commensurate with the supercell: exact, not
    /// interpolated.
    pub exact: Vec<bool>,
}

/// One vertex of a dispersion path as sampled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononPathVertex {
    /// Index into the points of the path.
    pub point: usize,
    /// Its label.
    pub label: String,
}

/// Sound velocities along one direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononSound {
    /// Unit Cartesian direction of propagation.
    pub direction: [f64; 3],
    /// The three velocities, ascending, in metres per second.
    pub velocities_m_per_s: [f64; 3],
    /// `|ê · n̂|²` of each: one for a longitudinal wave, zero for a
    /// transverse one.
    pub longitudinal: [f64; 3],
    /// Difference of the two slopes each velocity was extrapolated from, in
    /// metres per second.
    pub slope_change_m_per_s: [f64; 3],
    /// The smaller wave-vector length used, Bohr⁻¹.
    pub wave_vector: f64,
}
