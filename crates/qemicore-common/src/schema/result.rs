//! `CalcResult` — the canonical output type.
//!
//! # The serialized surface is deliberately small
//!
//! Making Qemica compatibility an early deliverable means an
//! external consumer depends on this schema before it has settled. The
//! mitigation is to serialize only what the app already consumes —
//! `total_energy`, `scf_energy`, `homo`, `lumo`, `converged`, `warnings`,
//! `status`, and the error code — under `result/0.x`, which makes **no**
//! compatibility promise until 1.0. Growth is additive from there.
//!
//! The internal types are complete regardless: [`Budget`] is fully populated
//! even though the first consumer ignores it. That is the distinction that lets
//! integration proceed without freezing what is still in design.
//!
//! # Run-varying fields are segregated
//!
//! Timestamps, host, and wall time live under [`RunInfo`] and never inline in
//! the energy block, so a `diff` of two results under the strong determinism
//! tier shows only real numerical differences.

use serde::{Deserialize, Serialize};

use crate::error::{QError, Warning};
use crate::schema::error_term::{Budget, ErrorTerm};
use crate::schema::version::RESULT_SCHEMA;

/// Terminal state of a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// Completed and converged.
    Ok,
    /// Completed with degraded capability; see `warnings`.
    Warn,
    /// Did not produce a usable result; see `error`.
    Fail,
}

/// Everything that varies between runs of identical input.
///
/// Isolated so that `diff` over two result files is a determinism check rather
/// than a wall of timestamp noise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RunInfo {
    /// Short content hash of the job spec, used as the run id.
    pub id: String,
    /// Whether this result came from the store rather than being computed.
    ///
    /// The cache-transparency rule: a hit must be distinguishable from
    /// a fresh run, because "was this recomputed?" is the first question anyone
    /// debugging a campaign asks. Absent when false, so an uncached result's
    /// document is unchanged from before the store existed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cached: bool,
    /// Qemicore version.
    pub version: String,
    /// Native numerical-output convention, independent of the package version.
    /// Absent on older documents; such documents remain readable but must not
    /// be reused by a workflow requiring a newer convention. Not a source,
    /// toolchain or physical-accuracy attestation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerical_convention: Option<String>,
    /// Integral engine actually used, recorded for provenance.
    pub engine: String,
    /// Wall-clock seconds.
    pub wall_seconds: f64,
    /// Determinism tier in force.
    pub determinism: String,
    /// Memory ceiling this run was given, in bytes.
    ///
    /// Provenance, not identity: it is deliberately absent from the content hash
    /// that produces [`RunInfo::id`], because two runs of one job under
    /// different limits are the same calculation. Recorded because a result that
    /// failed with `MEM_EXCEEDED`, or one that nearly did, is impossible to
    /// interpret without knowing the budget it ran under.
    /// Cache reuse additionally requires the same exact ceiling; the run ID
    /// alone is not an execution-profile compatibility certificate.
    #[serde(default)]
    pub memory_limit_bytes: u64,
    /// The caller's stated reason for the job (`task.intent`), carried as
    /// provenance; absent from the identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent: Option<String>,
    /// The experiment the job belongs to (`task.experiment`), likewise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<String>,
    /// Who computed a distributed Fock build (`engine.workers`): provenance
    /// of this invocation like the wall time, absent from the identity and
    /// from the cache audit's comparison — the workers change when the
    /// result arrives, not its bits. Absent on every other run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distributed: Option<super::distributed::DistributedRunInfo>,
    /// The files this invocation wrote beside the result — cubes, molden,
    /// checkpoint, FCIDUMP and the rest — each with where it went.
    ///
    /// Provenance of the invocation, like the wall time: where a file goes is
    /// named on the command line rather than in the hashed document, so this
    /// is absent from the identity and from the cache audit's comparison.
    /// Recorded so a reader finds the files from the result alone instead of
    /// reconstructing each writer's naming rule. Lists only files actually
    /// written: a job that failed after its run id existed writes none, and a
    /// file named on the command line that the job did not produce is not
    /// here. Absent when there are none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<WrittenFile>,
}

/// One file an invocation wrote beside its result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WrittenFile {
    /// What the file holds: `cube`, `molden`, `fchk`, `fcidump`,
    /// `operators`, `model`, `hr_dat` or `cosmo`.
    pub kind: String,
    /// The path written, as the invocation named it: a relative path is
    /// relative to the working directory the engine ran in.
    pub path: String,
    /// For a cube, the `task.cubes` entry it answers as the request spelled
    /// it — `density`, `homo`, `mo:5`, `alpha-lumo` — so a reader pairs file
    /// and field without parsing the file name. Absent for every other kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
}

/// Energy components, in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Energies {
    /// Total energy. `NaN` on a failed run or a supplied-density-only property
    /// job with no energy calculation, represented as JSON `null`.
    #[serde(deserialize_with = "nan_on_null")]
    #[cfg_attr(feature = "json-schema", schemars(schema_with = "nullable_number"))]
    pub total: f64,
    /// Self-consistent-field energy. `NaN` on failure or for point-charge-only jobs,
    /// represented as JSON `null`.
    #[serde(deserialize_with = "nan_on_null")]
    #[cfg_attr(feature = "json-schema", schemars(schema_with = "nullable_number"))]
    pub scf: f64,
    /// Nuclear repulsion. `NaN` on failure or for explicit point-charge-only jobs,
    /// represented as JSON `null`; Ewald point charges are not nuclear charges.
    #[serde(deserialize_with = "nan_on_null")]
    #[cfg_attr(feature = "json-schema", schemars(schema_with = "nullable_number"))]
    pub nuclear: f64,
    /// Correlation energy, when a correlated method ran: `total` less `scf`.
    /// For a multireference job that is the requested method's total energy
    /// less the Hartree–Fock energy of the job's own reference, whatever the
    /// method — so for CASSCF it is the static correlation and orbital
    /// relaxation the active space recovers, not a dynamic-correlation
    /// energy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation: Option<f64>,
}

/// A nuclear gradient, in Hartree per Bohr.
///
/// Additive on [`CalcResult`] and elided when absent, so an energy result
/// serializes byte-for-byte as it did before gradients existed — which is what
/// keeps the external GUI surface unbroken.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GradientBlock {
    /// Complete retained-interaction finite-difference provenance, when used.
    /// Absent on ordinary gradients and older results; not an accuracy bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained: Option<Box<super::interaction_nuclear::Journal>>,
    /// One `(dx, dy, dz)` triple per atom, in input order.
    pub components: Vec<[f64; 3]>,
    /// How the derivative was taken: `analytic` or `finite-difference`.
    ///
    /// Not decoration. The two differ in accuracy and in cost by a factor of
    /// `6N`, and a caller comparing gradients across jobs needs to know which
    /// they are holding — an analytic gradient is exact for the energy it
    /// differentiates, a finite-difference one carries an `O(h²)` truncation.
    pub method: String,
    /// Displacement used, in Bohr. Absent for an analytic gradient.
    ///
    /// Recorded because it sets the accuracy: a central difference truncates at
    /// `O(h²)`, so a finite-difference gradient without its step is a number
    /// nobody can put an error bar on. An analytic gradient has no step, and
    /// reporting one would imply a truncation error that does not exist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    /// Largest absolute component — the usual geometry-optimization criterion.
    pub max_component: f64,
    /// Sum over atoms, which is zero for an exact gradient.
    ///
    /// Translational invariance: displacing every nucleus equally cannot change
    /// the energy, so the components must sum to zero. Reported rather than
    /// asserted, because how far it misses is the honest measure of the finite
    /// difference's own noise on this system — and it costs nothing, since the
    /// numbers are already in hand.
    pub net: [f64; 3],
    /// For a job embedded in external charges, `dE/dR` with respect to each
    /// charge's position, Hartree per Bohr, in the order given. Absent for
    /// every other gradient.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charges: Option<Vec<[f64; 3]>>,
    /// The learned part of the gradient when a learned Δ-rung was used
    /// (`task.learned`): already added to `components`, and recorded here
    /// with its own interval. Absent for every other gradient.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learned: Option<LearnedForceInfo>,
}

/// The nuclear gradient of a learned Δ-rung's correction at the geometry a
/// gradient block reports, and the interval measured for it.
///
/// The total gradient is the low level's plus this one. Its interval is a
/// force record, never an energy term: the rung's energy interval bounds the
/// value of the correction, not its slope, and is not transferred to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LearnedForceInfo {
    /// Content hash of the model.
    pub model_hash: String,
    /// `∂Δ/∂R`, Hartree per Bohr, one `(dx, dy, dz)` triple per atom in input
    /// order: what was added to the low level's gradient.
    pub components: Vec<[f64; 3]>,
    /// The interval on it.
    pub interval: LearnedForceInterval,
}

/// The interval on a learned gradient.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LearnedForceInterval {
    /// A ball about the learned gradient, split-conformal on held-out
    /// gradients: the Euclidean norm of the whole gradient error lies within
    /// `radius` with marginal probability `coverage` for a configuration
    /// exchangeable with the held-out records.
    Calibrated {
        /// Radius, Hartree per Bohr, over all Cartesian components.
        radius: f64,
        /// Nominal marginal coverage.
        coverage: f64,
        /// Held-out configurations it was measured on.
        held_out: usize,
    },
    /// No interval was measured, and why.
    Uncalibrated {
        /// The reason.
        reason: String,
    },
}

/// The two exchangeability tests of a learned Δ-rung at the query
/// (`qemicore_uq::learned::exchange`): conformal p-values of the query among
/// the held-out records, each with the level at or below which it declares
/// the query not exchangeable with them. Passing is not shown
/// exchangeability; it is a query the tests could not tell apart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LearnedExchangeability {
    /// The envelope statistic's conformal p-value among the held-out values.
    pub envelope_p_value: f64,
    /// The envelope drops the query exactly when its p-value is at most this.
    pub envelope_level: f64,
    /// The full-conformal nearest-held-out-neighbour p-value, when the rung
    /// stores its held-out descriptors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptor_p_value: Option<f64>,
    /// The level of that test.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptor_level: Option<f64>,
    /// Distance from the query to the nearest held-out descriptor, in
    /// descriptor units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_distance: Option<f64>,
    /// Neither test rejects.
    pub exchangeable: bool,
}

/// The outcome of a geometry optimization.
///
/// The **geometry is the deliverable**. An optimization that reported only an
/// energy and a cycle count would answer none of the questions it was run to
/// answer, and the caller cannot recover the structure from the input — that is
/// the whole point of having run it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct OptimizationBlock {
    /// Complete retained-interaction Cartesian trajectory and final bindings.
    /// Absent for ordinary/legacy optimization results; not an accuracy certificate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained: Option<Box<super::interaction_optimization::Journal>>,
    /// Present only for the opt-in native internal-coordinate driver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub internal: Option<InternalOptimizationInfo>,
    /// What was searched for: `minimum` or `saddle`.
    ///
    /// Not decoration. The two searches report the same fields and converge on
    /// the same criteria, and a reader with only the coordinates cannot tell
    /// which they are holding — a transition state reported as an optimized
    /// structure is a plausible wrong answer of exactly the kind this codebase
    /// is arranged against.
    pub sought: String,
    /// Whether every convergence criterion was met.
    ///
    /// Present even though a non-converged optimization fails the job, because
    /// a result is also written for the failure and a reader should not have to
    /// parse an error string to learn this.
    pub converged: bool,
    /// The coordinates held, each with its target and its value at the end,
    /// when the job asked for any. A held coordinate's own force is not part
    /// of the convergence test, so a reader needs this to know which forces
    /// were left out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<ConstraintInfo>,
    /// The character of the converged structure from a computed Hessian,
    /// when `engine.opt.verify` asked for it. A converged optimization has
    /// small forces at a minimum, a transition state and a higher saddle
    /// alike; this is the only thing on the result that tells them apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<VerificationInfo>,
    /// Cycles taken.
    pub cycles: usize,
    /// Element symbols, in input order.
    ///
    /// Carried so the block stands alone. A geometry without its elements is
    /// nine numbers, and the consumer that most wants this — a structure viewer
    /// or the next job in a campaign — should not have to re-read the input
    /// document to interpret the answer.
    pub symbols: Vec<String>,
    /// Optimized coordinates in Bohr, in input order.
    ///
    /// Bohr, not Angstrom, and deliberately unlike [`crate::schema::job`]'s
    /// input geometry which is Angstrom. Every number this engine *computes* is
    /// in atomic units; the Angstrom on the way in is a concession to how
    /// structures are written, and silently changing units on the way out would
    /// make a round-trip through this field wrong by 1.89 with no symptom
    /// except a chemistry that looks slightly compressed.
    pub geometry: Vec<[f64; 3]>,
    /// Largest projected gradient component at the final geometry.
    pub max_force: f64,
    /// Root-mean-square projected gradient at the final geometry.
    pub rms_force: f64,
    /// Largest displacement of the last accepted step, Bohr.
    pub max_displacement: f64,
    /// Root-mean-square displacement of the last accepted step, Bohr.
    pub rms_displacement: f64,
    /// Energy change over the last cycle, Hartree.
    pub energy_change: f64,
    /// Energy at the starting geometry, Hartree.
    ///
    /// Reported because the pair (start, end) is the answer to "was this
    /// structure worth optimizing?", and the starting energy is otherwise lost:
    /// [`CalcResult::energy`] carries the final one.
    /// Retained trajectories use the actual first constraint-adjusted evaluation;
    /// their provenance also records the originally requested starting geometry.
    pub initial_energy: f64,
    /// The path the optimizer walked: the starting structure (index zero, after
    /// any held coordinate was enforced) and the structure every accepted cycle
    /// reached, `cycles + 1` points, the last of them `geometry` above.
    ///
    /// The structures a viewer animates and the energies a convergence plot
    /// draws, which the final geometry and the cycle count cannot supply and the
    /// progress stream — ephemeral by contract — must not be asked to. Rejected
    /// trial steps are not points: they were never part of the walk. Absent in
    /// older results and from the internal-coordinate driver, which retains
    /// only its final structure; not an empty computed path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<Vec<OptimizationPoint>>,
}

/// One structure on an optimization's path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct OptimizationPoint {
    /// Coordinates in Bohr, in input order, like the block's `geometry`.
    pub geometry: Vec<[f64; 3]>,
    /// Total energy there, Hartree.
    pub energy: f64,
    /// Largest projected gradient component there, Hartree/Bohr. Absent at the
    /// starting point, where the optimizer has projected no step yet and so
    /// measured no force in the frame the cycles report; not a zero force.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_force: Option<f64>,
    /// Root-mean-square projected gradient there, Hartree/Bohr; absent at the
    /// starting point for the same reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_force: Option<f64>,
}

/// Provenance of an internal-coordinate minimization, with optional chart resets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InternalOptimizationInfo {
    /// Versioned numerical algorithm, not a Cartesian fallback.
    pub algorithm: String,
    /// Canonical undirected graph, 1-based in input atom order.
    pub bonds: Vec<[u32; 2]>,
    /// Numerical fragment completion, separate from input bonds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragment_completion: Option<FragmentCompletionInfo>,
    /// Initial fixed frames and their physical/gauge dimensions, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_bends: Option<LinearBendOptimizationInfo>,
    /// Analytic held-coordinate treatment, absent on unconstrained jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraints: Option<InternalConstraintInfo>,
    /// Explicit chart replacements; absent for the legacy fixed-chart driver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_resets: Option<ChartResetInfo>,
    /// Final generated primitive count, including any orientation coordinates.
    pub primitives: usize,
    /// Final independent chart count, including orientation gauge rows.
    pub rank: usize,
    /// Energy/gradient calls, including rejected energy trials.
    pub evaluations: usize,
    /// Nonlinear fitting corrections in accepted steps only.
    pub accepted_corrections: usize,
}

/// Deterministic periodic frame selection with fixed original graph/fragment links.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ChartResetInfo {
    /// Versioned graph/frame reselection policy.
    pub algorithm: String,
    /// Accepted-cycle interval, not electronic evaluations.
    pub interval: u32,
    /// Raw initial chart rank, including orientation gauge.
    pub initial_rank: usize,
    /// Initial primitive count; the parent block describes the final chart.
    pub initial_primitives: usize,
    /// Evaluated geometries at which replacements occurred, in chronological order.
    pub records: Vec<ChartResetRecord>,
    /// Full final primitive definitions, selected at the last reset (or start).
    pub final_coordinates: Vec<InternalPrimitiveInfo>,
}

/// One chart-selection checkpoint. Geometry is atom-major Bohr in input order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ChartResetRecord {
    /// Accepted cycles completed before selection.
    pub after_cycle: usize,
    /// Source raw rank.
    pub from_rank: usize,
    /// Target raw rank.
    pub to_rank: usize,
    /// Source primitive count.
    pub from_primitives: usize,
    /// Target primitive count.
    pub to_primitives: usize,
    /// Evaluated geometry used by deterministic selection, not an energy sample.
    pub geometry: Vec<[f64; 3]>,
}

/// Held-coordinate provenance for the fixed-chart optimizer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InternalConstraintInfo {
    /// Versioned analytic tangent and coupled nonlinear fitting policy.
    pub algorithm: String,
    /// Independent held coordinates; raw chart rank is not reduced by this.
    pub rank: usize,
    /// Corrections before the first energy evaluation, not optimization cycles.
    pub initial_corrections: usize,
}

/// Numerical coordinate links, fixed at the start and not chemical bond orders.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentCompletionInfo {
    /// Versioned candidate selection and rank-completion policy.
    pub algorithm: String,
    /// Components of the original graph, including isolated atoms; 1-based.
    pub fragments: Vec<Vec<u32>>,
    /// Additional undirected coordinate links; 1-based, sorted endpoints.
    pub links: Vec<[u32; 2]>,
}

/// Initial primitive list. Optional resets separately record reselection points;
/// neither fixed nor reset jobs reselect frames merely to report final geometry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct LinearBendOptimizationInfo {
    /// Versioned initial-frame selection policy.
    pub algorithm: String,
    /// Full canonical initial primitive list, including scalar and orientation rows.
    pub coordinates: Vec<InternalPrimitiveInfo>,
    /// Physical Cartesian dimension at the input geometry.
    pub initial_non_rigid: usize,
    /// Physical Cartesian dimension at the returned geometry.
    pub final_non_rigid: usize,
    /// Raw rank in excess of physical dimensions at the input geometry.
    pub initial_rotational_gauge: usize,
    /// Raw rank in excess of physical dimensions at the returned geometry.
    pub final_rotational_gauge: usize,
}

/// Atoms are 1-based; Cartesian axes and bend components remain 0-based.
/// Direction rows fix orientation and do not assign chemical bonds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InternalPrimitiveInfo {
    /// Bond stretch in Bohr.
    Bond {
        /// Endpoints.
        atoms: [u32; 2],
    },
    /// Scalar angle in radians.
    Angle {
        /// Endpoint, central vertex, endpoint.
        atoms: [u32; 3],
    },
    /// Scalar torsion in radians.
    Dihedral {
        /// Ordered torsion atoms.
        atoms: [u32; 4],
    },
    /// Dimensionless transverse bend with an atom-defined reference.
    ReferencedBend {
        /// Bend triple (vertex second), followed by the reference atom.
        atoms: [u32; 4],
        /// Transverse component, 0 or 1.
        component: u8,
    },
    /// Dimensionless transverse bend with a fixed laboratory reference.
    AxialBend {
        /// Bend triple with the vertex second.
        atoms: [u32; 3],
        /// Reference Cartesian axis: x=0, y=1, z=2.
        axis: u8,
        /// Transverse component, 0 or 1.
        component: u8,
    },
    /// Dimensionless unit-chord orientation component.
    Direction {
        /// Directed chord endpoints.
        atoms: [u32; 2],
        /// Cartesian component: x=0, y=1, z=2.
        axis: u8,
    },
}

/// What a computed Hessian says about a converged structure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VerificationInfo {
    /// Imaginary modes found, rigid-body modes removed.
    pub imaginary: usize,
    /// Imaginary modes the search sought: zero for a minimum, one for a
    /// saddle. A mismatch is reported as a character warning by the caller.
    pub expected: usize,
    /// The three lowest wavenumbers, in cm⁻¹, imaginary ones negative; what
    /// a reader looks at first when the count is wrong.
    pub lowest_wavenumbers: Vec<f64>,
    /// Displacement of the finite-difference Hessian, in Bohr.
    pub step: f64,
    /// The lowest-modes iteration that replaced the full Hessian, when
    /// `engine.hessian.lowest_modes` asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowest_modes: Option<super::hessian::LowestModesBlock>,
}

/// One coordinate held through an optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ConstraintInfo {
    /// `bond`, `angle` or `dihedral`.
    pub kind: String,
    /// The atoms, 1-based in input order.
    pub atoms: Vec<u32>,
    /// The value held: Ångström for a bond, degrees otherwise.
    pub target: f64,
    /// The value at the optimized geometry, in the same unit; equal to the
    /// target to the enforcement tolerance.
    pub value: f64,
}

/// Harmonic vibrational analysis.
///
/// Curvature classification must be combined with stationarity and numerical
/// convergence: neither small forces nor zero imaginary modes alone certify a
/// minimum. Modified 2026-09-28: additive retained provenance and scoped claims.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FrequencyBlock {
    /// What the opt-in Hessian controls did, when `engine.hessian` is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian: Option<Box<super::hessian::HessianReport>>,
    /// Native retained-interaction Hessian provenance. Absent in legacy results.
    /// Binding hashes do not authenticate imported cache data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained: Option<Box<super::interaction_frequency::Journal>>,
    /// Opt-in static harmonic Raman data; absent in older and ordinary jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raman: Option<RamanBlock>,
    /// Opt-in harmonic IR data; absent in older results and ordinary jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infrared: Option<InfraredBlock>,
    /// Native analytic dipole-response IR. Separate from the legacy displacement
    /// block so no fictitious step or change to its serialized shape is needed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infrared_analytic: Option<AnalyticInfraredBlock>,
    /// Harmonic wavenumbers in cm⁻¹, ascending, rigid-body modes removed.
    ///
    /// An imaginary frequency is a **negative** number here, following the
    /// convention every code prints. A consumer that takes the absolute value
    /// of this list turns every transition state into a minimum.
    pub wavenumbers: Vec<f64>,
    /// Mode vectors and their reference geometry, in wavenumber order.
    /// Absent in older result documents and cache entries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_modes: Option<NormalModesBlock>,
    /// Number of imaginary non-rigid modes. At a stationary point with resolved
    /// nonzero curvatures, zero is consistent with a local minimum, one with a
    /// first-order saddle. This count alone does not establish stationarity.
    pub imaginary: usize,
    /// Zero-point vibrational energy, in Hartree, over the real modes only.
    pub zero_point_energy: f64,
    /// Displacement used for the finite-difference Hessian, in Bohr.
    pub step: f64,
    /// Largest `|H_ij − H_ji|` before the Hessian was symmetrized.
    ///
    /// A consistency diagnostic, not a total numerical-error bound: symmetric
    /// truncation or electronic errors can leave this residual zero.
    pub asymmetry: f64,
    /// Largest deviation from translational invariance in the Hessian.
    pub translational_residual: f64,
    /// The rigid-body eigenvalues as wavenumbers, which should be zero.
    ///
    /// The third free diagnostic, and the one that fails first if the geometry
    /// is not a stationary point: a rotation of a structure under strain does
    /// change its energy, so a large value here usually means the frequencies
    /// were taken somewhere the optimizer had not finished.
    pub rigid: Vec<f64>,
}

/// Harmonic electric-dipole absorption strengths, in normal-mode order.
/// No broadening, anharmonic correction, Raman activity or error bar is implied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InfraredBlock {
    /// Central-difference displacement along a Euclidean-unit mode, in bohr
    /// (on def2 ECP frequency jobs, along each Cartesian coordinate: the
    /// Hessian's own step).
    pub step_bohr: f64,
    /// Actual number of additional dipole evaluations: two per positive mode
    /// (on def2 ECP frequency jobs, two per Cartesian coordinate, on the
    /// Hessian's own displaced references, with no additional SCF).
    pub dipole_evaluations: usize,
    /// Fixed origin used for all displaced dipoles, in the input frame (bohr).
    pub origin_bohr: [f64; 3],
    /// d(mu)/dQ in e/sqrt(m_e), with Q in bohr*sqrt(m_e).
    /// Null for imaginary/zero modes, which are not absorption bands.
    pub dipole_derivatives_au: Vec<Option<[f64; 3]>>,
    /// Integrated harmonic intensities in km/mol; null for nonpositive modes.
    pub intensities_km_mol: Vec<Option<f64>>,
}

/// One positive mode's fixed-origin native nuclear response, before mass scaling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct InfraredModeResponseBlock {
    /// d(mu)/ds in e along the reported Euclidean-unit mode.
    pub dipole_derivative_au: [f64; 3],
    /// Total stationary energy derivative, in Ha/Bohr, along that direction.
    pub energy_derivative: f64,
    /// CPHF iterations for this direction.
    pub iterations: usize,
    /// HF CG recurrence residual or KS true relative GMRES residual.
    pub relative_residual: f64,
}

/// Native analytic dipole-response harmonic IR, without nuclear dipole differences.
/// Frequencies/modes still use the job's numerical Hessian. No global electronic
/// stability, root continuity, analytic Hessian or calibrated uncertainty claim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnalyticInfraredBlock {
    /// Algorithm/cache freshness identity.
    pub algorithm: String,
    /// Explicit electronic reference, RHF, UHF, ROHF, RKS or UKS.
    pub reference: String,
    /// Actual KS functional/grid convention; absent for HF and older records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kohn_sham: Option<KohnShamInfraredBlock>,
    /// ROHF effective-Fock convention (roothaan); absent for RHF/UHF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_convention: Option<String>,
    /// Native orbital basis used by the unscreened response reference.
    pub basis: String,
    /// Value/derivative ERI screening threshold, exactly zero for this route.
    pub screening_threshold: f64,
    /// Convergence of the separately converged unscreened response reference.
    pub reference_convergence: f64,
    /// SCF iteration ceiling for the response reference.
    pub reference_max_iterations: u32,
    /// Overlap eigenvalue cutoff of the response reference; rank projection is refused.
    pub reference_linear_dependency_threshold: f64,
    /// Actual SCF iterations; absent when there are no positive modes.
    pub reference_iterations: Option<u32>,
    /// Unscreened reference total energy (Ha); absent with no positive modes.
    pub reference_energy_hartree: Option<f64>,
    /// Maximum absolute AO spin-density difference from the primary UHF/ROHF/KS state.
    /// Absent for RHF or when no positive mode requires a response reference.
    /// A consistency diagnostic, not a root-continuity or accuracy certificate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_density_max_difference: Option<f64>,
    /// Absolute primary/unscreened UHF/ROHF/KS energy difference in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_energy_difference_hartree: Option<f64>,
    /// Additional SCFs: one reused reference, or zero with no positive modes.
    pub scf_evaluations: usize,
    /// Actual number of nuclear response solves, one per positive mode.
    pub response_evaluations: usize,
    /// HF CG recurrence or KS true relative GMRES residual tolerance.
    pub response_tolerance: f64,
    /// One common fixed origin, in input-frame Bohr, including for ions.
    pub origin_bohr: [f64; 3],
    /// Signed d(mu)/dQ in e/sqrt(m_e), with Q in Bohr*sqrt(m_e).
    pub dipole_derivatives_au: Vec<Option<[f64; 3]>>,
    /// Harmonic integrated absorption in km/mol; null for nonpositive modes.
    pub intensities_km_mol: Vec<Option<f64>>,
    /// Raw responses/diagnostics in full normal-mode order; null for nonpositive modes.
    pub modes: Vec<Option<InfraredModeResponseBlock>>,
}

/// Nuclear KS response convention, distinct from a static field-response record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct KohnShamInfraredBlock {
    /// Selected named functional or custom mixture label (not its full identity).
    /// The canonical job/run identity also includes all mixture coefficients.
    pub functional: String,
    /// Fixed exact-exchange fraction used by reference and response.
    pub exact_exchange: f64,
    /// Canonical radial/angular/pruning settings, shared with the primary SCF.
    pub grid: super::job::GridSpec,
    /// Actual points retained at this geometry, absent when no reference is needed.
    pub grid_points: Option<usize>,
    /// Explicit solver diagnostic convention; not an accuracy bound.
    pub residual_convention: String,
}

/// Static, off-resonance harmonic Raman activities, not laser-dependent
/// scattering intensities unless the separate `intensity` block is requested.
/// Arrays follow the containing frequency block's wavenumbers and modes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RamanBlock {
    /// Opt-in absolute cross sections; absent for activity-only and old results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<super::raman::RamanIntensityBlock>,
    /// Native electronic response used at each displaced geometry.
    pub response: String,
    /// Finite-field strength in E_h/(e*a0), absent for the static CPHF route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_au: Option<f64>,
    /// Additional SCFs: six per finite-field polarizability, one per CPKS/open-shell CPHF
    /// polarizability; absent in legacy RHF CPHF/older results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scf_evaluations: Option<usize>,
    /// Raw CPKS tensors and true residuals, positive-mode order, +step then
    /// -step for each mode. Empty when no positive modes exist; absent for
    /// HF, finite-field and older results. Mode derivatives use symmetrized
    /// tensors; raw screened-XC asymmetry is retained, not hidden as solver noise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kohn_sham: Option<Vec<KohnShamResponseBlock>>,
    /// Native UHF/ROHF CPHF diagnostics in positive-mode order, +step then
    /// -step. Absent for legacy RHF, DFT, finite-field and older results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hartree_fock: Option<Vec<HartreeFockResponseBlock>>,
    /// Central displacement in bohr along a Euclidean-unit mode.
    pub step_bohr: f64,
    /// Two additional polarizabilities per positive mode. Each needs either one
    /// SCF plus three-direction CPHF, or six finite-field SCFs.
    pub polarizability_evaluations: usize,
    /// Largest raw alpha asymmetry over displaced responses, in a0^3.
    /// A diagnostic of the electronic solve, not an activity error bound.
    pub max_response_asymmetry_au: f64,
    /// d(alpha)/dQ in a0^2/sqrt(m_e), with Q in bohr*sqrt(m_e).
    /// Null for nonpositive modes; tensors use the input Cartesian frame.
    pub polarizability_derivatives_au: Vec<Option<[[f64; 3]; 3]>>,
    /// 45*mean² + 7*anisotropy², in Angstrom^4/u. Null for nonpositive modes.
    pub activities_angstrom4_u: Vec<Option<f64>>,
    /// Perpendicular/parallel ratio for linearly polarized incident light,
    /// 3*anisotropy²/(45*mean²+4*anisotropy²), in [0, 3/4].
    /// Null for a zero-activity mode (undefined 0/0), or a nonpositive mode.
    pub depolarization_ratios: Vec<Option<f64>>,
}

/// Cartesian harmonic displacement patterns, sufficient to animate the modes
/// without reopening the request. Actual analysis masses are retained; no
/// spectral intensity or thermal amplitude is implied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NormalModesBlock {
    /// Element symbols in input atom order.
    pub symbols: Vec<String>,
    /// Reference positions in bohr, input atom order and orientation.
    pub geometry_bohr: Vec<[f64; 3]>,
    /// Actual tabulated or explicit nuclear masses, in unified atomic mass units.
    pub masses_u: Vec<f64>,
    /// One displacement pattern per entry of `freq.wavenumbers`, including
    /// imaginary modes and excluding rigid-body modes.
    pub modes: Vec<NormalModeBlock>,
}

/// Euclidean-unit Cartesian direction and its effective mass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NormalModeBlock {
    /// Dimensionless `[atom][xyz]` pattern with sum of squares one. Multiplying
    /// by an amplitude in bohr gives a displacement, not a thermal amplitude.
    /// Largest-magnitude component positive; earliest flattened index wins ties.
    /// Individual vectors in a degenerate subspace are not uniquely comparable
    /// across geometry/frame changes; compare the subspace instead.
    pub displacements: Vec<[f64; 3]>,
    /// `Σ_atom,axis mass_u[atom] * displacement²`. This normal-coordinate mass
    /// is not necessarily the usual diatomic bond-coordinate reduced mass.
    pub reduced_mass_u: f64,
}

/// A thermochemical correction in the rigid-rotor / harmonic-oscillator
/// approximation.
///
/// Every energy here is a **correction** to be added to the electronic energy,
/// not a total. Keeping them apart is what lets a caller recompute at another
/// temperature without redoing the chemistry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ThermoBlock {
    /// The enthalpy model, when not harmonic (`engine.thermo.enthalpy`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enthalpy_model: Option<String>,
    /// The automatic torsion plan, when `engine.thermo.torsions` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub torsions: Option<Box<super::thermo_extended::TorsionPlanBlock>>,
    /// Garza's solvation entropy, when `engine.thermo.solvation` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation: Option<Box<super::thermo_extended::SolvationEntropyBlock>>,
    /// The tabulated scale factor, when `engine.thermo.scale_table` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_table: Option<Box<super::thermo_extended::ScaleTableBlock>>,
    /// Frequency error bars propagated to ZPE, H, S and G, when
    /// `engine.hessian.uncertainty` asked for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Box<super::hessian::ThermoUncertaintyBlock>>,
    /// Fresh scan-derived torsional corrections, separate from supplied models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotor_scans: Option<super::rotor::scan::RotorScanBlock>,
    /// Explicit torsional records. When present, U/H/G/S include them, while
    /// zero_point_energy and entropy_vibrational describe only remaining modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotors: Option<super::rotor::RotorBlock>,
    /// Optional named-isotope source records. Absent in legacy and numerical-only
    /// jobs; actual mass arrays remain available in this block and normal modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isotopes: Option<super::isotope::IsotopeMassBlock>,
    /// Explicit masses used for frequencies, inertia and translation, in u.
    /// Absent means tabulated masses (including older results).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub masses_u: Option<Vec<f64>>,
    /// Non-unit frequency multiplier applied to vibrational thermochemistry.
    /// Absent means unscaled (including older results). Raw frequency results
    /// and their ZPE remain unscaled; this block's ZPE uses the multiplier
    /// unless `zpe_scale` overrides it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_scale: Option<f64>,
    /// Independent thermochemical ZPE scale, applied to raw positive modes.
    /// Absent inherits `frequency_scale` (or one), including older results.
    /// Only overrides differing from the thermal scale are serialized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zpe_scale: Option<f64>,
    /// Independent frequency scale for thermal vibrational energy above ZPE.
    /// Applied to raw modes; absent inherits `frequency_scale` (or one).
    /// Only overrides differing from the inherited scale are serialized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal_scale: Option<f64>,
    /// Independent frequency scale for vibrational entropy, quasi-RRHO damping
    /// and soft-mode diagnostics. Absent inherits `frequency_scale` (or one).
    /// Only overrides differing from the inherited scale are serialized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_scale: Option<f64>,
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// Pressure, Pascals. One bar by default — see the note in the job schema
    /// on why that differs from several other programs by `0.109 J/(mol·K)`.
    pub pressure: f64,
    /// `monatomic`, `linear` or `nonlinear`.
    pub shape: String,
    /// Rotational symmetry number used. Absent for a single atom, which has no
    /// rotational degrees of freedom for one to divide.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry_number: Option<u32>,
    /// Entropy model the vibrational term was computed under: `harmonic` or
    /// `quasi-rrho`.
    pub entropy_model: String,
    /// Zero-point vibrational energy, Hartree.
    pub zero_point_energy: f64,
    /// `U − E_elec`, Hartree, including the zero-point energy.
    pub thermal_energy: f64,
    /// `H − E_elec`, Hartree.
    pub enthalpy: f64,
    /// `G − E_elec`, Hartree. The number a reaction free energy is built from.
    pub gibbs: f64,
    /// Total entropy, Hartree per Kelvin.
    pub entropy: f64,
    /// Translational entropy, Hartree per Kelvin.
    pub entropy_translational: f64,
    /// Rotational entropy, Hartree per Kelvin.
    pub entropy_rotational: f64,
    /// Vibrational entropy, Hartree per Kelvin.
    ///
    /// Reported apart because it is the term that misbehaves: the harmonic
    /// entropy of a mode diverges as its frequency goes to zero, so seeing this
    /// dominate is the signal that a soft mode has taken over the free energy.
    pub entropy_vibrational: f64,
    /// Electronic entropy, `k ln g`, Hartree per Kelvin.
    pub entropy_electronic: f64,
    /// Modes below 100 cm⁻¹ after any thermochemical scaling, in cm⁻¹, whose harmonic entropy is not
    /// trustworthy. Empty for most molecules.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub low_frequencies: Vec<f64>,
}

/// One image of a relaxed elastic band.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BandImage {
    /// Coordinates in Bohr, in input order.
    pub geometry: Vec<[f64; 3]>,
    /// Energy there, Hartree.
    pub energy: f64,
    /// `E(here) − E(reactant)`, Hartree: the profile a chemist reads.
    pub relative_energy: f64,
    /// Largest perpendicular force component, Hartree per Bohr.
    pub max_force: f64,
}

/// The default interpolation, for documents written before the field.
fn linear() -> String {
    "linear".to_owned()
}

/// A relaxed elastic band between two minima.
///
/// The barrier here is an **estimate**. The highest image sits at the saddle
/// only when a climbing image converged there, and then only to the band's own
/// tolerance — which is deliberately loose, because this exists to produce a
/// guess that `task.prop = "saddle"` will refine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NebBlock {
    /// Optional sampling-refinement outcome, separate from force convergence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive: Option<NebAdaptation>,
    /// Optional native endpoint optimizations, before product alignment. A band
    /// can converge even when an endpoint exhausted its separate cycle budget;
    /// inspect each endpoint's convergence flag and warnings. Absent in old files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_opt: Option<NebEndpointOptimizations>,
    /// How the initial path was drawn: `linear` or `idpp`.
    #[serde(default = "linear")]
    pub interpolation: String,
    /// Element symbols, in input order, shared by every image.
    pub symbols: Vec<String>,
    /// Every image, endpoints included, from reactant to product.
    pub images: Vec<BandImage>,
    /// Index of the highest-energy image: the transition-state guess.
    pub highest: usize,
    /// Index of the climbing image, when one was engaged.
    ///
    /// Absent means the band only *brackets* the saddle, so the barrier is a
    /// lower bound rather than an estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub climbing: Option<usize>,
    /// `E(highest) − E(reactant)`, Hartree.
    pub barrier: f64,
    /// `E(product) − E(reactant)`, Hartree: the reaction energy.
    pub reaction_energy: f64,
    /// Whether every interior image met the force criterion.
    pub converged: bool,
    /// Iterations taken.
    pub iterations: usize,
}

/// NEB sampling diagnostics. Satisfied energy gaps or spacing do not certify the
/// reaction path, endpoint basins or an energy error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NebAdaptation {
    /// Requested pruning policy and actual removals; absent for insertion-only
    /// and legacy results. Minimum count is a floor, not a target image count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prune: Option<NebPruning>,
    /// Requested absolute adjacent-image energy gap, Hartree; absent for legacy
    /// results and geometric-only insertion. This is not an energy error target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_energy_gap: Option<f64>,
    /// Largest final evaluated absolute adjacent-image energy difference, Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest_energy_gap: Option<f64>,
    /// Energy-gap satisfaction, independent of force/geometric convergence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_gap_satisfied: Option<bool>,
    /// Initial number of interior images.
    pub initial_images: usize,
    /// Maximum permitted interior images.
    pub max_images: usize,
    /// Requested adjacent-image distance limit in full 3N Cartesians, Bohr.
    pub max_spacing: f64,
    /// Number of inserted midpoints.
    pub insertions: usize,
    /// Largest distance in the final evaluated band, Bohr.
    pub largest_spacing: f64,
    /// Whether the final geometry meets the requested spacing, independent of forces.
    pub spacing_satisfied: bool,
}

/// Conservative NEB pruning settings and outcome, independent of convergence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NebPruning {
    /// Minimum permitted interior count.
    pub min_images: usize,
    /// Maximum adjacent distances for removal eligibility, Bohr.
    pub min_spacing: f64,
    /// Actual interior images removed. Endpoints are never removed.
    pub removals: usize,
}

/// Endpoint preparation retained independently of the aligned band images.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NebEndpointOptimizations {
    /// Shared native RFO controls, including optional endpoint verification.
    pub settings: IrcRefinementSettings,
    /// Reactant optimization in its original input frame.
    pub reactant: NebOptimizedEndpoint,
    /// Product optimization in its original input frame, before superposition.
    pub product: NebOptimizedEndpoint,
}

/// One NEB endpoint's native optimization, with optional local Hessian character.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NebOptimizedEndpoint {
    /// Actual additional verification callbacks. Absent when not requested;
    /// zero when skipped because the optimizer did not converge. Not RFO work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_evaluations: Option<usize>,
    /// Supplied Cartesian geometry, Bohr, in input atom order.
    pub initial_geometry: Vec<[f64; 3]>,
    /// Final energy, Hartree. The initial energy is in `optimization`.
    pub energy: f64,
    /// Final unprojected Cartesian energy gradient, Hartree/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// RFO energy/gradient callbacks, including rejected trials, not verification.
    pub evaluations: usize,
    /// Final geometry, convergence criteria and accepted-cycle count.
    pub optimization: OptimizationBlock,
}

/// An evaluated reaction-path point, in the endpoint's element/atom order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IrcPoint {
    /// Cartesian energy gradient `dE/dx`, Hartree/Bohr, in input atom order
    /// with x/y/z components. Not force, mass-weighted or rigid-projected.
    /// Present at every newly evaluated point, including saddle and endpoint;
    /// absent in older results, not a zero gradient.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient: Option<Vec<[f64; 3]>>,
    /// Actual Cartesian Hessian at this point, Hartree/Bohr², as rows.
    /// Both axes use `3 * atom + axis` in input order. Not mass-weighted or
    /// rigid-projected. Present only for opt-in saddle/refresh samples;
    /// completion can also fill Bofill-only points and endpoints. Absent when
    /// uncomputed/unretained or in older results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian: Option<Vec<Vec<f64>>>,
    /// Cartesian coordinates, Bohr.
    pub geometry: Vec<[f64; 3]>,
    /// Total energy, Hartree.
    pub energy: f64,
    /// Accumulated outward mass-weighted step length, `√mₑ·a₀`.
    pub arclength: f64,
    /// Norm of the rigid-projected mass-weighted gradient, `Eh/(√mₑ·a₀)`.
    pub gradient_norm: f64,
}

/// One end of a reaction path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IrcEndpoint {
    /// Separate optional RFO refinement; never replaces this path endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refinement: Option<IrcRefinement>,
    /// Extra Hessians built after propagation to fill missing samples. Present
    /// when completion was requested; excludes saddle and in-path recomputations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_completions: Option<usize>,
    /// Fresh Hessians after leaving the saddle; present when recomputation was
    /// requested, including zero when no refresh was needed. Absent in old results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_recomputations: Option<usize>,
    /// Gradients spent on corrector iterations, beyond the one per step; their
    /// geometries are not trajectory points. Present when the corrector ran,
    /// including zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrector_evaluations: Option<usize>,
    /// Steps whose corrector displacement was still above the tolerance when
    /// the iteration budget ran out. Present when the corrector ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrector_unconverged: Option<usize>,
    /// Element symbols, in input order.
    pub symbols: Vec<String>,
    /// Coordinates in Bohr, in input order.
    pub geometry: Vec<[f64; 3]>,
    /// Energy there, Hartree.
    pub energy: f64,
    /// Steps taken to reach it.
    pub steps: usize,
    /// Path length travelled, in `√mₑ·a₀`.
    pub arclength: f64,
    /// Whether the gradient threshold was reached rather than the step ceiling.
    ///
    /// `false` means the path was still descending when it ran out of budget, so
    /// this structure is on the way to a basin rather than in one — and any
    /// connectivity it appears to show is a guess.
    pub reached_basin: bool,
    /// `E(saddle) − E(here)`, Hartree: the barrier from this side.
    pub barrier: f64,
    /// Starting saddle (index zero) and every evaluated iterate, including the
    /// endpoint: `steps + 1` points. Each direction starts its own length at zero.
    /// Absent in older results; not an empty computed path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<Vec<IrcPoint>>,
}

/// A reaction path followed downhill from a saddle in both directions.
///
/// The answer to "which minima does this transition state connect", which a
/// saddle cannot answer about itself: its geometry, its energy and its imaginary
/// mode identify no reaction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IrcBlock {
    /// Resolved Gonzalez–Schlegel corrector, the default. Absent for the
    /// predictor-only propagation (`engine.irc.corrector.max_iterations = 0`:
    /// one constrained step on the local quadratic model per path step) and
    /// in results written before 2026-11-30, which are all predictor-only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrector: Option<IrcCorrectorSettings>,
    /// Resolved settings for separate endpoint optimization, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_opt: Option<IrcRefinementSettings>,
    /// True when all trajectory Hessians were requested, including endpoints.
    /// Missing matrices are computed after propagation using `step` below.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complete_hessians: Option<bool>,
    /// True when actual Cartesian Hessian retention was requested. Absent
    /// for default and older results. Does not imply every point has a Hessian.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retain_hessians: Option<bool>,
    /// Requested Hessian refresh interval in path steps per branch; absent for
    /// the original Bofill-only propagation. Displacement is `step` below.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recompute_hessian: Option<usize>,
    /// Energy at the saddle the path started from, Hartree.
    pub transition_energy: f64,
    /// Wavenumber of the mode descended, cm⁻¹, reported negative.
    pub transition_wavenumber: f64,
    /// Downhill along the transition vector.
    pub forward: IrcEndpoint,
    /// Downhill against it.
    pub reverse: IrcEndpoint,
    /// Do the two ends differ?
    ///
    /// `false` means the path slid off one side of the saddle and back, which
    /// happens when the starting structure was not a saddle or the transition
    /// vector was misidentified — and it means the barrier below is a barrier
    /// between a structure and itself.
    pub connects: bool,
    /// Arclength per step, in `√mₑ·a₀`.
    pub arclength: f64,
    /// Displacement used for the Hessian at the saddle, Bohr.
    pub step: f64,
}

/// Resolved corrector controls of a reaction path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IrcCorrectorSettings {
    /// Corrector solves allowed per path step.
    pub max_iterations: usize,
    /// Displacement, as a fraction of the arclength, below which a step's
    /// iterations end.
    pub tolerance: f64,
}

/// Resolved endpoint-refinement controls. A distinct result type lets readers
/// accept future additive fields without weakening request validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IrcRefinementSettings {
    /// True when fresh Hessian character checks were requested for converged
    /// refinements. Absent for disabled/legacy results; no check on unconverged ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify: Option<bool>,
    /// Cycle ceiling per branch.
    pub max_cycles: usize,
    /// Largest projected gradient threshold, Hartree/Bohr.
    pub max_force: f64,
    /// RMS projected gradient threshold, Hartree/Bohr.
    pub rms_force: f64,
    /// Largest displacement threshold, Bohr.
    pub max_displacement: f64,
    /// RMS displacement threshold, Bohr.
    pub rms_displacement: f64,
    /// Initial trust radius, Bohr.
    pub trust_radius: f64,
    /// Trust-radius ceiling, Bohr.
    pub max_trust: f64,
}

/// A separately refined IRC endpoint, not a trajectory point or verified minimum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IrcRefinement {
    /// Fresh Hessian character at this geometry, only when converged and requested.
    /// Expected imaginary-mode count is zero; absence is not successful verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<VerificationInfo>,
    /// Elements in input order.
    pub symbols: Vec<String>,
    /// Refined coordinates, Bohr.
    pub geometry: Vec<[f64; 3]>,
    /// Energy at the refined geometry, Hartree.
    pub energy: f64,
    /// Saddle energy minus refined energy, Hartree; not a free-energy barrier.
    pub barrier: f64,
    /// Actual Cartesian dE/dx, Hartree/Bohr, without rigid projection.
    pub gradient: Vec<[f64; 3]>,
    /// Whether RFO convergence criteria were met; no Hessian verification implied.
    pub converged: bool,
    /// Accepted optimizer cycles, excluding rejected trial steps.
    pub cycles: usize,
    /// Largest projected Cartesian gradient component, Hartree/Bohr.
    pub max_force: f64,
    /// RMS projected Cartesian gradient, Hartree/Bohr.
    pub rms_force: f64,
    /// Largest final accepted displacement, Bohr; zero for zero cycles.
    pub max_displacement: f64,
    /// RMS final accepted displacement, Bohr; zero for zero cycles.
    pub rms_displacement: f64,
    /// Final accepted energy change, Hartree; zero for zero cycles.
    pub energy_change: f64,
}

/// A low-rank factorization of the two-electron integrals.
///
/// Reported as a **diagnostic**, not as an error term, and the distinction is
/// the honest one rather than a technicality. The SCF energy beside this block
/// was computed from the exact integral array; it does not contain the
/// truncation error `residual` describes, so putting that number in the error
/// budget would describe an approximation the answer does not have.
///
/// What the factorization is *for* is the other half of the error budget: the
/// `ε_factorization` term belongs to the Hamiltonian handed to a quantum
/// algorithm, whose T-count scales with `rank` rather than with `nbf⁴`. When the
/// resource estimator exists, the term attaches there — to the object that
/// actually carries the approximation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FactorizationInfo {
    /// Final shared interaction, when the source Cholesky factors are replaced.
    /// In that case the residual below describes only the source approximation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction: Option<super::interaction::InteractionInfo>,
    /// Vectors retained.
    pub rank: usize,
    /// Product pairs, `nbf²` — the rank an exact dense representation needs.
    pub pairs: usize,
    /// Largest remaining diagonal of the pivoted factorization, in Hartree.
    ///
    /// In exact arithmetic, and if the tensor-minus-factor residual is
    /// positive semidefinite, Cauchy–Schwarz makes this a bound on the error
    /// in any single integral. The factorization does not verify that
    /// premise, the remaining diagonal is clamped at zero as it is updated
    /// and the arithmetic is ordinary f64, so this is an exact-arithmetic
    /// truncation model and not an enclosure of the stored factors.
    pub residual: f64,
    /// Storage ratio against the dense array.
    /// An empty source has infinite compression, encoded as JSON null.
    #[serde(deserialize_with = "infinity_on_null")]
    #[cfg_attr(feature = "json-schema", schemars(schema_with = "nullable_number"))]
    pub compression: f64,
}

/// A density-fitted two-electron Hamiltonian.
///
/// The fitted counterpart of [`FactorizationInfo`]: both replace the exact
/// integrals with a low-rank representation. They are kept apart because the
/// error field means different things — a Cholesky residual bounds every
/// integral in exact arithmetic under a positive-semidefinite premise the
/// factorization does not verify, and is not an enclosure of the stored f64
/// factors; a fitting estimate is a heuristic on the energy — and a reader
/// must not be able to mistake one for the other.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DensityFittingInfo {
    /// Auxiliary basis the tensor was fitted over.
    pub auxiliary: String,
    /// Auxiliary functions retained after the metric's near-null directions
    /// were dropped.
    pub retained: usize,
    /// Auxiliary functions the basis offered.
    pub offered: usize,
    /// Storage ratio against the dense array.
    pub compression: f64,
    /// Fitting error budgeted on the energy, in Hartree. A heuristic, and the
    /// budget term that carries it says so.
    pub error_estimate: f64,
    /// The correlation integrals' own fit, when a correlated method followed
    /// the fitted reference. A different auxiliary set: one fitted for
    /// `(ia|jb)`, not for a Fock build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation: Option<CorrelationFittingInfo>,
    /// The auxiliary sets generated from the orbital basis for this job
    /// (`engine.auxiliary` or `engine.auxiliary_correlation` naming an
    /// automatic set), one per slot. Empty, and absent from the document,
    /// on a job that names vendored sets.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub generated: Vec<GeneratedAuxiliaryInfo>,
}

/// An auxiliary set generated from the orbital basis
/// ([`DensityFittingInfo::generated`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GeneratedAuxiliaryInfo {
    /// The slot it fills: `engine.auxiliary` or
    /// `engine.auxiliary_correlation`.
    pub slot: String,
    /// The spelling the job named: `auto`, `auto-small`, `auto-large` or
    /// `auto-very-large`.
    pub requested: String,
    /// The generated basis's own name, which records the options and the
    /// orbital basis.
    pub name: String,
    /// Auxiliary functions in the set.
    pub functions: usize,
    /// What was generated for each atom, in the molecule's order.
    pub atoms: Vec<GeneratedAuxiliaryAtom>,
    /// What the set is and where it does not serve.
    pub statement: String,
}

/// The generated set of one atom ([`GeneratedAuxiliaryInfo::atoms`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GeneratedAuxiliaryAtom {
    /// Index of the atom in the molecule.
    pub atom: usize,
    /// Its element symbol.
    pub element: String,
    /// Candidate exponents offered per auxiliary angular momentum `L`.
    pub candidates: Vec<usize>,
    /// Primitive shells selected per `L`.
    pub primitives: Vec<usize>,
    /// Shells in the set per `L`: the primitives, or the contractions kept.
    pub shells: Vec<usize>,
}

/// What a frozen-natural-orbital truncation did to the correlation energy.
///
/// The reported correlation energy is the truncated one; `correction` is the
/// full MP2 minus it, computed exactly, so adding it back recovers the full
/// value — for MP2 an identity, for a later coupled-cluster energy in the
/// same space the standard ΔMP2 correction. It is also a `Bound` term in the
/// budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FnoBlock {
    /// The occupation threshold that decided.
    pub threshold: f64,
    /// Virtual naturals kept.
    pub kept: usize,
    /// Virtual naturals dropped.
    pub discarded: usize,
    /// The occupation the dropped naturals carried between them.
    pub discarded_occupation: f64,
    /// The MP2 correlation energy in the full virtual space, in Hartree.
    pub full_correlation: f64,
    /// `full − truncated`, in Hartree: negative, because the truncated space
    /// recovers less; adding it to the reported correlation energy restores
    /// the full one.
    pub correction: f64,
}

/// What a correlated method did beyond the number it added to the energy.
///
/// The frozen count is here because two calculations that differ in it are
/// not comparable and the spec's `"conventional"` does not say how many that
/// was for this molecule; the spin components because they are what
/// spin-component-scaled methods reweight; the smallest denominator because
/// it is the number a reader needs to distrust the result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CorrelationInfo {
    /// Core orbitals excluded from the correlation treatment.
    pub frozen_core: usize,
    /// Same-spin component of the correlation energy, in Hartree.
    pub same_spin: f64,
    /// Opposite-spin component of the correlation energy, in Hartree.
    pub opposite_spin: f64,
    /// Smallest orbital-energy denominator met, in Hartree.
    ///
    /// `0.0` when the sum met none (every occupied orbital frozen). When
    /// [`Self::no_pairs`] is set the number belongs to no pair of electrons
    /// and is not a gap.
    pub smallest_denominator: f64,
    /// Set when there was no pair of electrons to correlate: every occupied
    /// orbital frozen, or one active electron, whose same-spin sum runs over
    /// terms that vanish identically and still records their denominators.
    /// The correlation energy is then exactly zero and `MP2_SMALL_GAP` is not
    /// raised, whatever `smallest_denominator` holds.
    ///
    /// Additive, and written only when set, so a result that correlated a
    /// pair is the bytes it was. A result stored before the marker existed
    /// (2026-10-12) does not carry it; there a denominator of exactly zero is
    /// the only sign.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_pairs: bool,
    /// The frozen-natural-orbital truncation, when one was asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fno: Option<FnoBlock>,
    /// The explicitly correlated correction of an MP2-F12 job (research
    /// track); the components above are then the conventional MP2's.
    /// Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f12: Option<Box<super::f12::F12Info>>,
    /// Which second-order energy `energy.correlation` is, when it is not
    /// conventional MP2: a spin-component-scaled or regularised variant, or
    /// the perturbative term of a double-hybrid functional. The components
    /// above are then the ones before any spin-component coefficient.
    /// Absent, key and all, from a conventional MP2 result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<Mp2VariantInfo>,
    /// The itemised energy of a double-hybrid functional, whose perturbative
    /// term this block describes. Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub double_hybrid: Option<Box<DoubleHybridInfo>>,
}

/// The named variant of the second-order energy a job ran
/// ([`CorrelationInfo::variant`]).
///
/// `energy.correlation = opposite_spin_coefficient ·
/// correlation.opposite_spin + same_spin_coefficient ·
/// correlation.same_spin`. For a regularised variant both coefficients are
/// one, `correlation.same_spin` and `correlation.opposite_spin` are the
/// regularised components, and [`Self::conventional`] holds those of
/// conventional MP2 over the same pair sum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Mp2VariantInfo {
    /// `SCS-MP2`, `SOS-MP2`, `kappa-MP2`, `sigma2-MP2`, or `scaled MP2` for
    /// the perturbative term of a double hybrid.
    pub name: String,
    /// Coefficient on the opposite-spin component.
    pub opposite_spin_coefficient: f64,
    /// Coefficient on the same-spin component.
    pub same_spin_coefficient: f64,
    /// `κ` of κ-MP2, in inverse Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa: Option<f64>,
    /// `σ` of σ²-MP2, in inverse Hartree squared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    /// The conventional MP2 components of the same pair sum, for a
    /// regularised variant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conventional: Option<SpinComponentsInfo>,
    /// What the error budget says of the variant's method error: the
    /// calibration of conventional MP2 is not applied to it.
    pub method_error: String,
}

/// Two spin components of a second-order energy, in Hartree.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SpinComponentsInfo {
    /// Same-spin component.
    pub same_spin: f64,
    /// Opposite-spin component.
    pub opposite_spin: f64,
}

/// The energy of a double-hybrid functional, term by term
/// ([`CorrelationInfo::double_hybrid`]).
///
/// `total = scf + opposite_spin_coefficient · opposite_spin +
/// same_spin_coefficient · same_spin + dispersion`, with the unscaled
/// components those of the enclosing [`CorrelationInfo`]. `energy.scf` is
/// [`Self::scf`], `energy.correlation` the two scaled terms, and
/// `energy.total` is [`Self::total`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DoubleHybridInfo {
    /// The functional, by its canonical name (dispersion model included).
    pub functional: String,
    /// Fraction of exact exchange in the self-consistent step.
    pub exact_exchange: f64,
    /// Scale of the semilocal correlation in the self-consistent step.
    pub semilocal_correlation: f64,
    /// The converged Kohn–Sham energy of the self-consistent step, Hartree:
    /// scaled exact exchange and scaled semilocal correlation included, no
    /// perturbative or dispersion term.
    pub scf: f64,
    /// `c_O`, the coefficient on the opposite-spin second-order energy.
    pub opposite_spin_coefficient: f64,
    /// `c_S`, the coefficient on the same-spin second-order energy.
    pub same_spin_coefficient: f64,
    /// `c_O · E_OS`, Hartree.
    pub opposite_spin: f64,
    /// `c_S · E_SS`, Hartree.
    pub same_spin: f64,
    /// The definition's own dispersion energy, Hartree; absent for a
    /// functional defined without one. Its model and parameters are in the
    /// result's `dispersion` block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispersion: Option<f64>,
    /// The sum, Hartree.
    pub total: f64,
    /// Core orbitals frozen in the perturbative step: the job's
    /// `method.frozen_core`, zero when it names none.
    pub frozen_core: usize,
    /// What the published parameters assume — basis sets, the frozen-core
    /// convention of the perturbative step, the local-correlation pairing —
    /// and what was not verified, in the definition's words.
    pub conventions: String,
    /// The source of the coefficients.
    pub source: String,
    /// Always `false`: the perturbative term is the doubles sum over the
    /// Kohn–Sham orbitals and orbital energies, with no singles term.
    pub singles: bool,
}

/// The fit behind a density-fitted correlation energy (RI-MP2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CorrelationFittingInfo {
    /// Auxiliary basis the correlation integrals were fitted over.
    pub auxiliary: String,
    /// Auxiliary functions retained after the metric's near-null directions
    /// were dropped.
    pub retained: usize,
    /// Auxiliary functions the basis offered.
    pub offered: usize,
    /// Fitting error budgeted on the correlation energy, in Hartree
    /// (heuristic).
    pub error_estimate: f64,
}

/// One singles amplitude of a coupled-cluster wavefunction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoupledClusterSingle {
    /// The occupied orbital, as a zero-based index into the reference's
    /// orbitals in energy order.
    pub occupied: usize,
    /// The virtual orbital, indexed the same way.
    pub virtual_orbital: usize,
    /// The amplitude `t_i^a`, dimensionless.
    pub amplitude: f64,
}

/// One doubles amplitude of a coupled-cluster wavefunction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoupledClusterDouble {
    /// The occupied orbitals `i, j`, zero-based in the reference's energy
    /// order.
    pub occupied: [usize; 2],
    /// The virtual orbitals `a, b`, indexed the same way: `i → a` together
    /// with `j → b`.
    pub virtual_orbitals: [usize; 2],
    /// The amplitude `t_ij^ab`, dimensionless.
    pub amplitude: f64,
}

/// What a coupled-cluster calculation did beyond the number it added to the
/// energy.
///
/// A block of its own rather than fields on [`CorrelationInfo`], whose
/// mandatory members are second-order quantities — spin components and an
/// orbital-energy denominator — that a coupled-cluster calculation does not
/// have. A coupled-cluster result therefore carries this block and no
/// [`CalcResult::correlation`], so nothing second-order is reported for a
/// method that is not second order; the total correlation energy of the
/// method that ran is [`Energies::correlation`] as for every correlated job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoupledClusterInfo {
    /// The method that ran: `"CCSD"` or `"CCSD(T)"`.
    pub method: String,
    /// Core orbitals excluded from the correlation treatment.
    pub frozen_core: usize,
    /// Correlated occupied orbitals.
    pub active_occupied: usize,
    /// Virtual orbitals.
    pub virtuals: usize,
    /// MP2 correlation energy from the first-order amplitudes the iteration
    /// started at, in Hartree. Absent when the reference is not canonical
    /// Hartree–Fock, where those amplitudes are a guess and not MP2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mp2_correlation: Option<f64>,
    /// CCSD correlation energy, in Hartree.
    pub ccsd_correlation: f64,
    /// The perturbative triples correction `(T)`, in Hartree, when the method
    /// is CCSD(T).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_correction: Option<f64>,
    /// The `T₁` diagnostic of Lee and Taylor, `‖t₁‖ / √N` over the `N`
    /// correlated electrons.
    pub t1_diagnostic: f64,
    /// The value of the diagnostic above which a single-reference treatment
    /// is suspect, as the engine applied it.
    pub t1_threshold: f64,
    /// Amplitude updates performed.
    pub iterations: u32,
    /// Euclidean norm of the residual of the amplitude equations at the
    /// reported amplitudes, in Hartree.
    pub residual_norm: f64,
    /// `|E_ref(CC) − E_SCF|` over the electronic energies, in Hartree: the
    /// reference determinant's energy recomputed by the coupled-cluster code
    /// from the orbitals and integrals against the one the SCF reported.
    pub reference_energy_deviation: f64,
    /// The singles amplitudes of largest magnitude, largest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub largest_singles: Vec<CoupledClusterSingle>,
    /// The doubles amplitudes of largest magnitude, largest first, each
    /// symmetry-equivalent pair listed once.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub largest_doubles: Vec<CoupledClusterDouble>,
    /// The pair-natural-orbital truncation, when the method is `PNO-CCSD` or
    /// `PNO-CCSD(T)`. Additive: absent from every canonical coupled-cluster
    /// result, which is therefore the bytes it was before the member
    /// existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pno: Option<PnoInfo>,
    /// The three-index factors the amplitude equations were solved from,
    /// when the job asked for a density-fitted or Cholesky coupled cluster.
    /// Additive: absent from every dense coupled-cluster result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factorization: Option<CoupledClusterFactorization>,
    /// The unrestricted reference and what it does to the spin, when the
    /// job ran on an open shell (UCCSD, UCCSD(T)). Additive: absent from
    /// every closed-shell coupled-cluster result. When present, the
    /// enclosing `active_occupied` and `virtuals` are the α-spin counts and
    /// both spins are here; `largest_singles` and `largest_doubles` are
    /// empty, the unrestricted amplitudes not being listed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_shell: Option<CoupledClusterOpenShell>,
    /// The frozen-natural-orbital truncation, when the job asked for one
    /// (`method.fno_threshold`). Additive: absent from every other
    /// coupled-cluster result. When present, the enclosing `virtuals`,
    /// `mp2_correlation`, `ccsd_correlation` and `triples_correction` are
    /// those of the kept space, and the job's correlation energy is their
    /// sum plus this block's `correction`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_natural: Option<CoupledClusterFrozenNatural>,
    /// The focal-point composite the job's energy was assembled as, when
    /// the job asked for one (`method.focal_point`). Additive: absent from
    /// every other coupled-cluster result. When present, every other member
    /// of this block still describes the calculation in `method.basis`, and
    /// the result's `energy` is the composite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal_point: Option<FocalPointBlock>,
}

/// What a frozen-natural-orbital truncation did to a coupled-cluster
/// calculation, and the second-order energies that measure it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoupledClusterFrozenNatural {
    /// Spin-summed occupation below which a virtual natural orbital was
    /// dropped.
    pub threshold: f64,
    /// Virtual orbitals before the truncation (α ones on an open shell).
    pub virtuals: usize,
    /// Virtual natural orbitals kept (α ones on an open shell).
    pub kept: usize,
    /// Open shell: β virtual orbitals before the truncation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtuals_beta: Option<usize>,
    /// Open shell: β virtual natural orbitals kept. Both spins keep one
    /// orbital count, occupied plus kept, so one of them may keep more than
    /// the threshold asks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept_beta: Option<usize>,
    /// The spin-summed occupation the dropped orbitals carried.
    pub discarded_occupation: f64,
    /// MP2 correlation energy in the full virtual space, in Hartree.
    pub mp2_full: f64,
    /// MP2 correlation energy in the space the coupled-cluster calculation
    /// ran in, in Hartree.
    pub mp2_truncated: f64,
    /// `mp2_full − mp2_truncated`, in Hartree: added to the coupled-cluster
    /// correlation energy.
    pub correction: f64,
    /// The coupled-cluster correlation energy of the method requested in
    /// the kept space, before the correction, in Hartree.
    pub uncorrected_correlation: f64,
    /// The error budgeted for the truncation on the corrected energy, in
    /// Hartree.
    pub error_estimate: f64,
    /// How much to trust `error_estimate`: a heuristic.
    pub error_basis: crate::schema::error_term::ConfidenceBasis,
    /// What `error_estimate` is, in the method's own words.
    pub error_label: String,
    /// The natural-auxiliary-function truncation, when the job asked for
    /// one (`method.naf_threshold`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<CoupledClusterNaturalAuxiliary>,
}

/// What a natural-auxiliary-function truncation did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoupledClusterNaturalAuxiliary {
    /// Eigenvalue of `W` below which a function was dropped, in Hartree.
    pub threshold: f64,
    /// Fitting functions before the truncation.
    pub vectors: usize,
    /// Natural auxiliary functions kept.
    pub kept: usize,
    /// The largest eigenvalue dropped, in Hartree.
    pub largest_discarded: f64,
    /// MP2 correlation energy in the kept virtual space over every fitting
    /// function, in Hartree.
    pub mp2_all_vectors: f64,
    /// The part of the enclosing `correction` that belongs to the fitting
    /// functions, in Hartree.
    pub correction: f64,
    /// The part of the enclosing `error_estimate` that belongs to the
    /// fitting functions, in Hartree: a heuristic of its own, not built
    /// from `correction`.
    pub error_estimate: f64,
}

/// A focal-point composite and its parts (`method.focal_point`).
///
/// `E ≈ E_HF(large) + E_MP2corr(large or CBS) + [E_CCcorr(small) −
/// E_MP2corr(small)]`. Every energy is in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FocalPointBlock {
    /// The high-level method: `"CCSD"` or `"CCSD(T)"`.
    pub method: String,
    /// The basis set the high-level method ran in: the job's own.
    pub high_level_basis: String,
    /// The basis set or ladder the Hartree–Fock and MP2 parts ran in.
    pub low_level_basis: String,
    /// Rungs of that ladder; `1` for a single basis set.
    pub rungs: usize,
    /// Hartree–Fock total energy in the larger basis (the largest rung's).
    pub reference_energy: f64,
    /// MP2 correlation energy in the larger basis, extrapolated when
    /// `rungs` is above one.
    pub mp2_correlation: f64,
    /// Coupled-cluster correlation energy in the high-level basis.
    pub high_level_correlation: f64,
    /// MP2 correlation energy in the high-level basis, from the
    /// coupled-cluster calculation's own first-order amplitudes.
    pub high_level_mp2_correlation: f64,
    /// `high_level_correlation − high_level_mp2_correlation`.
    pub increment: f64,
    /// `mp2_correlation + increment`: the composite's correlation energy.
    pub correlation: f64,
    /// `reference_energy + correlation`: the composite, which is also the
    /// result's total energy.
    pub total: f64,
    /// The total energy of the high-level method in its own basis: what
    /// the job would have reported without the composite.
    pub high_level_total: f64,
    /// Run id of the MP2 calculation in the larger basis.
    pub low_level_run_id: String,
    /// How much to trust the composite as an estimate of the high-level
    /// method in the larger basis: a heuristic.
    pub basis: crate::schema::error_term::ConfidenceBasis,
    /// What the composite is and assumes.
    pub statement: String,
    /// What the composite's error budget does not estimate.
    pub not_estimated: String,
}

/// The unrestricted reference of an open-shell coupled-cluster result.
///
/// Pairs are `[α, β]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoupledClusterOpenShell {
    /// The kind of reference determinant: `"UHF"`, or `"ROHF"` for a job
    /// that names `ROHF-CCSD` or `ROHF-CCSD(T)`.
    pub reference: String,
    /// Correlated occupied orbitals per spin.
    pub active_occupied: [usize; 2],
    /// Virtual orbitals per spin.
    pub virtuals: [usize; 2],
    /// `⟨Φ|S²|Φ⟩` of the reference determinant.
    pub s_squared_reference: f64,
    /// `S(S + 1)` with `S = |N_α − N_β| / 2`: the value of a spin-pure state.
    pub s_squared_exact: f64,
    /// The projected spin of the coupled-cluster wavefunction,
    /// `⟨Φ|S² e^T|Φ⟩`.
    pub s_squared_projected: f64,
    /// What the projected figure is and is not, in the method's words.
    pub s_squared_projected_meaning: String,
    /// The reference's spin contamination above which the job warns.
    pub spin_contamination_threshold: f64,
    /// Largest `|f_ia|` of either spin, in Hartree: zero for UHF.
    pub brillouin_violation: f64,
    /// Largest off-diagonal element of the occupied and virtual blocks of
    /// either Fock matrix, in Hartree.
    pub off_diagonal_fock: f64,
    /// The `(T)` correction by spin case, when the method is CCSD(T); the
    /// entries sum to the enclosing `triples_correction`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triples_by_spin_case: Vec<CoupledClusterSpinCase>,
    /// The semicanonical orbitals of an ROHF-referenced result; absent on a
    /// UHF reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semicanonical: Option<CoupledClusterSemicanonical>,
}

/// The semicanonical rotation an ROHF-referenced coupled-cluster result was
/// computed in ([`CoupledClusterOpenShell::semicanonical`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoupledClusterSemicanonical {
    /// Largest off-diagonal element of the correlated occupied and virtual
    /// blocks of either spin's Fock matrix in the ROHF orbitals, in Hartree:
    /// how far from semicanonical they were before the rotation.
    pub off_diagonal_before: f64,
    /// What the Fock matrices the rotation diagonalised were built from:
    /// `"dense integrals"`, `"SCF Fock matrices"` (a fitted job) or
    /// `"factors"` (a Cholesky job).
    pub mean_field: String,
    /// The scheme and how it differs from other programs' ROHF-CCSD(T), in
    /// the job layer's words.
    pub statement: String,
}

/// One spin case of an unrestricted `(T)` correction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoupledClusterSpinCase {
    /// The spins of the occupied triple: `"aaa"`, `"aab"`, `"abb"` or `"bbb"`.
    pub spins: String,
    /// Its part of the correction, in Hartree.
    pub correction: f64,
    /// Occupied triples evaluated.
    pub triples: usize,
}

/// What a PNO local coupled-cluster calculation truncated, what it corrected
/// for, and how far its energy may be from the canonical one.
///
/// On a PNO result the enclosing block's `ccsd_correlation` is the corrected
/// PNO-LCCSD energy — strong pairs, weak pairs, `ΔE_PNO` (the three members
/// below) and the distant pairs' dipole estimates together. No full-space
/// MP2 is computed: `mp2_correlation` is absent, and the local MP2 in the
/// domains is `domains.domain_mp2_correlation`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PnoInfo {
    /// What the model is and is not: local coupled cluster in
    /// projected-atomic-orbital domains from three-index factors, with
    /// native thresholds.
    pub model: String,
    /// `T_CutPNO` as used: smallest occupation of a pair natural orbital kept.
    pub cut_pno: f64,
    /// `T_CutPairs` as used, in Hartree.
    pub cut_pairs: f64,
    /// `T_CutTNO` as used; present only for `(T0)` triples, which read it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_tno: Option<f64>,
    /// Ratio of the singles threshold to `T_CutPNO`, as used.
    pub singles_scale: f64,
    /// The localisation, as the method reports it.
    pub localization: String,
    /// Sweeps the localisation took.
    pub localization_sweeps: u32,
    /// Pairs treated by coupled cluster, diagonal ones included.
    pub strong_pairs: usize,
    /// Pairs treated by local MP2.
    pub weak_pairs: usize,
    /// Pair natural orbitals kept for each strong pair, in pair order
    /// `(0,0), (0,1), …` over the correlated occupied orbitals.
    pub pair_natural_orbitals: Vec<usize>,
    /// Dimension of each correlated occupied orbital's singles space.
    pub singles_spaces: Vec<usize>,
    /// The CCSD energy functional at the projected amplitudes, uncorrected,
    /// in Hartree.
    pub strong_pair_correlation: f64,
    /// Local MP2 energy of the weak pairs, in Hartree.
    pub weak_pair_correlation: f64,
    /// `ΔE_PNO`, the second-order incompleteness correction, in Hartree. Not
    /// positive.
    pub pno_correction: f64,
    /// Local MP2 with the strong pairs in their natural orbitals, in Hartree:
    /// `domains.domain_mp2_correlation` less `pno_correction`.
    pub truncated_mp2_correlation: f64,
    /// How the triples were evaluated, when they were.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples: Option<PnoTriplesInfo>,
    /// The truncation account for the correlation energy: one entry per
    /// approximation.
    pub truncation: Vec<PnoTruncationTerm>,
    /// The sum of the account's heuristic uncertainties, in Hartree: how far,
    /// by its own unmeasured statement, the correlation energy may be from
    /// the canonical value.
    pub truncation_uncertainty: f64,
    /// The domains, screening and fitting contexts. Present on every result
    /// written since the dense-integral model was removed (2026-11-18);
    /// optional so that older records still read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domains: Option<PnoDomainsInfo>,
    /// The two-point extrapolation to the complete pair natural orbital
    /// space, when the job asked for one (`method.pno.extrapolation`). The
    /// rest of this block then describes the tighter calculation, and the
    /// enclosing block's `ccsd_correlation` and `triples_correction` are the
    /// extrapolated ones. Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extrapolation: Option<PnoExtrapolationInfo>,
}

/// A two-point extrapolation of a PNO correlation energy
/// ([`PnoInfo::extrapolation`]): `E = E_loose + factor · (E_tight − E_loose)`,
/// for the CCSD part and the triples correction separately. Energies in
/// Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PnoExtrapolationInfo {
    /// `T_CutPNO` of the looser calculation.
    pub cut_pno_loose: f64,
    /// `T_CutPNO` of the tighter calculation.
    pub cut_pno_tight: f64,
    /// The factor `F`.
    pub factor: f64,
    /// The looser calculation's energies.
    pub loose: PnoExtrapolationPoint,
    /// The tighter calculation's energies.
    pub tight: PnoExtrapolationPoint,
    /// The extrapolated correlation energy: `energy.correlation`.
    pub correlation: f64,
    /// The extrapolated CCSD correlation energy.
    pub ccsd_correlation: f64,
    /// The extrapolated triples correction, for a method with one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples: Option<f64>,
    /// The step taken beyond the tighter CCSD energy,
    /// `(F − 1)(E_tight − E_loose)`.
    pub ccsd_step: f64,
    /// The same step of the triples correction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_step: Option<f64>,
    /// The size of the step beyond the tighter calculation, CCSD and
    /// triples added in magnitude: a heuristic statement of the
    /// extrapolation's uncertainty.
    pub uncertainty: f64,
    /// How that statement was arrived at: `"heuristic"`.
    pub evidence: String,
    /// What the extrapolation assumes and what was measured of it.
    pub note: String,
}

/// One calculation of a PNO extrapolation, in Hartree.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PnoExtrapolationPoint {
    /// Its correlation energy.
    pub correlation: f64,
    /// Its CCSD correlation energy.
    pub ccsd_correlation: f64,
    /// Its triples correction, for a method with one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples: Option<f64>,
}

/// What a domain-based PNO calculation used and did: its thresholds, the
/// pairs it screened, every orbital's domain and the work it counted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PnoDomainsInfo {
    /// `T_CutMKN` as used; absent under the differential-overlap criterion,
    /// which does not read it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_mulliken: Option<f64>,
    /// What the domain criterion did: its kind and threshold, the nearest
    /// decisions on either side of it and, for the differential overlap,
    /// the grid it was integrated on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion: Option<PnoDomainCriterionInfo>,
    /// `T_CutOrth` as used.
    pub cut_orthogonal: f64,
    /// `T_CutDistant` as used, in Hartree.
    pub cut_distant: f64,
    /// Whether the domain error was measured against the whole virtual
    /// space rather than by the local probe.
    pub measure_full_space: bool,
    /// `"global"` (the route's factors) or `"local"` (domain-local fitting
    /// from raw three-centre integrals).
    pub fit: String,
    /// The auxiliary basis fitted locally; absent for a global fit, whose
    /// factors are described by the enclosing block's `factorization`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<String>,
    /// Pairs replaced by their dipole estimate.
    pub distant_pairs: usize,
    /// Their summed dipole estimates, in Hartree; part of the enclosing
    /// block's `ccsd_correlation`.
    pub distant_pair_correlation: f64,
    /// Local MP2 with every unscreened pair in its domain, in Hartree: what
    /// `pno_correction` is measured from.
    pub domain_mp2_correlation: f64,
    /// Each correlated occupied orbital's domain, as atom indices in the
    /// order of the geometry.
    pub orbital_domains: Vec<Vec<usize>>,
    /// The work done, counted by the kernels.
    pub work: PnoDomainWork,
}

/// How a domain-based PNO calculation chose its orbital domains, and how
/// close its threshold sat to the nearest decisions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PnoDomainCriterionInfo {
    /// `"mulliken"` (populations against `T_CutMKN`) or
    /// `"differential_overlap"` (the largest differential overlap with a
    /// normalised PAO on the atom against `T_CutDO`).
    pub kind: String,
    /// The threshold as used: `T_CutMKN` or `T_CutDO`.
    pub cut: f64,
    /// The smallest score of an atom admitted to a domain; absent when no
    /// orbital is correlated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smallest_included: Option<f64>,
    /// The largest score of an atom left out of a domain; zero when every
    /// domain is complete.
    pub largest_excluded: f64,
    /// Points of the quadrature grid; zero for Mulliken populations.
    pub grid_points: usize,
    /// The largest departure from one of the quadrature norm of a localised
    /// orbital or normalised PAO; zero for Mulliken populations.
    pub norm_deviation: f64,
}

/// The work a domain-based PNO calculation did, in multiply-adds counted by
/// its kernels, and the sizes that set it. Counted, not timed: identical on
/// any machine and number of threads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PnoDomainWork {
    /// The preparation: transforming the factors or building the PAO
    /// quantities.
    pub transformation: u64,
    /// Building the fitting contexts; zero for a global fit.
    pub fitting: u64,
    /// Domain bases, dipole estimates, pair amplitudes and natural orbitals,
    /// once.
    pub domains: u64,
    /// The full-space measurement of the domain error, when made.
    pub measurement: u64,
    /// Both local MP2 solutions.
    pub local_mp2: u64,
    /// One evaluation of the projected CCSD equations (the last).
    pub per_iteration: u64,
    /// Every evaluation of the projected CCSD equations.
    pub iterations_total: u64,
    /// `(T0)` in triple natural orbitals; zero otherwise.
    pub triples: u64,
    /// `o²v⁴`: the particle-ladder contraction alone of one canonical CCSD
    /// iteration on the same orbitals, for comparison.
    pub canonical_ladder: u64,
    /// Mean number of PAOs in a strong pair's domain.
    pub mean_domain_paos: f64,
    /// Largest number of PAOs in a strong pair's domain.
    pub largest_domain_paos: usize,
    /// Mean number of natural orbitals of a strong pair.
    pub mean_pnos: f64,
    /// Largest number of natural orbitals of a strong pair.
    pub largest_pnos: usize,
    /// Mean number of orbitals touching a pair or singles space.
    pub mean_touching: f64,
    /// Largest number of orbitals touching a pair or singles space.
    pub largest_touching: usize,
    /// Ordered pairs of spaces that couple, singles spaces included.
    pub coupled_spaces: usize,
    /// Fitting contexts of the residual: one for a global fit, one per strong
    /// pair and per orbital for a local fit.
    pub contexts: usize,
    /// Mean number of atoms in a residual's fitting domain.
    pub mean_fitting_atoms: f64,
    /// Largest number of atoms in a residual's fitting domain.
    pub largest_fitting_atoms: usize,
}

/// The triples of a PNO local coupled-cluster calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PnoTriplesInfo {
    /// `"canonical"`, `"t0"` or `"t1"`.
    pub mode: String,
    /// Occupied triples `i ≤ j ≤ k` evaluated.
    pub evaluated: usize,
    /// Triples left out because one of their pairs is weak.
    pub skipped: usize,
    /// Largest off-diagonal occupied Fock element, in Hartree: what `(T0)`
    /// neglects.
    pub neglected_fock: f64,
    /// For `"t0"`: the statement that the correction is an approximation to
    /// `(T)`, and of what kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approximation: Option<String>,
    /// For `"t1"`: `(T0)` in the same triple natural orbitals — the first
    /// iterate — in Hartree, so that the correction minus this is what the
    /// occupied Fock coupling adds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semicanonical: Option<f64>,
    /// For `"t1"`: updates of the triples amplitudes the iteration took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<u32>,
}

/// One line of a PNO truncation account.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PnoTruncationTerm {
    /// Which approximation: `"second-order pair natural orbitals"`,
    /// `"pair natural orbitals"`, `"weak pairs"`, `"triples"`,
    /// `"distant pairs"` and `"domains"`.
    pub source: String,
    /// The correction for it already in the reported energy, in Hartree.
    pub applied: f64,
    /// The magnitude of the error that may remain, in Hartree.
    pub uncertainty: f64,
    /// How `uncertainty` was obtained: `"exact"`, `"measured"` or
    /// `"heuristic"`.
    pub evidence: String,
    /// What was done, in words.
    pub note: String,
}

/// The excited states of a `task.prop = "excitations"` job.
///
/// `energy.total` of the result is the ground state's energy at the job's
/// level — Hartree–Fock, Kohn–Sham or CCSD — and every energy here is an
/// excitation energy measured from it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ExcitationsInfo {
    /// The method: `"CIS"`, `"TDA"`, `"TDHF"`, `"TDDFT"` or `"EOM-CCSD"`.
    pub method: String,
    /// What `energy.total` is on this result, in words.
    pub ground_state: String,
    /// `"singlet"`, `"triplet"` or `"both"`, as requested.
    pub spin: String,
    /// States requested of each spin.
    pub roots: usize,
    /// `"tda"` or `"full"` for a Hartree–Fock or Kohn–Sham reference; absent
    /// for EOM-CCSD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approximation: Option<String>,
    /// The two-electron integral representation the response was evaluated
    /// in: `"dense"` or `"direct"`, or for a factorised EOM-CCSD job
    /// `"df"` or `"cholesky"` (see `factorization`).
    pub integrals: String,
    /// The abelian point group the states' `symmetry` labels belong to (the
    /// largest abelian subgroup of the molecule's); absent when the job did
    /// not ask for labels (`task.irreps`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry_group: Option<String>,
    /// Occupied orbitals excited from.
    pub occupied: usize,
    /// Virtual orbitals excited into.
    pub virtuals: usize,
    /// Core orbitals excluded, for EOM-CCSD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_core: Option<usize>,
    /// The gauge of every transition moment: `"length"`.
    pub gauge: String,
    /// The residual tolerance the states were converged to, in Hartree.
    pub tolerance: f64,
    /// One entry per eigenproblem solved: per spin.
    pub solves: Vec<ExcitationSolve>,
    /// The states, ascending in energy across spins.
    pub states: Vec<ExcitedStateInfo>,
    /// The Thomas–Reiche–Kuhn sum of the singlet spectrum, for a
    /// Hartree–Fock or Kohn–Sham reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sum_rule: Option<SumRuleInfo>,
    /// The CCSD ground state the EOM states are built on, re-measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eom: Option<EomGroundInfo>,
    /// What is and is not known about the error of the excitation energies
    /// against exact ones, as the method states it.
    pub method_error: String,
    /// The numerical error terms of the set of states, for a Hartree–Fock or
    /// Kohn–Sham reference: the eigensolver residual and nothing else. The
    /// result's own `unc` brackets the ground-state energy and carries none
    /// of this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
    /// The broadened spectrum, when `task.excitations.spectrum` asked for one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectrum: Option<SpectrumInfo>,
    /// The three-index factors a factorised EOM-CCSD job's states were
    /// computed from (`engine.fock = "df"` or `engine.cholesky_threshold`).
    /// Additive: absent, key and all, from every job on the dense integrals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factorization: Option<ExcitationFactorization>,
    /// The continuum a solvated excitation job ran in, and how its states
    /// were corrected. Absent from every gas-phase job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvent: Option<ExcitationSolventInfo>,
}

/// The continuum of a solvated excitation job
/// (`qemicore_dft::tddft::solvent`, `qemicore_solv::nonequilibrium`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ExcitationSolventInfo {
    /// `cpcm` or `cosmo`.
    pub model: String,
    /// Static dielectric constant: the ground state's equilibrium.
    pub static_dielectric: f64,
    /// Optical dielectric constant `n²`: the fast polarisation.
    pub optical_dielectric: f64,
    /// Where `n²` came from: `given`, or the named solvent's table.
    pub optical_source: String,
    /// The linear-response kernel: `nonequilibrium`, `equilibrium` or `none`.
    pub kernel: String,
    /// The density of the state-specific terms: `unrelaxed`.
    pub density: String,
    /// The two responses, by name.
    pub responses: Vec<String>,
    /// Why no dielectric-model error is given.
    pub method_error: String,
}

/// The solvent terms of one state of a solvated excitation job, Hartree.
/// The state's own `energy` is the zeroth-order one, `ω⁽⁰⁾`: the response
/// problem on the solvated orbitals in the frozen ground-state field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ExcitedStateSolvent {
    /// `Q_∞ = ½ Tr[ΔP F_∞(ΔP)]`, never positive.
    pub optical: f64,
    /// `Q_s = ½ Tr[ΔP F_s(ΔP)]`, at most `Q_∞`.
    pub statics: f64,
    /// Nonequilibrium vertical absorption `ω⁽⁰⁾ + Q_∞` (ptSS/cLR).
    pub absorption: f64,
    /// The state in equilibrium with the solvent, `ω⁽⁰⁾ + Q_s`.
    pub equilibrium: f64,
    /// Vertical emission from that state, `ω⁽⁰⁾ + 2Q_s − Q_∞`.
    pub emission: f64,
    /// Solvent reorganisation energy `λ = Q_∞ − Q_s`.
    pub reorganisation: f64,
    /// Electrons moved, `⟨X|X⟩ + ⟨Y|Y⟩`.
    pub moved_electrons: f64,
    /// The excitation energy of the matched linear-response state, when a
    /// kernel was solved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_response: Option<f64>,
    /// The amplitude overlap it was matched by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_response_overlap: Option<f64>,
}

/// The factors of a factorised EOM-CCSD job
/// ([`ExcitationsInfo::factorization`]), and what is known about the error
/// they put on an excitation energy. Every estimate here is a heuristic,
/// labelled so; none bounds an eigenvalue.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ExcitationFactorization {
    /// The factors, measured at the ground-state amplitudes: the one set
    /// the CCSD ground state and its excited states were computed from.
    /// Its `error_estimate` is the one budgeted on the correlation energy.
    pub factors: FactorSet,
    /// The factorisation error budgeted on every excitation energy, in
    /// Hartree: the half-width of the factorisation term each state's own
    /// budget carries.
    pub excitation_error: f64,
    /// How much to trust `excitation_error`.
    pub excitation_error_basis: crate::schema::error_term::ConfidenceBasis,
    /// What `excitation_error` is, in the method's own words.
    pub excitation_error_label: String,
    /// Storage the excited-state calculation was admitted for, in bytes;
    /// the factors themselves are additional.
    pub workspace_bytes: u64,
    /// What the factorised route does not compute, in words.
    pub not_computed: String,
}

/// One eigenproblem of an excitation job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ExcitationSolve {
    /// `"singlet"` or `"triplet"`.
    pub spin: String,
    /// The eigensolver, by name.
    pub algorithm: String,
    /// Iterations it took.
    pub iterations: u32,
    /// Operator applications it made.
    pub products: usize,
    /// Subspace restarts, where the solver reports them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restarts: Option<usize>,
    /// Whether the subspace spanned the whole excitation space, so that no
    /// state can be missing; where the solver reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exhaustive: Option<bool>,
}

/// One excited state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ExcitedStateInfo {
    /// `"singlet"` or `"triplet"`.
    pub spin: String,
    /// Excitation energy, in Hartree.
    pub energy: f64,
    /// Excitation energy, in electronvolts.
    pub energy_ev: f64,
    /// Vacuum wavelength of the transition, in nanometres; absent for a
    /// state at or below the reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wavelength_nm: Option<f64>,
    /// Whether the transition from the singlet ground state is
    /// spin-forbidden. Such a state carries no oscillator strength and no
    /// transition moment.
    pub spin_forbidden: bool,
    /// Oscillator strength, dimensionless; absent for a spin-forbidden state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oscillator_strength: Option<f64>,
    /// Transition dipole `⟨0|μ|n⟩` of a linear-response state, `x, y, z`, in
    /// atomic units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_dipole: Option<[f64; 3]>,
    /// The two transition moments of an EOM-CCSD state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_moments: Option<TransitionMoments>,
    /// `⟨X|X⟩` of a linear-response state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_norm: Option<f64>,
    /// `⟨Y|Y⟩` of a linear-response state; zero in the Tamm–Dancoff
    /// approximation. `⟨X|X⟩ − ⟨Y|Y⟩ = 1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_norm: Option<f64>,
    /// Weight of the reference determinant in an EOM-CCSD eigenvector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r0: Option<f64>,
    /// `‖R₁‖² / (‖R₁‖² + ‖R₂‖²)` of an EOM-CCSD state: the fraction of the
    /// excitation that is one-electron.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub singles_weight: Option<f64>,
    /// Residual norm the solve ended with, in Hartree.
    pub residual: f64,
    /// The orbital pairs carrying most of the state, heaviest first;
    /// zero-based orbitals of the reference in energy order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contributions: Vec<ExcitationContribution>,
    /// The largest doubles amplitudes of an EOM-CCSD state.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub doubles: Vec<ExcitationDouble>,
    /// The error terms of an EOM-CCSD state's excitation energy, as the
    /// method emitted them: a heuristic method term, labelled so, and the
    /// convergence residue. On a solvated linear-response job, the state's
    /// eigensolver residual and, where both were computed, the ptSS–LR
    /// spread as a heuristic method term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
    /// The state's solvent terms, on a solvated excitation job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvent: Option<ExcitedStateSolvent>,
    /// The irreducible representation of the state's spatial part, in the
    /// abelian group `excitations.symmetry_group` names: the product of the
    /// irreps of the occupied and the virtual orbital of every pair listed in
    /// `contributions`, when all of them agree. `"?"` when they do not or an
    /// orbital has no label (a mixed degenerate pair of a non-abelian
    /// molecule); absent when the job did not ask (`task.irreps`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<String>,
}

/// One orbital pair's share of an excited state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ExcitationContribution {
    /// The occupied orbital.
    pub occupied: usize,
    /// The virtual orbital.
    pub virtual_orbital: usize,
    /// The excitation amplitude: `X_ia`, or `r_i^a` for EOM-CCSD.
    pub amplitude: f64,
    /// The de-excitation amplitude `Y_ia` of a full linear-response state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deexcitation: Option<f64>,
    /// `X_ia² − Y_ia²` of a linear-response state; the weights of a state
    /// sum to one over all pairs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

/// A doubles amplitude of an EOM-CCSD state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ExcitationDouble {
    /// The occupied orbitals.
    pub occupied: [usize; 2],
    /// The virtual orbitals.
    pub virtual_orbitals: [usize; 2],
    /// `false` for an opposite-spin pair, `true` for a same-spin one, which
    /// only a triplet lists.
    pub same_spin: bool,
    /// The amplitude.
    pub amplitude: f64,
}

/// The dipole transition moments of an EOM-CCSD state. The two are not
/// conjugates of one another: only their product is observable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct TransitionMoments {
    /// `⟨Φ|(1+Λ) μ̄ R|Φ⟩`, `x, y, z`, atomic units.
    pub ground_to_excited: [f64; 3],
    /// `⟨Φ|L μ̄|Φ⟩`, likewise.
    pub excited_to_ground: [f64; 3],
    /// `|ω_left − ω_right|`, in Hartree: how well the left eigenvalue, found
    /// by its own iteration, agrees with the right one.
    pub left_energy_difference: f64,
    /// Overlap of the ground state's left vector with the state; zero when
    /// both are converged.
    pub ground_overlap: f64,
}

/// The Thomas–Reiche–Kuhn sum of a singlet spectrum, length gauge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SumRuleInfo {
    /// `Σ f` over the complete spectrum of the problem in this basis, from
    /// its closed form. Equals the electron count only in a complete basis.
    pub total: f64,
    /// `Σ f` over the states returned.
    pub recovered: f64,
    /// Electrons of the reference.
    pub electrons: usize,
}

/// The CCSD ground state of an EOM-CCSD job, as the excited-state code
/// re-measured it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EomGroundInfo {
    /// Residual norm of the CCSD amplitude equations at the amplitudes the
    /// states are built on, re-evaluated, in Hartree.
    pub amplitude_residual: f64,
    /// The second convergence criterion: largest change of an excitation
    /// energy between iterations, in Hartree.
    pub energy_tolerance: f64,
    /// Iterations of the Λ equations, when transition properties were
    /// computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_iterations: Option<u32>,
    /// Residual norm of the Λ equations at the returned solution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_residual: Option<f64>,
    /// Singles weight below which a state is flagged as having
    /// double-excitation character.
    pub singles_weight_threshold: f64,
}

/// A broadened absorption spectrum: an oscillator-strength density whose
/// integral over all energies is the sum of the oscillator strengths.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SpectrumInfo {
    /// `"gaussian"` or `"lorentzian"`; each line has unit area.
    pub shape: String,
    /// Full width at half maximum, in electronvolts: a display parameter,
    /// not a computed linewidth.
    pub fwhm_ev: f64,
    /// Sample energies, in electronvolts, ascending.
    pub energies_ev: Vec<f64>,
    /// Oscillator-strength density at each sample, per electronvolt.
    pub intensity_per_ev: Vec<f64>,
}

impl CoupledClusterInfo {
    /// Whether the `T₁` diagnostic is above its threshold.
    #[must_use]
    pub fn suspect_reference(&self) -> bool {
        self.t1_diagnostic > self.t1_threshold
    }
}

/// The active space a multireference job ran in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MultireferenceSpace {
    /// Electrons in the active orbitals.
    pub electrons: usize,
    /// Active orbitals.
    pub orbitals: usize,
    /// Doubly occupied orbitals folded into the mean field, the frozen ones
    /// among them.
    pub core_orbitals: usize,
    /// Of those, the lowest orbitals held as the reference supplied them:
    /// never rotated by CASSCF and never excited from by a perturbation
    /// theory.
    pub frozen_core: usize,
    /// How the space was chosen: `"window"`, `"natural"`, `"avas"`,
    /// `"entropy"` or `"uno"`, as `task.active_space.selection`, or `"full"` for a
    /// selected CI with no `task.active_space`, which takes every orbital
    /// above the frozen core.
    pub selection: String,
    /// α electrons of the active sector.
    pub alpha: usize,
    /// β electrons of the active sector.
    pub beta: usize,
}

/// One determinant of an active-space wavefunction and its amplitude.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct LeadingDeterminant {
    /// One character per active orbital, lowest first: `2` doubly occupied,
    /// `a` an α electron, `b` a β electron, `0` empty.
    pub occupation: String,
    /// Its amplitude in the normalised wavefunction.
    pub coefficient: f64,
}

/// The CASSCF calculation of a `CASSCF`, `NEVPT2` or `CASPT2` job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CasscfInfo {
    /// CASSCF total energy, nuclear repulsion included, in Hartree: the sum
    /// of the three components below.
    pub energy_total: f64,
    /// Electronic energy of the closed core alone, in Hartree.
    pub energy_core: f64,
    /// Lowest eigenvalue of the active Hamiltonian, the core's mean field in
    /// its one-body term, in Hartree.
    pub energy_active: f64,
    /// Nuclear repulsion, in Hartree.
    pub energy_nuclear: f64,
    /// Macro-iterations performed.
    pub iterations: u32,
    /// Euclidean norm of the orbital gradient at the returned orbitals, in
    /// Hartree per radian.
    pub gradient_norm: f64,
    /// Smallest eigenvalue of the orbital Hessian there, in Hartree; absent
    /// when the partition leaves no rotation to optimise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowest_curvature: Option<f64>,
    /// Non-redundant orbital rotations optimised.
    pub rotations: usize,
    /// Occupations of the active natural orbitals, between 0 and 2,
    /// descending.
    pub natural_occupations: Vec<f64>,
    /// `⟨S²⟩` of the state the orbitals were optimised for: the lowest state
    /// of the sector, whatever its multiplicity.
    pub spin_squared: f64,
    /// The determinants of largest weight, largest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leading_determinants: Vec<LeadingDeterminant>,
    /// The states of a state average (`method.multireference.states`),
    /// lowest first; empty for a state-specific CASSCF. When present,
    /// `energy_total`, `energy_active` and `natural_occupations` above are
    /// the weighted averages, and `spin_squared` and `leading_determinants`
    /// the lowest state's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<CasscfState>,
    /// A state average's check of the relaxed energy (the states re-solved
    /// at every orbital set): the lowest eigenvalue of its orbital Hessian at
    /// the returned orbitals, in Hartree per radian squared — by central
    /// differences of the exact gradient, or, under the second-order
    /// optimiser, the lowest eigenvalue of the coupled orbital–configuration
    /// Hessian. Absent for a state-specific CASSCF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxed_curvature: Option<f64>,
    /// Saddle points of the relaxed energy the iteration stopped at and left
    /// along the descending mode before returning; absent with
    /// `relaxed_curvature`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saddle_escapes: Option<u32>,
    /// The determinant selection, when the orbitals were optimised for a
    /// selected wavefunction (`method.multireference.selected`). Absent, key
    /// and all, from every other job. When present, `energy_total` above is
    /// the variational energy of the selected space, `E_var`, and
    /// `rotations` counts the active–active rotations too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<SelectedCasscfInfo>,
    /// For each orbital of the active space the optimisation **started** from,
    /// in the order of that space (ascending reference orbital for a window
    /// or a pick), the fraction of it that lies in the optimised active
    /// space: `Σ_u ⟨φ_t(start)|φ_u(optimised)⟩²`, between 0 and 1. One says
    /// the orbital is still in the space, however the active orbitals rotated
    /// among themselves. A canonical virtual orbital is routinely replaced in
    /// part by the correlating one; a value near zero says the optimisation
    /// converged to a space that no longer contains the orbital — the energy
    /// is then that other space's — and the warning `ACTIVE_SPACE_MOVED` is
    /// raised under one tenth. Empty on the factorised routes and for a
    /// selected wavefunction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub start_retained: Vec<f64>,
}

/// The determinant selection of a CASSCF on a selected wavefunction
/// ([`CasscfInfo::selected`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedCasscfInfo {
    /// The selection rule: `"heat-bath"` or `"perturbative"`.
    pub criterion: String,
    /// `ε₁`, the selection threshold, in Hartree.
    pub epsilon1: f64,
    /// `ε₂`, the screen of the second-order sum, in Hartree.
    pub epsilon2: f64,
    /// Whether every selected space was closed under spin flips.
    pub spin_closure: bool,
    /// Determinants in the final space.
    pub dimension: usize,
    /// Determinants in the whole sector, saturating at `u64::MAX`.
    pub sector_dimension: u64,
    /// Whether the final space is the whole sector: the complete active
    /// space.
    pub complete: bool,
    /// Times the space was selected again after the first and grew.
    pub reselections: u32,
    /// Rotations between pairs of active orbitals among the rotations
    /// optimised on the final space; zero when it is the whole sector, for
    /// which they are redundant.
    pub active_rotations: usize,
    /// Residual norm of the final diagonalisation in the selected space, in
    /// Hartree.
    pub residual_norm: f64,
    /// The determinant spaces the orbitals were optimised on, in order.
    pub cycles: Vec<SelectionCycleInfo>,
    /// The second-order correction on the converged orbitals, when it was
    /// evaluated (`perturbative`). A post-correction: not in `energy.total`,
    /// and the orbitals are not stationary for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pt2: Option<SelectedCasscfPt2>,
}

/// One determinant space of a CASSCF on a selected wavefunction
/// ([`SelectedCasscfInfo::cycles`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectionCycleInfo {
    /// Determinants in the space.
    pub dimension: usize,
    /// Determinants the selection added to the space before it.
    pub added: usize,
    /// Orbital rotations optimised on it, the active–active ones included.
    pub rotations: usize,
    /// Total energy at the orbitals the space was selected at, nuclear
    /// repulsion included, in Hartree.
    pub energy_selected: f64,
    /// Total energy at the orbitals converged on the space, in Hartree.
    pub energy_converged: f64,
    /// Macro-iterations taken on it.
    pub iterations: u32,
}

/// The second-order correction of a CASSCF on a selected wavefunction
/// ([`SelectedCasscfInfo::pt2`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedCasscfPt2 {
    /// The Epstein–Nesbet correction over the determinants left out, in
    /// Hartree; zero when the whole sector was selected.
    pub energy_pt2: f64,
    /// `E_var + E_PT2`, nuclear repulsion included, in Hartree. Not
    /// variational, and not what `energy.total` reports.
    pub energy_total: f64,
    /// Distinct external determinants summed over.
    pub external_determinants: usize,
    /// Smallest `|E_var − H_aa|` among them, in Hartree; absent when there
    /// were none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smallest_denominator: Option<f64>,
}

/// One state of a state-averaged CASSCF, in the averaged orbitals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CasscfState {
    /// Its weight in the average, normalised.
    pub weight: f64,
    /// Its total energy, nuclear repulsion included, in Hartree.
    pub energy_total: f64,
    /// Its excitation energy above the lowest state of the average, in
    /// Hartree.
    pub excitation_energy: f64,
    /// `⟨S²⟩` of its vector.
    pub spin_squared: f64,
    /// Its determinants of largest weight, largest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leading_determinants: Vec<LeadingDeterminant>,
}

/// One second-order energy by class of the first-order interacting space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ClassEnergy {
    /// The class by its conventional name, e.g. `"V(0)_ij,ab"`: the
    /// superscript is the change in the number of active electrons, `i, j`
    /// are core and `a, b` external orbitals.
    pub class: String,
    /// Its share of the second-order energy, in Hartree.
    pub energy: f64,
}

/// One line of a multireference baseline: a method and its total energy on
/// one CASSCF state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BaselineEntry {
    /// The method with the options that define its number: `"CASSCF"`,
    /// `"SC-NEVPT2"`, `"PC-NEVPT2"`, `"uncontracted NEVPT2"`,
    /// `"CASPT2 (real shift 0.3)"`.
    pub method: String,
    /// Total energy, nuclear repulsion included, in Hartree.
    pub total: f64,
    /// Second-order energy, in Hartree; zero on the CASSCF line.
    pub correction: f64,
    /// The correction by class; empty on the CASSCF line.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub classes: Vec<ClassEnergy>,
    /// Smallest zeroth-order excitation energy the perturbation couples to,
    /// in Hartree, before any shift; absent on the CASSCF line and when the
    /// perturbation couples to nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smallest_denominator: Option<f64>,
    /// Weight of the reference in the normalised first-order wavefunction,
    /// `1 / (1 + ⟨Ψ₁|Ψ₁⟩)`; absent on the CASSCF line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_weight: Option<f64>,
}

/// A level shift as a CASPT2 calculation applied it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct LevelShiftInfo {
    /// `"none"`, `"real"` or `"imaginary"`.
    pub kind: String,
    /// The shift, in Hartree; zero for `"none"`.
    pub value: f64,
}

/// A regulariser of the CASPT2 diagonal denominators, as a result records
/// it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RegularizerInfo {
    /// `"imaginary_diagonal"`, `"sigma1"` or `"sigma2"`.
    pub kind: String,
    /// The parameter, in Hartree.
    pub value: f64,
}

/// The CASPT2 energy of shifted or regularised equations before the
/// correction for the shift or regulariser, in Hartree.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct UncorrectedEnergy {
    /// `⟨0|H|Ψ̃₁⟩` at the amplitudes found.
    pub correction: f64,
    /// The state's CASSCF energy plus that, nuclear repulsion included.
    pub total: f64,
}

/// One small denominator of a CASPT2 calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SmallDenominator {
    /// The unshifted eigenvalue of the zeroth-order operator, in Hartree.
    pub value: f64,
    /// What its eigenvector contributes to the reported energy, in Hartree.
    pub contribution: f64,
    /// The class holding most of the eigenvector.
    pub class: String,
}

/// How the perturbation theory of a `NEVPT2` or `CASPT2` job was run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PerturbationInfo {
    /// NEVPT2: the contraction `energy.total` reports — `"sc"`, `"pc"` or
    /// `"uc"`. Absent for CASPT2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contraction: Option<String>,
    /// CASPT2: the level shift used. Absent for NEVPT2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<LevelShiftInfo>,
    /// CASPT2: the IPEA shift of the zeroth-order Hamiltonian that ran, in
    /// Hartree; zero unless the job named one
    /// (`method.multireference.ipea_shift`). Absent for NEVPT2, which has
    /// none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ipea_shift: Option<f64>,
    /// CASPT2: the regulariser of the diagonal denominators, when the job
    /// named one (`method.multireference.regularizer`). Additive: absent,
    /// key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regularizer: Option<RegularizerInfo>,
    /// CASPT2 with a level shift or a regulariser: the second-order energy
    /// of the modified equations before its correction, beside the
    /// corrected one the job reports. Absent without either, and on a state
    /// average, whose states each carry their own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncorrected: Option<UncorrectedEnergy>,
    /// The denominator, in Hartree, below which the engine reports a
    /// perturbation expansion as suspect.
    pub small_denominator_threshold: f64,
    /// CASPT2: the coupled denominators under the threshold, smallest
    /// first, as many as the method lists. The factored evaluation finds
    /// only the smallest coupled denominator, so it lists at most one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub small_denominators: Vec<SmallDenominator>,
    /// How the second-order energy was evaluated: `"factored"` or
    /// `"frame"`. Present on every CASPT2 result, and on a NEVPT2 result
    /// whose job named an evaluation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<String>,
    /// CASPT2, factored evaluation: what the iterative solution of the
    /// first-order equations did. Absent for the frame, which diagonalises,
    /// and on a state average, whose states each carry their own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<PerturbationSolve>,
    /// On a state-averaged CASSCF (`method.multireference.states`): each
    /// state of the average corrected on its own in the averaged orbitals,
    /// in the order of `multireference.casscf.states`. `energy.total` and
    /// the baseline table are then the weighted averages of these, and
    /// `small_denominators` lists every state's. Additive: absent, key and
    /// all, from every state-specific job.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<PerturbedState>,
    /// The quasi-degenerate treatment of the averaged states, when the job
    /// asked for it (`method.multireference.multistate = "qd"`). Additive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quasidegenerate: Option<QuasiDegenerateInfo>,
    /// The multi-state CASPT2 treatment of the averaged states, when the
    /// job asked for it (`method.multireference.multistate = "ms"`, `"xms"`
    /// or `"xdw"`). Additive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multistate: Option<MultiStateInfo>,
    /// NEVPT2: how the factored evaluation held its two largest families,
    /// when the job asked for the contracted intermediates
    /// (`method.multireference.intermediates = "contracted"`). Additive:
    /// absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intermediates: Option<String>,
}

/// Multi-state CASPT2 over the states of a state average
/// ([`PerturbationInfo::multistate`]): the references, the effective
/// Hamiltonian over them, its eigenvalues and eigenvectors. Total energies,
/// nuclear repulsion included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MultiStateInfo {
    /// The method with the options that define its numbers, as the library
    /// labels it: `"MS-CASPT2 …"`, `"XMS-CASPT2 …"` or
    /// `"XDW-CASPT2 (exponent ζ) …"`.
    pub method: String,
    /// `"ms"`, `"xms"` or `"xdw"`.
    pub variant: String,
    /// `xdw`: the exponent `ζ` of the dynamical weights, in `Eh⁻²`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exponent: Option<f64>,
    /// CAS energies of the model space's eigenstates, ascending, in the
    /// order of `casscf.states`.
    pub cas_energies: Vec<f64>,
    /// The references in columns over those eigenstates:
    /// `rotation[i][k]` is CAS state `i`'s coefficient in reference `k`.
    /// The identity for `ms`; for `xms` and `xdw` the rotation that
    /// diagonalises the state-averaged Fock operator in the model space.
    pub rotation: Vec<Vec<f64>>,
    /// `xdw`: the weights `ω`, row `k` the mixture of the references'
    /// densities reference `k`'s Fock operator is built from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<Vec<f64>>>,
    /// CASPT2 on each reference, its total: the diagonal of the effective
    /// Hamiltonian. For `ms` each state's own CASPT2 total.
    pub diagonal: Vec<f64>,
    /// The effective Hamiltonian over the references, symmetrised as
    /// `½(H + Hᵀ)`, Hartree.
    pub effective_hamiltonian: Vec<Vec<f64>>,
    /// Largest `|H_ab − H_ba|` before it was symmetrised, Hartree: how much
    /// the choice of symmetrisation can matter.
    pub asymmetry: f64,
    /// Its eigenvalues, ascending: the multi-state energies.
    pub energies: Vec<f64>,
    /// Its eigenvectors in columns over the CAS eigenstates: `mixing[i][k]`
    /// is CAS state `i`'s coefficient in multi-state function `k`.
    pub mixing: Vec<Vec<f64>>,
}

/// Quasi-degenerate strongly contracted NEVPT2 over the states of a state
/// average: the effective Hamiltonian over the averaged CAS states, its
/// eigenvalues and eigenvectors. Total energies, nuclear repulsion included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QuasiDegenerateInfo {
    /// What was coupled and how: `"QD-NEVPT2 (strongly contracted, Van Vleck)"`,
    /// or `"QD-NEVPT2 (partially contracted, Van Vleck)"` when the job named
    /// `method.multireference.contraction = "pc"`.
    pub method: String,
    /// Each state's own SC-NEVPT2 total (PC-NEVPT2 for the partially
    /// contracted treatment), the effective Hamiltonian's diagonal, in the
    /// order of `casscf.states`.
    pub diagonal: Vec<f64>,
    /// The effective Hamiltonian, symmetric, rows and columns in the order of
    /// `casscf.states`, Hartree.
    pub effective_hamiltonian: Vec<Vec<f64>>,
    /// Its eigenvalues, ascending: the QD-NEVPT2 energies.
    pub energies: Vec<f64>,
    /// Its eigenvectors in columns: `mixing[i][k]` is CAS state `i`'s
    /// coefficient in QD state `k`.
    pub mixing: Vec<Vec<f64>>,
}

/// One state of a state average, corrected by the perturbation theory of a
/// `NEVPT2` or `CASPT2` job ([`PerturbationInfo::states`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PerturbedState {
    /// Its normalised weight in the average.
    pub weight: f64,
    /// Its total energy by the line `multireference.reported` names, in
    /// Hartree, nuclear repulsion included.
    pub total: f64,
    /// `total` less that of the first state, in Hartree.
    pub excitation_energy: f64,
    /// Its baseline: CASSCF (the state's own energy in the averaged
    /// orbitals), then each theory evaluated on it.
    pub baseline: Vec<BaselineEntry>,
    /// CASPT2: its coupled denominators under the threshold, smallest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub small_denominators: Vec<SmallDenominator>,
    /// CASPT2, factored evaluation: what its first-order equations did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<PerturbationSolve>,
    /// CASPT2 with a level shift or a regulariser: its energy before the
    /// correction for the shift or regulariser.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncorrected: Option<UncorrectedEnergy>,
}

/// The iterations of a factored CASPT2 evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PerturbationSolve {
    /// Unknowns of the first-order equations.
    pub unknowns: usize,
    /// Conjugate-gradient iterations taken.
    pub iterations: usize,
    /// Residual norm at the amplitudes used, relative to the norm of the
    /// right-hand side.
    pub residual: f64,
    /// The relative residual the equations were converged to. The energy's
    /// error is of second order in it.
    pub tolerance: f64,
    /// Lanczos steps of the search for the smallest coupled denominator.
    pub denominator_iterations: usize,
    /// Residual of the Ritz vector that denominator belongs to, in Hartree.
    pub denominator_residual: f64,
}

/// The selected configuration interaction of an `SCI` job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedCiInfo {
    /// The selection rule: `"heat-bath"` or `"perturbative"`.
    pub criterion: String,
    /// `ε₁`, the selection threshold, in Hartree.
    pub epsilon1: f64,
    /// `ε₂`, the screen of the perturbative sum, in Hartree.
    pub epsilon2: f64,
    /// Variational energy of the selected space, nuclear repulsion included,
    /// in Hartree.
    pub energy_variational: f64,
    /// The Epstein–Nesbet second-order correction over the determinants left
    /// out, in Hartree; zero when the whole sector was selected.
    pub energy_pt2: f64,
    /// `energy_variational + energy_pt2`, in Hartree: what `energy.total`
    /// reports. Not variational unless the correction is zero.
    pub energy_total: f64,
    /// Determinants in the diagonalised space at each selection iteration,
    /// the starting space first.
    pub dimensions: Vec<usize>,
    /// Determinants in the whole sector, saturating at `u64::MAX`.
    pub sector_dimension: u64,
    /// Whether every determinant of the sector was selected.
    pub complete: bool,
    /// Distinct external determinants the perturbative stage summed over.
    pub external_determinants: usize,
    /// Smallest `|E_var − H_aa|` among them, in Hartree; absent when there
    /// were none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smallest_denominator: Option<f64>,
    /// `⟨S²⟩` of the variational state. A selected space is not closed under
    /// spin flips, so this need not be an eigenvalue.
    pub spin_squared: f64,
    /// Occupations of the variational state's natural orbitals, between 0
    /// and 2, descending.
    pub natural_occupations: Vec<f64>,
    /// Residual norm of the final diagonalisation, in Hartree.
    pub residual_norm: f64,
    /// Total energies, nuclear repulsion included, the final diagonalisation
    /// met *below* the returned state for vectors the start does not
    /// overlap. Empty means none was met, not that none exists.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub states_below: Vec<f64>,
    /// The determinants of largest weight, largest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leading_determinants: Vec<LeadingDeterminant>,
    /// How the perturbative stage was evaluated, when the job asked for
    /// batches (`method.multireference.pt2_batch`) or a sampled tail
    /// (`pt2_tail`). Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pt2: Option<SelectedCiPt2>,
    /// What closing the space under spin flips added, when the job asked
    /// for it (`method.multireference.spin_closure`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_closure: Option<SelectedCiClosure>,
    /// The ladder of calculations and the line through them, when the job
    /// asked for one (`method.multireference.extrapolate`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extrapolation: Option<SelectedCiExtrapolation>,
}

/// How the perturbative stage of a selected CI was evaluated
/// ([`SelectedCiInfo::pt2`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedCiPt2 {
    /// Most external determinants a batch held, as asked; absent when the
    /// deterministic sum was not batched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<u64>,
    /// Batches the deterministic sum was evaluated in; zero when the whole
    /// sector was selected.
    pub batches: usize,
    /// Expansions of the selected space that sum took, those of batches
    /// that proved too large and were divided included.
    pub passes: usize,
    /// The sampled tail, when the job asked for one and the selected space
    /// left determinants out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail: Option<SelectedCiTail>,
}

/// The sampled part of a semistochastic second-order energy
/// ([`SelectedCiPt2::tail`]). `energy_pt2` of the block is
/// `deterministic + correction`, uncertain by `standard_error`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedCiTail {
    /// The deterministic part: the sum screened at `epsilon_deterministic`,
    /// in Hartree.
    pub deterministic: f64,
    /// The sampled part: the mean over the samples of the difference
    /// between the sum screened at `ε₂` and at `ε_d`, in Hartree.
    pub correction: f64,
    /// One standard error of that mean, in Hartree; not an interval.
    pub standard_error: f64,
    /// The seed the samples were drawn from.
    pub seed: u64,
    /// Samples averaged.
    pub samples: usize,
    /// Determinants drawn per sample.
    pub draws: usize,
    /// `ε_d`, the screen of the deterministic part, in Hartree.
    pub epsilon_deterministic: f64,
    /// Most distinct external determinants one sample reached.
    pub largest_sample: usize,
}

/// What a spin closure added to a selected space
/// ([`SelectedCiInfo::spin_closure`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedCiClosure {
    /// Determinants in the space only because it was closed: partners of
    /// starting and selected determinants that the criterion did not
    /// select.
    pub closure_determinants: usize,
}

/// One calculation of an extrapolation ladder, energies in Hartree with the
/// nuclear repulsion included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedCiRung {
    /// Its selection threshold `ε₁`.
    pub epsilon1: f64,
    /// Determinants it selected.
    pub dimension: usize,
    /// Its variational energy.
    pub energy_variational: f64,
    /// Its second-order correction.
    pub energy_pt2: f64,
    /// Their sum.
    pub energy_total: f64,
}

/// A straight-line extrapolation of `E_var + E_PT2` against `E_PT2` over a
/// ladder of selection thresholds ([`SelectedCiInfo::extrapolation`]). A
/// fit, not a bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedCiExtrapolation {
    /// The intercept: the fitted total at `E_PT2 = 0`, nuclear repulsion
    /// included, in Hartree. Not `energy.total`.
    pub energy: f64,
    /// The slope of the total against the correction, dimensionless.
    pub slope: f64,
    /// The calculations, in the order of the thresholds given.
    pub rungs: Vec<SelectedCiRung>,
    /// The corrections of the rungs, ascending — the most negative first.
    pub corrections: Vec<f64>,
    /// The residual of each rung, its total less the line's, in the order
    /// of `corrections`, in Hartree. Zero to rounding with two rungs,
    /// whatever the quality of the extrapolation.
    pub residuals: Vec<f64>,
    /// Root mean square of the residuals.
    pub residual_rms: f64,
    /// Largest magnitude among them.
    pub residual_max: f64,
    /// The intercept less the total of the rung whose correction is
    /// smallest in magnitude: how far the line was followed beyond the
    /// data, in Hartree.
    pub distance: f64,
    /// What the line assumes and where it was measured to be weak.
    pub note: String,
}

/// What a multireference calculation did beyond the number it reports.
///
/// The block of a `CASSCF`, `NEVPT2`, `CASPT2` or `SCI` job, beside
/// [`CalcResult::coupled_cluster`] for the single-reference family and
/// instead of [`CalcResult::correlation`], whose members are MP2 quantities.
/// Every energy in it is a total energy with the nuclear repulsion included
/// unless its own documentation says otherwise.
///
/// [`Energies::total`] is the energy of the method requested —
/// [`MultireferenceInfo::reported`] names which line that is — and
/// [`Energies::correlation`] is that total less [`Energies::scf`], the
/// Hartree–Fock energy of the job's own reference: negative for every
/// variational method here, and for CASSCF the static correlation and
/// orbital relaxation the active space recovers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MultireferenceInfo {
    /// The method that ran: `"CASSCF"`, `"NEVPT2"`, `"CASPT2"` or `"SCI"`,
    /// or `"CASCI"` (the ECP routes' `ECP-CASCI`, with no CASSCF record).
    pub method: String,
    /// Which energy `energy.total` is: the baseline line's own label
    /// (`"CASSCF"`, `"PC-NEVPT2"`, `"CASPT2 (imaginary shift 0.2)"`), `"CASCI"`
    /// for a CASCI or, for selected CI, `"SCI E_var + E_PT2"`.
    pub reported: String,
    /// The active space the calculation ran in.
    pub space: MultireferenceSpace,
    /// `S(S + 1)` of the multiplicity the job asked for (`mol.mult`).
    pub spin_squared_expected: f64,
    /// `|E_det − E_SCF|` over the electronic energies, in Hartree: the
    /// reference determinant's energy recomputed from the active-space
    /// Hamiltonian the method started in against the one the SCF reported.
    /// For the `uno` selection alone the determinant is not the SCF's — the
    /// orbitals are natural orbitals of a UHF density — and the comparison
    /// is the one [`UnoSelectionInfo::determinant_energy`] states.
    pub reference_energy_deviation: f64,
    /// The CASSCF calculation; absent for selected CI and CASCI, which keep
    /// the reference's (or the selection rule's) orbitals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub casscf: Option<CasscfInfo>,
    /// The baseline table of a `NEVPT2` or `CASPT2` job: CASSCF first, then
    /// each theory evaluated on that state. Empty for the other two methods.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baseline: Vec<BaselineEntry>,
    /// How the perturbation theory was run, for `NEVPT2` and `CASPT2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perturbation: Option<PerturbationInfo>,
    /// The selected CI, for `SCI`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_ci: Option<SelectedCiInfo>,
    /// Roundoff removed from the permutational symmetry of the transformed
    /// integrals. Additive: present only when an array was replaced by the
    /// mean of its permutation images, so a job in which none was is the
    /// bytes it was before the member existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integral_symmetry: Option<IntegralSymmetryInfo>,
    /// The three-index factors a factorised `CASSCF`, `NEVPT2`, `CASPT2` or
    /// `SCI` job was computed from. Additive: absent, key and all, from every job
    /// on the dense integrals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factorization: Option<MultireferenceFactorization>,
    /// Which orbitals a `natural` or `entropy` selection took, and the CASCI
    /// energy in them. A learned active-space selector was retrained on it
    /// until that selector was removed (2026-11-18); nothing in this build
    /// reads it back. Additive: present only for those two rules
    /// on a closed-shell reference, so every other job is the bytes it was
    /// before the member existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_space: Option<SelectedSpaceInfo>,
    /// The pair-density functional energies of an `MC-PDFT` job. Additive:
    /// absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdft: Option<PairDensityInfo>,
    /// What the `uno` selection found: the UHF determinant, its natural
    /// occupations and the determinant the reference check was made on.
    /// Additive: absent, key and all, from every job that does not name the
    /// rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uno: Option<UnoSelectionInfo>,
}

/// The `uno` active-space selection of a job
/// ([`MultireferenceInfo::uno`]): the unrestricted Hartree–Fock determinant
/// the rule converged, the natural occupations of its charge density, and
/// the determinant [`MultireferenceInfo::reference_energy_deviation`] was
/// measured on. Energies in Hartree, nuclear repulsion included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct UnoSelectionInfo {
    /// The distance from an empty or a full orbital at or above which a
    /// natural orbital was taken as active.
    pub threshold: f64,
    /// Natural occupations of the UHF charge density, descending, one per
    /// molecular orbital: the core is the leading run above
    /// `2 − threshold`, the active orbitals the ones that follow it down to
    /// `threshold`.
    pub occupations: Vec<f64>,
    /// Total energy of the UHF determinant.
    pub uhf_energy: f64,
    /// `⟨S²⟩` of the UHF determinant; zero for one that kept spin symmetry.
    pub uhf_spin_squared: f64,
    /// Iterations of the UHF, every restart after a followed instability
    /// included.
    pub uhf_iterations: u32,
    /// How many times an instability was followed to reach the determinant.
    pub stability_follows: u32,
    /// Lowest eigenvalue the stability analysis of the final determinant
    /// returned over the classes the job's settings examine.
    pub stability_lowest_eigenvalue: f64,
    /// Total energy of the determinant with the core and the most occupied
    /// half of the active natural orbitals doubly occupied: what the CASSCF
    /// starts from. It is not the SCF energy — natural orbitals of a
    /// symmetry-broken UHF density mix the occupied and virtual orbitals of
    /// the restricted reference — so for this rule
    /// `reference_energy_deviation` is the difference between this energy
    /// contracted from the atomic-orbital integrals and the same
    /// determinant's energy in the active-space Hamiltonian, not a
    /// difference from `energy.scf`.
    pub determinant_energy: f64,
    /// `Σ min(n, 2 − n)` over the orbitals left out of the space: the
    /// electrons they hold away from an integer filling.
    pub excluded_electrons: f64,
    /// The smallest distance from 0 or 2 among the active occupations: the
    /// orbital the space could most easily do without.
    pub least_active: f64,
    /// The CASCI energy in the natural orbitals before CASSCF moved them:
    /// its first macro-iteration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub casci_energy: Option<f64>,
}

/// Multiconfiguration pair-density functional theory on a CASSCF
/// wavefunction ([`MultireferenceInfo::pdft`]). Energies in Hartree, nuclear
/// repulsion included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PairDensityInfo {
    /// The on-top functional that was integrated: `"tPBE"`, `"ftBLYP"`, ….
    /// For a hybrid name such as `"tPBE0"` this is the functional under it.
    pub functional: String,
    /// The name the job gave (`method.multireference.on_top`), canonically
    /// spelled.
    pub on_top: String,
    /// `λ` of `energy = λ E_CASSCF + (1 − λ) E_PDFT`; zero for plain MC-PDFT.
    pub lambda: f64,
    /// The quadrature the on-top functional was integrated on.
    pub grid: QuadratureGrid,
    /// One entry for a state-specific CASSCF; one per state of a state
    /// average, in the order of `casscf.states`, each from its own densities
    /// in the shared orbitals. The states do not interact through the
    /// functional.
    pub states: Vec<PairDensityState>,
    /// What the error budget does not estimate, in words.
    pub not_estimated: String,
}

/// The pair-density energy of one state ([`PairDensityInfo::states`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PairDensityState {
    /// Its normalised weight in a state average; one for a state-specific
    /// CASSCF.
    pub weight: f64,
    /// The energy the job reports for the state:
    /// `λ E_CASSCF + (1 − λ) E_PDFT`.
    pub energy: f64,
    /// `energy` less that of the first state.
    pub excitation_energy: f64,
    /// `E_PDFT`: the classical energy plus the on-top energy.
    pub energy_pdft: f64,
    /// The state's CASSCF energy in the same orbitals.
    pub energy_casscf: f64,
    /// The on-top functional's energy.
    pub on_top_energy: f64,
    /// Nuclear repulsion plus the one-electron and classical Coulomb
    /// energies of the state's density.
    pub classical_energy: f64,
    /// The quadrature's integral of the density: the electron count.
    pub grid_electrons: f64,
}

/// The orbitals a `natural` or `entropy` selection took
/// ([`MultireferenceInfo::selected_space`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedSpaceInfo {
    /// The active orbitals, ascending, as indices into the orbitals the rule
    /// ranked: the MP2 natural orbitals of the reference, occupied block
    /// first, each block by decreasing occupation.
    pub orbitals: Vec<usize>,
    /// The CASCI energy in those orbitals before CASSCF moved them — its
    /// first macro-iteration — total with the nuclear repulsion, in Hartree.
    /// Absent for selected CI, which ran no complete CI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub casci_energy: Option<f64>,
}

/// The factors of a factorised multireference job
/// ([`MultireferenceInfo::factorization`]), and what is known about their
/// error. Every estimate here is a heuristic, labelled so; none bounds the
/// energy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MultireferenceFactorization {
    /// What the factors stand for in this job: every two-electron term of
    /// the Hamiltonian, the reference check included.
    pub hamiltonian: String,
    /// The factors the core's mean field, the active Hamiltonian, the
    /// orbital gradient and Hessian were built from.
    pub mean_field: FactorSet,
    /// The second set, when the labelled integrals of the perturbation
    /// theory were read from one (`engine.auxiliary_correlation`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation: Option<FactorSet>,
    /// How far the reference determinant's energy in the factorised
    /// Hamiltonian may lie from the SCF's before the job is refused, in
    /// Hartree: the dense route's tolerance, plus the factors' own error
    /// estimate where the SCF ran on other integrals than the factors.
    pub reference_energy_tolerance: f64,
}

/// One set of three-index factors and its error measure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FactorSet {
    /// `"cholesky"` or `"density_fitting"`.
    pub kind: String,
    /// Vectors contracted.
    pub vectors: usize,
    /// Cholesky: the threshold asked for, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// Cholesky: the largest remaining diagonal, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    /// Density fitting: the auxiliary basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<String>,
    /// Density fitting: auxiliary functions the basis offered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary_offered: Option<usize>,
    /// Cholesky: a bound on the error of an integral among the orbitals, in
    /// Hartree, under the decomposition's positive-semidefinite-residual
    /// premise. A bound on integrals, not on the energy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integral_bound: Option<f64>,
    /// The factorisation error budgeted on the energy, in Hartree: one term
    /// of the error budget.
    pub error_estimate: f64,
    /// How much to trust `error_estimate`.
    pub error_basis: crate::schema::error_term::ConfidenceBasis,
    /// What `error_estimate` is, in the method's own words.
    pub error_label: String,
}

/// A term a model does not contain, stated on the result rather than left
/// to be inferred from its absence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Exclusion {
    /// The term is in no number this result reports.
    Excluded,
    /// The term is in no total this result reports, and is reported on its
    /// own beside them (SMD's `G_CDS`, in `solvation.smd`).
    Separate,
    /// The term is in the reported energy, and its parts are in the model's
    /// own block (the SCCS cavitation and pressure–volume terms, in
    /// `solvation.sccs`).
    Included,
}

/// Which state of the molecule the result's [`Energies`] describe, when a job
/// computed more than one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ReportedEnergy {
    /// `energy.total` and `energy.scf` are the energy of the solute in the
    /// continuum, reaction-field energy included; the gas-phase energy is in
    /// [`SolvationInfo::energy_gas`].
    Solvated,
    /// A correlated job (MP2, CCSD, CCSD(T)) in the continuum, in the PTE
    /// scheme: `energy.scf` is the Hartree–Fock energy of the solute in the
    /// continuum, reaction-field energy included, and `energy.total` adds the
    /// correlation energy computed on those solvated orbitals in the
    /// Hamiltonian that holds the reference's reaction field, held fixed —
    /// the correlated density does not polarise the continuum. Every energy of
    /// this block (`energy_solvated`, `energy_gas`, the free energies) is the
    /// reference's.
    SolvatedCorrelated,
}

/// What an implicit-solvent job computed: the model, the cavity, the two
/// energies its electrostatic solvation free energy is the difference of, and
/// the state of the reaction field at convergence.
///
/// Lengths in Bohr, energies in Hartree, charges in elementary charges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SolvationInfo {
    /// The conductor-like model that ran: `"cpcm"` or `"cosmo"`.
    pub model: String,
    /// Static dielectric constant of the solvent, as given.
    pub dielectric: f64,
    /// The model's scale factor `f(ε)`: `(ε − 1)/ε` for C-PCM,
    /// `(ε − 1)/(ε + ½)` for COSMO.
    pub screening_factor: f64,
    /// Factor applied to every van der Waals radius of the cavity.
    pub radius_scale: f64,
    /// Subdivision frequency of the icosahedral rule on each sphere.
    pub frequency: u32,
    /// Surface elements kept after the smooth switching.
    pub surface_elements: usize,
    /// Cavity surface area, in Bohr².
    pub cavity_area: f64,
    /// Cavity volume, in Bohr³.
    pub cavity_volume: f64,
    /// Which number [`CalcResult::energy`] is.
    pub energy_reported: ReportedEnergy,
    /// Total energy of the self-consistent field converged in the continuum,
    /// reaction-field energy included: the result's `energy.scf`.
    pub energy_solvated: f64,
    /// Total energy of the gas-phase self-consistent field, converged in the
    /// same job at the same level, geometry and settings.
    pub energy_gas: f64,
    /// Iterations the gas-phase field took.
    pub gas_iterations: u32,
    /// The gas-phase field's final residual.
    pub gas_residual: f64,
    /// Electrostatic solvation free energy, `energy_solvated − energy_gas`:
    /// the reaction-field energy plus the cost of distorting the solute.
    pub free_energy_electrostatic: f64,
    /// Reaction-field energy `½ Σ q_k V_k` at the converged density: the term
    /// the solvated energy contains. Not the solvation free energy.
    pub reaction_field_energy: f64,
    /// Sum of the surface charges.
    pub surface_charge: f64,
    /// `−f(ε)` times the solute's net charge: what Gauss's law gives when no
    /// density lies outside the cavity.
    pub ideal_surface_charge: f64,
    /// `surface_charge − ideal_surface_charge`: the charge the electron
    /// density's tail outside the cavity leaves unscreened. No
    /// outlying-charge correction is applied for it.
    pub gauss_defect: f64,
    /// Cavitation, dispersion and repulsion: C-PCM and COSMO are
    /// electrostatic models and define no such terms (`excluded`); SMD's
    /// `G_CDS` is reported in [`SolvationInfo::smd`] and in no total
    /// (`separate`).
    pub non_electrostatic: Exclusion,
    /// What an SMD job adds: the CDS term per atom, the solvation free
    /// energy, the solvent and the deviation from the paper's protocol.
    /// Absent from every C-PCM and COSMO result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smd: Option<SmdInfo>,
    /// The named solvent the dielectric constant (or SMD's descriptors) came
    /// from, as the Minnesota Solvent Descriptor Database names it. Absent
    /// for a solvent given by numbers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvent_name: Option<String>,
    /// The surface solver, when `method.continuum.solver` chose one other
    /// than the dense default, and what its solve at the converged density
    /// did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<SurfaceSolverInfo>,
    /// The IEF-PCM double-layer diagonal, when not the row-sum default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ief_diagonal: Option<String>,
    /// The solvation certificate, when `method.continuum.certificate` asked
    /// for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certificate: Option<SolvationCertificateInfo>,
    /// The outlying-charge correction, when `method.continuum.outlying`
    /// asked for it. Reported beside the uncorrected energy, never in it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outlying: Option<OutlyingChargeInfo>,
    /// The conductor-limit surface and its σ-profile, when
    /// `method.continuum.conductor` asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductor: Option<ConductorSurfaceInfo>,
    /// The learned residual correction of SMD's solvation free energy, when
    /// `method.continuum.correction` asked for it: a corrected value with its
    /// calibrated interval, or SMD's own value with the base model's
    /// interval where the query is outside the model's domain. Reported
    /// beside [`SmdInfo::free_energy_solvation`], never in the energy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrected: Option<SolvationCorrectedInfo>,
    /// What a molecular SCCS job (`method.continuum.sccs`) adds: the
    /// density continuum's decomposition, its box and the solve's estimate.
    /// Such a job has no spheres or surface elements: its `radius_scale`,
    /// `frequency` and `surface_elements` are zero, `cavity_area` and
    /// `cavity_volume` are the quantum surface and volume, and
    /// `reaction_field_energy` is the electrostatic term. Absent from every
    /// other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sccs: Option<SccsSolvationInfo>,
}

/// The molecular SCCS continuum of a solvated job
/// ([`SolvationInfo::sccs`]). Energies in Hartree, lengths in Bohr.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SccsSolvationInfo {
    /// The parameter set the model started from.
    pub preset: String,
    /// `ρ_min`, electrons/Bohr³.
    pub rho_min: f64,
    /// `ρ_max`, electrons/Bohr³.
    pub rho_max: f64,
    /// Surface tension, dyn/cm.
    pub surface_tension_dyn_cm: f64,
    /// Pressure, GPa.
    pub pressure_gpa: f64,
    /// Electrostatic term `E_el` at the converged density.
    pub electrostatic: f64,
    /// `γ S`.
    pub cavitation: f64,
    /// `β V`.
    pub pressure_volume: f64,
    /// The sum: the term the solvated SCF energy contains.
    pub total: f64,
    /// Quantum surface, Bohr².
    pub surface: f64,
    /// Quantum volume, Bohr³.
    pub volume: f64,
    /// Estimate of what `electrostatic` misses of the converged solve.
    pub poisson_error: f64,
    /// Iterations of the solve.
    pub iterations: u32,
    /// Whether the solve reached its tolerance.
    pub converged: bool,
    /// The polarisation charge the reaction potential decays as.
    pub polarisation_charge: f64,
    /// The solute's net charge.
    pub solute_charge: f64,
    /// Electrons outside the cavity, `∫ρ(1 − ϑ)`.
    pub outlying_electrons: f64,
    /// Largest electron density on the faces of the box: the margin is
    /// adequate while this is well below `rho_min`.
    pub face_density: f64,
    /// Grid spacing, Bohr.
    pub spacing: f64,
    /// Margin, Bohr.
    pub margin: f64,
    /// Points of the box along each axis.
    pub dims: [usize; 3],
    /// Points where the vacuum potential was evaluated.
    pub sites: usize,
}

/// The learned residual correction of an SMD solvation free energy
/// ([`SolvationInfo::corrected`]): a Gaussian process on 25 features of the
/// job's own SMD calculation (`qemicore_solv::residual_features`), trained
/// against experiment, with a split-conformal interval calibrated on
/// held-out functional-group families (`qemicore_uq::learned::residual`).
/// Every energy is in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SolvationCorrectedInfo {
    /// The model's identifier, as `method.continuum.correction.model` names
    /// it.
    pub model: String,
    /// The content hash of the stored model.
    pub model_hash: String,
    /// SMD's own `ΔG_S`, the value the correction is added to: equal to
    /// [`SmdInfo::free_energy_solvation`].
    pub base: f64,
    /// The reported solvation free energy: `base + correction` in the
    /// domain, `base` outside it.
    pub value: f64,
    /// Lower end of the interval for the experimental value.
    pub lower: f64,
    /// Upper end of that interval.
    pub upper: f64,
    /// The interval's nominal marginal coverage.
    pub coverage: f64,
    /// Whether the correction was applied (every domain check passed).
    pub applied: bool,
    /// The model's correction at this query, less its training bias; added
    /// to `base` only when applied.
    pub correction: f64,
    /// The Gaussian process's own predictive standard deviation: reported,
    /// never used as the interval.
    pub gp_sigma: f64,
    /// The domain checks.
    pub domain: SolvationCorrectionDomain,
    /// The calibrated method term of `value` against experiment: the
    /// correction's interval in the domain; out of it, the base model's
    /// interval, its status out-of-domain. It replaces SMD's method error
    /// for this quantity only; the job's budget, which is about the energy,
    /// does not carry it.
    pub error_term: ErrorTerm,
    /// The 25 features, in `qemicore_solv::residual_features::NAMES` order
    /// (kcal/mol, Å², Å³ and counts).
    pub features: Vec<f64>,
}

/// The domain checks of a residual correction
/// ([`SolvationCorrectedInfo::domain`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SolvationCorrectionDomain {
    /// Whether every check passed.
    pub in_domain: bool,
    /// Elements (Z) absent from every training and calibration record.
    pub unseen_elements: Vec<u32>,
    /// Features outside their admitted range.
    pub out_of_range: Vec<String>,
    /// The process's unexplained-variance fraction at the query.
    pub variance_fraction: f64,
    /// The calibration envelope on it.
    pub threshold: f64,
    /// One sentence per failed check.
    pub reasons: Vec<String>,
}

/// The surface solver of a solvated job ([`SolvationInfo::solver`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SurfaceSolverInfo {
    /// `automatic` or `krylov`.
    pub solver: String,
    /// Whether the surface equation was solved iteratively: `automatic`
    /// below the dense ceiling is the dense path, to the bit.
    pub iterative: bool,
    /// The iterative solver's relative residual target.
    pub tolerance: f64,
    /// Iterations allowed per solve.
    pub max_iterations: usize,
    /// GMRES restart length.
    pub restart: usize,
    /// Iterations of the solve at the converged density, summed over the
    /// solves behind one set of charges; absent on the dense path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<usize>,
    /// The largest true relative residual of those solves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_residual: Option<f64>,
    /// First-order energy error of the charges, Hartree: a bound for C-PCM
    /// and COSMO, an estimate for IEF-PCM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_error: Option<f64>,
}

/// The first-order solvation certificate of a solvated job
/// (`qemicore_solv::sensitivity`): the derivatives of the solvation free
/// energy with respect to every cavity radius and the dielectric constant
/// on the converged density, and the standard uncertainty they imply under
/// a stated, heuristic uncertainty model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SolvationCertificateInfo {
    /// `cpcm`, `cosmo`, `smd/iefpcm` or `smd/cpcm`.
    pub model: String,
    /// First-order standard uncertainty of the solvation free energy from
    /// the radius parameters, combined in quadrature, Hartree.
    pub sigma: f64,
    /// With the secant check, the same combination of the secant effects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secant_sigma: Option<f64>,
    /// `∂ΔG/∂ε`, Hartree.
    pub dielectric_derivative: f64,
    /// `∂ΔG/∂s` with respect to the van der Waals scale factor, Hartree; a
    /// C-PCM or COSMO cavity only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_derivative: Option<f64>,
    /// Relative standard uncertainty of a tabulated radius.
    pub relative_sigma: f64,
    /// Relative standard uncertainty of a fallback radius.
    pub fallback_relative_sigma: f64,
    /// `per_element` or `per_atom`.
    pub grouping: String,
    /// The parameters, in order of first appearance.
    pub parameters: Vec<CertificateParameter>,
    /// Per atom, in atom order.
    pub atoms: Vec<CertificateAtom>,
}

/// One parameter of a solvation certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CertificateParameter {
    /// Identity, shared by species computed with the same model and grouping.
    pub id: String,
    /// `electrostatic_radius`, `cds_radius` or `cds_tension`.
    pub kind: String,
    /// What it is, in words.
    pub description: String,
    /// The atoms it acts on, zero-based.
    pub atoms: Vec<usize>,
    /// Its value: a radius in Bohr or a surface tension in cal mol⁻¹ Å⁻².
    pub value: f64,
    /// Its standard uncertainty, same units.
    pub sigma: f64,
    /// `∂ΔG/∂p`, Hartree per unit.
    pub sensitivity: f64,
    /// `sensitivity × sigma`, Hartree, signed.
    pub effect: f64,
    /// With the secant check, the secant slope, Hartree per unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secant: Option<f64>,
}

/// One atom of a solvation certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CertificateAtom {
    /// Atomic number.
    pub z: u32,
    /// Where its radii came from (`van-der-waals`, `smd-table-3`,
    /// `smd-eq-16`, `fallback`, `smd18`).
    pub source: String,
    /// Electrostatic sphere radius, Bohr.
    pub radius: f64,
    /// `∂ΔG/∂ρ` of that sphere, Hartree per Bohr.
    pub electrostatic: f64,
    /// CDS sphere radius, Bohr (SMD only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cds_radius: Option<f64>,
    /// `∂G_CDS/∂R` of the CDS sphere, Hartree per Bohr (SMD only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cds: Option<f64>,
    /// Relative standard uncertainty applied to its electrostatic radius.
    pub relative_sigma: f64,
}

/// The outlying-charge correction of a solvated job
/// (`qemicore_solv::outlying`), evaluated after convergence on the
/// converged density: not self-consistent, and never added to
/// `energy.total`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct OutlyingChargeInfo {
    /// The scheme, in words.
    pub scheme: String,
    /// The response's monopole factor `f(ε)`.
    pub monopole_factor: f64,
    /// Sum of the charges induced by the nuclei.
    pub nuclear_sum: f64,
    /// Sum of the charges induced by the electrons.
    pub electronic_sum: f64,
    /// What Gauss's law gives for the nuclei.
    pub ideal_nuclear: f64,
    /// What Gauss's law gives for the electrons.
    pub ideal_electronic: f64,
    /// The nuclear charges' scale factor.
    pub nuclear_scale: f64,
    /// The electronic charges' scale factor.
    pub electronic_scale: f64,
    /// Charge missing from the uncorrected surface.
    pub deficit: f64,
    /// Reaction-field energy of the uncorrected charges, Hartree.
    pub energy: f64,
    /// Reaction-field energy of the corrected charges, Hartree.
    pub corrected_energy: f64,
    /// `corrected_energy − energy`, Hartree: what the correction would add.
    pub energy_correction: f64,
}

/// The conductor-limit surface of a solvated job (`qemicore_solv::conductor`):
/// a further field converged with the conductor's screening on the same
/// cavity, its screening charges, and their σ-profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ConductorSurfaceInfo {
    /// The dielectric constant standing for the conductor.
    pub epsilon: f64,
    /// Total energy of the field converged in the conductor, Hartree.
    pub total_energy: f64,
    /// Dielectric (screening) energy, Hartree.
    pub dielectric_energy: f64,
    /// Total screening charge, before any outlying-charge correction.
    pub screening_charge: f64,
    /// Cavity area, Bohr².
    pub area: f64,
    /// Cavity volume, Bohr³.
    pub volume: f64,
    /// Surface segments.
    pub segments: usize,
    /// Klamt's averaging radius of the profile, Å.
    pub averaging_radius: f64,
    /// The σ grid, e/Å².
    pub sigma: Vec<f64>,
    /// `p(σ)A` at each grid point, Å².
    pub profile: Vec<f64>,
    /// Area whose averaged σ lies below the grid, Å².
    pub below: f64,
    /// Area whose averaged σ lies above the grid, Å².
    pub above: f64,
    /// The second σ-moment, Å² (e/Å²)²: the polarity COSMO-RS descriptors
    /// start from.
    pub second_moment: f64,
    /// Whether a `.cosmo` file was written beside the result.
    pub cosmo_exported: bool,
    /// COSMO-SAC on the surface, when `method.continuum.conductor.cosmosac`
    /// asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cosmosac: Option<CosmoSacInfo>,
}

/// COSMO-SAC on a conductor surface (`qemicore_solv::cosmosac`): every
/// component's surface at the job's level and cavity, the model's
/// constants transferred from the level they were fitted at, and the
/// spread that transfer implies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CosmoSacInfo {
    /// `sac2010` or `sac2002`.
    pub variant: String,
    /// `published` or `refit_rhf_631g`.
    pub parameters: String,
    /// Temperature, K.
    pub temperature: f64,
    /// The σ-scale the constants apply (1 for the published set).
    pub sigma_scale: f64,
    /// The relative level-transfer uncertainty `δ` of σ: every reported
    /// spread is half the change between σ-scales `1 − δ` and `1 + δ`.
    pub sigma_scale_relative: f64,
    /// The components, the solute first.
    pub components: Vec<CosmoSacComponentInfo>,
    /// The mixture, when one was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture: Option<CosmoSacMixtureInfo>,
    /// The octanol–water partition, when `log_p` asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_p: Option<CosmoSacLogPInfo>,
    /// The solvation free energy, when a vapour pressure was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation: Option<CosmoSacSolvationInfo>,
    /// Caveats: the level mismatch always, and any area left off the
    /// profile.
    pub warnings: Vec<String>,
}

/// One component of a COSMO-SAC calculation ([`CosmoSacInfo::components`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CosmoSacComponentInfo {
    /// Its name; `solute` for the job's molecule.
    pub name: String,
    /// Where its structure came from: `job` (the solute), `vendored` (a
    /// conformer of `data/solvation/cosmosac/logp-set.xyz`) or `given`.
    pub structure: String,
    /// Total energy of its field converged in the conductor, Hartree.
    pub conductor_energy: f64,
    /// Cavity area, Å².
    pub area: f64,
    /// Cavity volume, Å³.
    pub volume: f64,
    /// Area whose averaged σ fell outside the profile grid, Å².
    pub out_of_grid: f64,
}

/// The activity coefficients of a COSMO-SAC mixture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CosmoSacMixtureInfo {
    /// The components' names, the solute first.
    pub names: Vec<String>,
    /// Their mole fractions.
    pub x: Vec<f64>,
    /// `ln γ_i`.
    pub ln_gamma: Vec<f64>,
    /// Its Staverman–Guggenheim part.
    pub ln_gamma_combinatorial: Vec<f64>,
    /// Its residual part.
    pub ln_gamma_residual: Vec<f64>,
    /// The level-transfer spread of `ln γ_i`; absent when `δ = 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ln_gamma_sigma: Option<Vec<f64>>,
}

/// The 1-octanol/water partition of a COSMO-SAC solute: water-saturated
/// octanol (Lang's 25 °C composition and molar volume) against pure water.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CosmoSacLogPInfo {
    /// `log₁₀ P_ow`.
    pub log_p: f64,
    /// Its level-transfer spread, log units; absent when `δ = 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    /// `ln γ∞` of the solute in wet octanol.
    pub ln_gamma_octanol: f64,
    /// `ln γ∞` of the solute in water.
    pub ln_gamma_water: f64,
    /// The transfer free energy from water to wet octanol, Hartree.
    pub transfer_free_energy: f64,
    /// The held-out RMSE of these constants on the vendored `log P` set,
    /// log units, for the two benchmarked sets; absent for any other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub benchmark_rmse: Option<f64>,
    /// The level and cavity that RMSE was measured at.
    pub benchmark_level: String,
    /// Whether this job ran at that level and cavity; when false the RMSE
    /// is an indication, not a calibration.
    pub benchmark_level_matches: bool,
}

/// A COSMO-SAC solvation free energy from an experimental vapour pressure:
/// `ΔG* = RT ln(γ∞ p_vap V_S / RT)`, 1 M gas to 1 M solution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CosmoSacSolvationInfo {
    /// `ΔG*`, Hartree.
    pub free_energy: f64,
    /// Its level-transfer spread (`RT` times that of `ln γ∞`), Hartree;
    /// absent when `δ = 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    /// `mixture` or `water`.
    pub solvent: String,
    /// `ln γ∞` of the solute in that solvent.
    pub ln_gamma_infinite: f64,
    /// The experimental vapour pressure used, Pa.
    pub vapour_pressure: f64,
    /// The solvent molar volume used, cm³/mol.
    pub molar_volume: f64,
}

/// The SMD part of a solvated result (Marenich, Cramer and Truhlar 2009):
/// eq 1 at the job's geometry, `ΔG_S = ΔG_EP + G_CDS`, with `ΔG_conc = 0`
/// (1 mol/L in both phases).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SmdInfo {
    /// `water`, or `descriptors` for a solvent given by its descriptors.
    pub solvent: String,
    /// The descriptors of a non-aqueous solvent, as given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptors: Option<super::job::SmdSolventSpec>,
    /// The bulk-electrostatic solver: `iefpcm` or `cpcm`.
    pub electrostatics: String,
    /// How that differs from the paper's electrostatic protocol.
    pub deviation: String,
    /// `ΔG_EP`, the solvated SCF energy less the gas-phase one, Hartree:
    /// equal to [`SolvationInfo::free_energy_electrostatic`].
    pub free_energy_electrostatic: f64,
    /// `G_CDS`, Hartree.
    pub cds: f64,
    /// `ΔG_S = ΔG_EP + G_CDS`, Hartree.
    pub free_energy_solvation: f64,
    /// `σ^[M]`, cal mol⁻¹ Å⁻²: zero in water.
    pub molecular_surface_tension: f64,
    /// Total solvent-accessible surface area of the CDS spheres, Å².
    pub total_area: f64,
    /// Quadrature points in `z` per sphere of the area integral.
    pub area_slices: usize,
    /// The CDS term atom by atom, in the molecule's order.
    pub atoms: Vec<SmdAtom>,
    /// The Coulomb radius table, when not SMD's own: `smd18`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_table: Option<String>,
    /// Atoms (zero-based) on the opt-in fallback radii, outside SMD's table.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_atoms: Vec<usize>,
}

/// One atom's share of SMD's `G_CDS`, in the paper's units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SmdAtom {
    /// Atomic number.
    pub z: u32,
    /// The CDS sphere radius, Bondi's radius plus 0.4 Å, in Å.
    pub radius: f64,
    /// Solvent-accessible surface area, Å².
    pub area: f64,
    /// Atomic surface tension `σ_k`, cal mol⁻¹ Å⁻².
    pub surface_tension: f64,
    /// `(σ_k + σ^[M]) A_k`, Hartree.
    pub energy: f64,
}

/// An empirical dispersion correction added to a Kohn–Sham energy (and, for
/// a gradient or an optimisation, to the gradient at every geometry). It is
/// a function of the nuclear positions (and for D4 of the total charge)
/// alone: `energy.total` is `energy.scf` plus [`DispersionInfo::energy`],
/// exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DispersionInfo {
    /// `d3bj`, `d3bj-atm` or `d4`.
    pub model: String,
    /// The damping row used, by its upstream key.
    pub parameters_label: String,
    /// `s6`, `s8`, `a1`, `a2` (Bohr), `s9` and `alp` of the row used.
    pub parameters: DispersionParameters,
    /// Total dispersion energy, Hartree.
    pub energy: f64,
    /// Its two-body part, Hartree.
    pub two_body: f64,
    /// Its three-body (Axilrod–Teller–Muto) part, Hartree; exactly zero when
    /// `s9 = 0`.
    pub three_body: f64,
    /// The coordination number of each atom.
    pub coordination_numbers: Vec<f64>,
    /// D4's EEQ partial charges, one per atom; absent for D3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charges: Option<Vec<f64>>,
    /// The total charge D4's charges sum to; absent for D3, which has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_charge: Option<i32>,
    /// The vendored data files the model read, with the BLAKE3 hash
    /// `data/dispersion/manifest.json` records for each.
    pub data: Vec<DispersionDataFile>,
    /// Whether the gradient was added at every geometry (`true` for every
    /// property but the energy).
    pub gradient_added: bool,
    /// How the correction enters the Hessian, on a frequency, saddle, IRC or
    /// anharmonic job: differenced with the corrected gradient on the
    /// finite-difference route, or its own Hessian (central differences of
    /// its analytic gradient, the step stated) added to the analytic
    /// electronic Hessian. Absent from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian: Option<String>,
    /// The convention by which the correction joins an energy converged in
    /// an environment (implicit solvent or external charges): added to it,
    /// with no coupling to the reaction field or the charges. Absent in the
    /// gas phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<String>,
}

/// The Becke–Johnson damping row of a dispersion correction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DispersionParameters {
    /// `C₆` scale.
    pub s6: f64,
    /// `C₈` scale.
    pub s8: f64,
    /// Damping `a₁`.
    pub a1: f64,
    /// Damping `a₂`, Bohr.
    pub a2: f64,
    /// Three-body scale.
    pub s9: f64,
    /// Three-body damping exponent.
    pub alp: f64,
}

/// One vendored data file of a dispersion model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DispersionDataFile {
    /// The file under `data/dispersion/`.
    pub file: String,
    /// Its BLAKE3 hash, as the manifest records it.
    pub blake3: String,
}

/// What a job embedded in external point charges computed: the interaction
/// energy the total contains, split by origin, and the molecule's potential,
/// field and force at every charge — the reply a molecular-mechanics engine
/// needs.
///
/// Bohr, Hartree and elementary charges throughout, whatever unit the job
/// gave the positions in: potentials in Hartree per elementary charge, fields
/// in Hartree per elementary charge per Bohr, forces in Hartree per Bohr.
/// Per-charge arrays are in the job's order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EmbeddingInfo {
    /// The contract the per-charge reply follows, `qemicore.embedding/1`.
    pub schema: String,
    /// Number of external charges.
    pub charges: usize,
    /// Their sum.
    pub total_charge: f64,
    /// Electrons with the external charges, `Tr(P h^emb)`.
    pub electronic: f64,
    /// The molecule's nuclei with the external charges. Not part of
    /// `energy.nuclear`, which is the molecule's own nuclear repulsion.
    pub nuclear: f64,
    /// `electronic + nuclear`: the interaction energy `energy.total` and
    /// `energy.scf` contain.
    pub interaction: f64,
    /// The Coulomb energy of the external charges with one another, which
    /// belongs to whoever owns them.
    pub charge_self_energy: Exclusion,
    /// Electrostatic potential of the molecule, nuclei and electrons, at each
    /// charge.
    pub potential: Vec<f64>,
    /// Electric field of the molecule at each charge.
    pub field: Vec<[f64; 3]>,
    /// Force on each charge: the charge times the field there.
    pub forces_on_charges: Vec<[f64; 3]>,
}

/// What a quantum-embedding job (`fragmentation` in the request) computed.
///
/// Hartree throughout. Atom numbers are from one, in the order of
/// `mol.geom`, as the request gives them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentationInfo {
    /// `"dmet"` or `"projection"`.
    pub scheme: String,
    /// The high-level solver, as `qemicore_embed` names it.
    pub solver: String,
    /// The low level: `hartree-fock`, or the functional's name.
    pub low_level: String,
    /// Total energy of the low-level reference on the whole molecule, which
    /// is `energy.scf`.
    pub reference_energy: f64,
    /// The DMET energy, for a DMET energy job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dmet: Option<FragmentDmetInfo>,
    /// The projection-embedded energy, for a projection energy job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection: Option<FragmentProjectionInfo>,
    /// The region handed to the resource estimate, for a resource job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<FragmentRegionInfo>,
    /// The systematically improvable embedding, for a DMET energy job with
    /// `fragmentation.bath_natural_orbital_threshold`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sie: Option<FragmentSieInfo>,
    /// What the embedding error term rests on, or why there is none.
    pub embedding_error_basis: String,
}

/// A systematically improvable embedding over a partition of the molecule
/// (`qemicore_embed::sie`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentSieInfo {
    /// The bath natural orbital threshold used.
    pub bath_natural_orbital_threshold: f64,
    /// The reference's energy plus the fragments' correlation energies:
    /// `energy.total`.
    pub energy_total: f64,
    /// The reference determinant's electronic energy, recomputed.
    pub reference_electronic_energy: f64,
    /// Sum of the fragments' correlation energies, `(T)` included.
    pub correlation_energy: f64,
    /// The `(T)` part of that sum, for the `ccsd(t)` solver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_energy: Option<f64>,
    /// The fragment orbitals.
    pub local_orbitals: String,
    /// Largest occupied–virtual Fock element of the reference, in Hartree.
    pub brillouin_violation: f64,
    /// Whether every cluster is the whole molecule, so that the result is
    /// the solver's own on the molecule.
    pub complete: bool,
    /// One entry per fragment, in the order given.
    pub fragments: Vec<SieFragmentInfo>,
    /// What the scheme does not establish, in the job layer's words.
    pub statement: String,
}

/// One fragment's cluster in a systematically improvable embedding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SieFragmentInfo {
    /// The fragment's atoms, ascending, numbered from one.
    pub atoms: Vec<usize>,
    /// Fragment orbitals.
    pub orbitals: usize,
    /// DMET bath orbitals.
    pub dmet_bath_orbitals: usize,
    /// Occupied bath natural orbitals added.
    pub occupied_bath_natural_orbitals: usize,
    /// Virtual bath natural orbitals added.
    pub virtual_bath_natural_orbitals: usize,
    /// Occupied orbitals in the cluster.
    pub cluster_occupied: usize,
    /// Virtual orbitals in the cluster.
    pub cluster_virtual: usize,
    /// Occupied environment orbitals frozen outside the cluster.
    pub frozen_occupied: usize,
    /// Virtual environment orbitals left out of the cluster.
    pub discarded_virtual: usize,
    /// Largest spin-summed depletion of an occupied natural orbital left
    /// outside.
    pub largest_discarded_depletion: f64,
    /// Largest spin-summed occupation of a virtual natural orbital left
    /// outside.
    pub largest_discarded_occupation: f64,
    /// The fragment's share of the correlation energy, `(T)` included.
    pub correlation_energy: f64,
    /// The `(T)` part of that share.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_energy: Option<f64>,
    /// The solver's correlation energy of the whole cluster, without `(T)`
    /// and before projection.
    pub cluster_correlation_energy: f64,
    /// The `T₁` diagnostic of the cluster, for the coupled-cluster solvers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t1_diagnostic: Option<f64>,
}

/// What a concentric localisation kept of an embedded subsystem's virtual
/// space ([`FragmentProjectionInfo::virtual_truncation`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentVirtualTruncationInfo {
    /// Shells asked for.
    pub shells_requested: usize,
    /// Orbitals in each shell built, the zeroth first; shorter than
    /// `shells_requested` when the virtual space ran out first.
    pub shell_sizes: Vec<usize>,
    /// Virtual orbitals handed to the correlated solver.
    pub retained: usize,
    /// Virtual orbitals of the embedded subsystem, the environment's
    /// level-shifted orbitals not counted.
    pub total: usize,
    /// The environment's level-shifted orbitals removed from the
    /// correlated space; the untruncated calculation keeps them.
    pub environment_orbitals_removed: usize,
    /// Orbitals of the last shell that are a kernel no shell couples to,
    /// taken whole.
    pub decoupled_remainder: usize,
    /// The singular-value threshold used.
    pub threshold: f64,
    /// Whether every virtual orbital was retained.
    pub complete: bool,
}

/// One-shot DMET over a partition of the molecule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentDmetInfo {
    /// The fragment energies plus the nuclear repulsion: `energy.total`.
    pub energy_total: f64,
    /// The sum of the fragment energies.
    pub energy_electronic: f64,
    /// The reference determinant's electronic energy, recomputed from its
    /// orbitals in the molecule's Hamiltonian.
    pub reference_electronic_energy: f64,
    /// The global chemical potential.
    pub chemical_potential: f64,
    /// `Σ_x N_x − N` at that potential, in electrons.
    pub electron_error: f64,
    /// Evaluations of every cluster the potential search took.
    pub potential_evaluations: u32,
    /// `"democratic"` (from the solver's densities) or
    /// `"projected-amplitudes"` (coupled cluster, which has none).
    pub partitioning: String,
    /// One entry per fragment, in the order given.
    pub fragments: Vec<DmetFragmentInfo>,
    /// The local orbitals fragments were made of, when not Löwdin's:
    /// `"intrinsic-atomic-orbitals"` or `"meta-lowdin"`. Absent means
    /// `"lowdin"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_orbitals: Option<String>,
    /// The self-consistency, for `fragmentation.self_consistent = true`:
    /// the numbers above are then its last solve's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_consistent: Option<ScDmetInfo>,
    /// `"uhf"` for unrestricted DMET of an open shell, whose fragments carry
    /// their per-spin counts in `per_spin`. Absent means the restricted
    /// determinant of a closed shell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
}

/// Self-consistent DMET: the correlation-potential loop behind the energy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ScDmetInfo {
    /// Which elements of the potential were fitted: `"full"` or
    /// `"diagonal"`.
    pub correlation_potential: String,
    /// Which density elements it was fitted to: `"fragment"` (the job
    /// default, the best measured) or `"fragment+bath"` (the library's
    /// default).
    pub potential_fit: String,
    /// The convergence threshold on the potential's change, in Hartree.
    pub potential_convergence: f64,
    /// Cluster solves allowed.
    pub max_iterations: u32,
    /// The energy of the first solve: one-shot DMET of the reference.
    pub one_shot_energy: f64,
    /// The last fit's residual, in electrons.
    pub fit_residual: f64,
    /// The last fit's largest change of a potential element, in Hartree:
    /// below the threshold.
    pub potential_change: f64,
    /// Every cluster solve, in order.
    pub history: Vec<ScDmetIterationInfo>,
}

/// One cluster solve of self-consistent DMET.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ScDmetIterationInfo {
    /// Total energy from this solve.
    pub energy_total: f64,
    /// The fitted chemical potential.
    pub chemical_potential: f64,
    /// `Σ_x N_x − N` at that potential, in electrons.
    pub electron_error: f64,
    /// Gap of the low-level determinant the bath was read from.
    pub gap: f64,
    /// Residual of the fit that followed, in electrons.
    pub fit_residual: f64,
    /// Jacobians that fit took.
    pub fit_steps: u32,
    /// Largest change of a potential element that fit asked for.
    pub potential_change: f64,
}

/// One DMET fragment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DmetFragmentInfo {
    /// The fragment's atoms, ascending, numbered from one.
    pub atoms: Vec<usize>,
    /// Fragment orbitals in the cluster.
    pub orbitals: usize,
    /// Bath orbitals in the cluster.
    pub bath_orbitals: usize,
    /// Electrons in the cluster.
    pub cluster_electrons: usize,
    /// Doubly occupied core orbitals frozen outside the cluster.
    pub core_orbitals: usize,
    /// Singular values that gave bath orbitals, descending.
    pub singular_values: Vec<f64>,
    /// Singular values at or below the bath threshold: fragment orbitals
    /// with no bath partner.
    pub dropped_singular_values: Vec<f64>,
    /// Electrons the reference determinant puts on the fragment.
    pub mean_field_electrons: f64,
    /// Electrons the solver puts on the fragment.
    pub electrons: f64,
    /// The fragment's share of the electronic energy.
    pub energy: f64,
    /// The cluster's `T₁` diagnostic, for the coupled-cluster solver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t1_diagnostic: Option<f64>,
    /// Singular values whose bath orbitals bath truncation discarded,
    /// descending; present when `fragmentation.bath_truncation` is not zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated_singular_values: Option<Vec<f64>>,
    /// Electrons per spin the rounding of the environment moved between the
    /// cluster and the core; present when `fragmentation.bath_truncation`
    /// is not zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discarded_weight: Option<f64>,
    /// Each spin's own counts, `[α, β]`, for unrestricted DMET. The counts
    /// above are then summed over the spins, `core_orbitals` is zero (the
    /// cores are per spin, in `core_electrons` here) and the singular values
    /// above are empty (each spin's bath has its own, here).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_spin: Option<DmetSpinInfo>,
}

/// One unrestricted DMET fragment's counts per spin, `[α, β]`: each spin has
/// its own Schmidt bath, built from its own density.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DmetSpinInfo {
    /// Bath orbitals of each spin.
    pub bath_orbitals: [usize; 2],
    /// Electrons of each spin in the cluster.
    pub cluster_electrons: [usize; 2],
    /// Electrons of each spin frozen in the core outside the cluster.
    pub core_electrons: [usize; 2],
    /// Each spin's singular values that gave bath orbitals, descending.
    pub singular_values: [Vec<f64>; 2],
    /// Each spin's singular values at or below the bath threshold.
    pub dropped_singular_values: [Vec<f64>; 2],
    /// Electrons of each spin the reference determinant puts on the fragment.
    pub mean_field_electrons: [f64; 2],
    /// Electrons of each spin the solver puts on the fragment.
    pub electrons: [f64; 2],
}

/// Projection-based embedding of one subsystem.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentProjectionInfo {
    /// The subsystem's atoms, ascending, numbered from one.
    pub atoms: Vec<usize>,
    /// Total energy at the level shift used: `energy.total`.
    pub energy_total: f64,
    /// `energy_total + level_shift_correction`: the first-order estimate at
    /// infinite level shift. Not the headline.
    pub energy_shift_corrected: f64,
    /// `μ tr[γ_emb P_B]`.
    pub level_shift_correction: f64,
    /// The whole molecule's low-level total energy, recomputed from the
    /// reference orbitals.
    pub low_level_energy: f64,
    /// The subsystem's low-level electronic energy.
    pub low_level_subsystem_energy: f64,
    /// Electronic energy of the embedded determinant.
    pub embedded_mean_field_energy: f64,
    /// Correlation energy of the solver on that determinant.
    pub correlation_energy: f64,
    /// The `(T)` part of the correlation energy, for CCSD(T).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_energy: Option<f64>,
    /// The subsystem's `T₁` diagnostic, for the coupled-cluster solvers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t1_diagnostic: Option<f64>,
    /// `−tr[γ_A v_emb]`.
    pub density_correction: f64,
    /// `tr[(γ_emb − γ_A) v_emb]`.
    pub polarization_energy: f64,
    /// Occupied orbitals assigned to the subsystem.
    pub subsystem_orbitals: usize,
    /// Occupied orbitals assigned to the environment.
    pub environment_orbitals: usize,
    /// Population of each localised occupied orbital on the subsystem's
    /// atoms, the subsystem's first.
    pub subsystem_populations: Vec<f64>,
    /// Pipek–Mezey sweeps the localisation took.
    pub localization_sweeps: usize,
    /// Fock builds of the embedded self-consistent field.
    pub scf_iterations: u32,
    /// Its final commutator residual.
    pub scf_residual: f64,
    /// Exact-exchange fraction of the low level.
    pub exact_exchange: f64,
    /// The level shift used, in Hartree.
    pub level_shift: f64,
    /// What a concentric localisation kept of the virtual space, for a job
    /// with `fragmentation.virtual_shells`; absent when every virtual
    /// orbital was handed to the solver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_truncation: Option<FragmentVirtualTruncationInfo>,
}

/// The embedded Hamiltonian a resource estimate was made for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentRegionInfo {
    /// One entry per atom set of the enlargement sequence; the last is the
    /// region.
    pub steps: Vec<FragmentStepInfo>,
    /// Orbitals of the region's Hamiltonian.
    pub orbitals: usize,
    /// Electrons in the region, both spins.
    pub electrons: usize,
    /// Doubly occupied orbitals frozen outside the region and folded into
    /// its Hamiltonian.
    pub frozen_orbitals: usize,
    /// The electronic energy of everything frozen outside the region.
    pub core_energy: f64,
    /// The classical energy added on top: nuclear repulsion and, for
    /// projection embedding, the low-level environment terms.
    pub classical_energy: f64,
    /// Total energy of the region's Hartree–Fock determinant.
    pub mean_field_energy: f64,
    /// What a window removed, when one was applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<FragmentWindowInfo>,
}

/// One step of an enlargement sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentStepInfo {
    /// The step's atoms, ascending, numbered from one.
    pub atoms: Vec<usize>,
    /// Total energy of the step's region with the solver.
    pub energy: f64,
    /// `energy` minus the previous step's; absent for the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub change: Option<f64>,
    /// Orbitals of the step's region.
    pub orbitals: usize,
    /// Electrons in it.
    pub electrons: usize,
}

/// What a window removed from an embedded region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentWindowInfo {
    /// Occupied region orbitals frozen below the window.
    pub frozen_occupied: usize,
    /// Virtual region orbitals discarded above it.
    pub discarded_virtuals: usize,
    /// MP2 correlation energy of the region left outside the window.
    pub mp2_outside: f64,
}

/// Convergence and orbital diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Diagnostics {
    /// Whether the SCF converged.
    pub converged: bool,
    /// Iterations performed.
    pub iterations: u32,
    /// Final convergence residual. `NaN` when the run failed before one existed.
    #[serde(deserialize_with = "nan_on_null")]
    #[cfg_attr(feature = "json-schema", schemars(schema_with = "nullable_number"))]
    pub residual: f64,
    /// Highest occupied orbital energy, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub homo: Option<f64>,
    /// Lowest unoccupied orbital energy, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lumo: Option<f64>,
    /// Electrons recovered by the DFT integration grid, `∫ρ`, when a
    /// functional ran.
    ///
    /// The cheapest available measure of whether the grid was adequate for
    /// this density: the exact value is the electron count, and if this is
    /// wrong the energy is wrong too. It was computed on every iteration and
    /// dropped at the `FockContribution` seam; a caller had no way to see that
    /// a coarse grid lost a tenth of an electron.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xc_electrons: Option<f64>,
    /// `<S²>` of the converged determinant, for open-shell methods.
    ///
    /// Additive since `result/0.1`: a reader that predates it ignores the field,
    /// which is exactly the forward-compatibility rule of the schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s_squared: Option<f64>,
    /// `S(S+1)` for the requested multiplicity — what a pure spin state gives.
    ///
    /// Reported alongside [`Diagnostics::s_squared`] so the *contamination* is
    /// visible without the reader having to know the multiplicity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s_squared_exact: Option<f64>,
    /// What stability analysis computed on the converged solution. Absent when
    /// it did not run: switched off, or declined because an
    /// exchange-correlation term is present.
    ///
    /// Additive since `result/0.1`. The `SCF_UNSTABLE` warning says an analysed
    /// solution was a saddle point; without this block its absence could not
    /// be told apart from an analysis that never ran or did not converge.
    ///
    /// Absent, too, from a result written before the block existed
    /// (2026-10-12), although its analysis may have run: a reader must take
    /// absence as "not recorded". For an extrapolated basis the block is the
    /// largest rung's; the smaller rungs are run without the analysis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability: Option<StabilityDiagnostics>,
    /// What a mean-field route added after the block existed says about
    /// itself: the quadrature of a functional with a grid floor, the
    /// parameters of a range-separated hybrid and its nonlocal correlation,
    /// seminumerical exchange, and density-weighted screening. Additive:
    /// absent, key and all, from every job that uses none of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_field: Option<MeanFieldInfo>,
}

/// The record of a mean-field route ([`Diagnostics::mean_field`]). Every
/// member is absent unless the job used what it describes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MeanFieldInfo {
    /// The two-electron interaction as the SCF driver recorded it, for a job
    /// that ran on a supplied one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction: Option<String>,
    /// The second-order mode the iteration ran under, for the same jobs:
    /// `off`, `on-stall` or `always`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_order: Option<String>,
    /// The exchange-correlation quadrature the job ran on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xc_grid: Option<QuadratureGrid>,
    /// The exact-exchange split of a range-separated hybrid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range_separation: Option<RangeSeparationInfo>,
    /// The nonlocal correlation of a functional that has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonlocal: Option<NonlocalCorrelationInfo>,
    /// Seminumerical exchange (`engine.exchange = "seminumerical"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange: Option<SeminumericalExchangeInfo>,
    /// The RI-J + COSX route (`engine.cosx`): kernel, levels and the grid
    /// schedule's step. Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rijcosx: Option<RijcosxInfo>,
    /// Density-weighted screening (`engine.screening = "density"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screening: Option<DensityScreeningInfo>,
    /// The split Coulomb build (`engine.coulomb = "split"`). Absent, key
    /// and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coulomb: Option<SplitCoulombInfo>,
    /// Certify mode (`engine.certify`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certify: Option<CertifyInfo>,
    /// Density-corrected DFT (`method.density = "hf"`): the functional's
    /// energy on the Hartree–Fock density, and the density sensitivity when
    /// it was asked for. Additive: absent, key and all, from every other
    /// job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density_corrected: Option<DensityCorrectedInfo>,
}

/// The fitted Coulomb matrix built without the three-index tensor
/// ([`MeanFieldInfo::coulomb`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SplitCoulombInfo {
    /// `"split"`.
    pub build: String,
    /// The auxiliary basis of the fit.
    pub auxiliary: String,
    /// Auxiliary functions the metric kept.
    pub auxiliary_functions: usize,
    /// Auxiliary functions offered.
    pub auxiliary_offered: usize,
    /// How the metric is applied: `"cholesky"` when every direction was
    /// kept, `"projected"` when the fit's own eigenvalue cut discarded
    /// some.
    pub metric_solve: String,
    /// Bytes the handle holds for the length of the SCF.
    pub held_bytes: u64,
    /// Bytes the stored tensor of `engine.fock = "df"` alone would have
    /// held for the same fit.
    pub stored_tensor_bytes: u64,
}

/// A functional's energy on the Hartree–Fock density
/// ([`MeanFieldInfo::density_corrected`]). Energies in Hartree, nuclear
/// repulsion included, without any dispersion correction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DensityCorrectedInfo {
    /// The density the functional was evaluated on: `"hf"`.
    pub density: String,
    /// The functional, as the job's level names it.
    pub functional: String,
    /// The functional's fraction of exact exchange.
    pub exact_exchange_fraction: f64,
    /// The converged Hartree–Fock energy the density belongs to
    /// (`energy.scf`).
    pub energy_hf: f64,
    /// The functional's energy on the Hartree–Fock density: what
    /// `energy.total` reports, before any dispersion correction.
    pub energy_on_hf_density: f64,
    /// The functional's semilocal exchange-correlation energy on that
    /// density.
    pub xc_energy: f64,
    /// The exact-exchange energy of the Hartree–Fock density.
    pub exact_exchange_energy: f64,
    /// The quadrature the functional was integrated on.
    pub grid: QuadratureGrid,
    /// The quadrature's electron count on the Hartree–Fock density.
    pub grid_electrons: f64,
    /// The density sensitivity, when `method.density_sensitivity` asked for
    /// it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensitivity: Option<DensitySensitivityInfo>,
    /// What the result is not, in words: not variational, no gradient, and
    /// what the error budget does not estimate.
    pub statement: String,
}

/// The density sensitivity of a functional's energy
/// ([`DensityCorrectedInfo::sensitivity`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DensitySensitivityInfo {
    /// The self-consistent SVWN energy whose density is the second one.
    pub energy_lda: f64,
    /// The functional's energy on the self-consistent SVWN density.
    pub energy_on_lda_density: f64,
    /// `|E[n_LDA] − E[n_HF]|`, in Hartree.
    pub sensitivity_hartree: f64,
    /// The same in kcal/mol.
    pub sensitivity_kcal_per_mol: f64,
    /// The cutoff it is compared with, in kcal/mol.
    pub cutoff_kcal_per_mol: f64,
    /// Whether the sensitivity exceeds the cutoff: the calculation is
    /// density sensitive, and the Hartree–Fock density is the published
    /// recommendation.
    pub sensitive: bool,
    /// The source of the diagnostic and what the cutoff was established on.
    pub source: String,
}

/// What a certified unrestricted run found ([`MeanFieldInfo::certify`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CertifyInfo {
    /// The lowest real orbital-Hessian Ritz values of the reported state,
    /// lowest first, Hartree per squared radian. Each is an upper bound on
    /// the corresponding eigenvalue.
    pub eigenvalues: Vec<f64>,
    /// Whether the Davidson solve resolved them and its guards.
    pub converged: bool,
    /// Converged, and the lowest value at or above the negative threshold:
    /// a local minimum to the evidence of that solve. False proves nothing
    /// when not converged.
    pub minimum: bool,
    /// Norm of the orbital gradient at the state.
    pub gradient_norm: f64,
    /// `½ gᵀH⁻¹g`, Hartree: the energy one exact Newton step would still
    /// release. Exact in the soft subspace, orbital-energy-difference
    /// diagonal elsewhere; a linearization, not a bound. Absent on a saddle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linearized_error: Option<f64>,
    /// Every solve that converged, in the order run (the ordinary solve
    /// first).
    pub solutions: Vec<CertifiedSolution>,
    /// Distinct solutions among them.
    pub distinct: usize,
    /// Instabilities followed to a lower energy.
    pub follows: u32,
    /// Whether the perturbed restarts ran.
    pub multi_start: bool,
    /// Restarts that did not converge.
    pub failed_starts: u32,
}

/// One solution a certified run converged to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CertifiedSolution {
    /// Total energy, Hartree.
    pub energy: f64,
    /// `⟨S²⟩`.
    pub s_squared: f64,
    /// SCF iterations of the solve that reached it.
    pub iterations: u32,
    /// The restart that reached it; absent for the ordinary solve and its
    /// follows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<u32>,
}

/// An atom-centred quadrature as it ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QuadratureGrid {
    /// Radial shells per atom.
    pub radial: usize,
    /// Largest spherical-harmonic degree integrated exactly.
    pub angular_degree: u32,
    /// Whether the angular degree is reduced on shells that do not need it.
    pub prune: bool,
    /// Grid points, when the route counted them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<usize>,
    /// The smallest grid the functional accepts, `(radial, angular_degree)`,
    /// when it states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor: Option<(usize, u32)>,
    /// `"lebedev"` when the grid was built on the Lebedev scheme
    /// (`engine.grid_scheme`); `floor` is then the functional's floor on
    /// that scheme. Absent, key and all, for the product grid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheme: Option<String>,
    /// Points of the Lebedev rule the angular setting takes on that scheme,
    /// on an unpruned shell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lebedev_rule_points: Option<usize>,
    /// Points of the Gauss product rule of the same setting, which the
    /// Lebedev rule stands in for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub product_rule_points: Option<usize>,
    /// Radial shells on hydrogen and helium under the Lebedev scheme: five
    /// sixths of `radial`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_element_radial: Option<usize>,
}

/// The exact-exchange split of a range-separated hybrid, and the energy
/// parts re-assembled at the converged density.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RangeSeparationInfo {
    /// The range-separation parameter `ω`, in inverse Bohr.
    pub omega: f64,
    /// Fraction of exact exchange at short range.
    pub short_range_exchange: f64,
    /// Fraction of exact exchange at long range.
    pub long_range_exchange: f64,
    /// The exact-exchange energy with both weights, in Hartree.
    pub exact_exchange_energy: f64,
    /// The semilocal exchange-correlation energy, in Hartree.
    pub semilocal_energy: f64,
    /// `|E_driver − E_reassembled|`, in Hartree: the SCF driver's energy
    /// against the functional re-assembled from scratch at its density.
    pub reassembly_deviation: f64,
}

/// The nonlocal correlation of a functional that has one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NonlocalCorrelationInfo {
    /// The model: `"VV10"`.
    pub model: String,
    /// Its parameter `b`.
    pub b: f64,
    /// Its parameter `C`.
    pub c: f64,
    /// The nonlocal correlation energy, in Hartree.
    pub energy: f64,
    /// The grid of its double sum.
    pub grid: QuadratureGrid,
}

/// Seminumerical (chain-of-spheres) exchange as it ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SeminumericalExchangeInfo {
    /// The native exchange grid level, from 1 (coarsest).
    pub grid_level: u8,
    /// Exchange grid points at that level.
    pub points: usize,
    /// `"overlap"` or `"none"`.
    pub fitting: String,
    /// What built the Coulomb matrix beside it.
    pub coulomb: String,
    /// Fraction of exact exchange the run used.
    pub exact_exchange: f64,
    /// The level the converged exchange energy was re-evaluated at.
    pub check_level: u8,
    /// What moving to the check level does to the total energy at the
    /// converged density, signed, in Hartree. A measurement, not a bound.
    pub grid_change: f64,
    /// Largest absolute change of any exchange-matrix element between the
    /// two levels.
    pub matrix_change: f64,
    /// What `grid_change` is and is not, in the method's own words, with
    /// how often it under-covered in the method's own tests.
    pub grid_change_label: String,
}

/// The RI-J + COSX route as it ran ([`MeanFieldInfo::rijcosx`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RijcosxInfo {
    /// `"batched"` or `"per_point"`.
    pub kernel: String,
    /// What built the Coulomb matrix: `"stored RI-J"` or `"split RI-J"`.
    pub coulomb: String,
    /// The auxiliary basis of the Coulomb fit.
    pub auxiliary: String,
    /// Fraction of exact exchange the run used.
    pub exact_exchange: f64,
    /// The native exchange grid level of the iterations.
    pub iterations_level: u8,
    /// Exchange grid points at that level.
    pub iterations_points: usize,
    /// The level the reported energy's exchange was evaluated on, with a
    /// schedule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_level: Option<u8>,
    /// What the final-grid step measured; absent without a schedule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<RijcosxSchedule>,
    /// What the route is and is not, with what was measured of it.
    pub statement: String,
}

/// The final-grid step of an RI-J + COSX schedule
/// ([`RijcosxInfo::schedule`]), at the converged density. Energies in
/// Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RijcosxSchedule {
    /// Points of the iteration grid.
    pub points_iterations: usize,
    /// Points of the final grid.
    pub points_final: usize,
    /// The total energy the SCF converged to on the iteration grid.
    pub energy_iterations: f64,
    /// The reported total energy: the iteration grid's with the exchange
    /// energy replaced by the final grid's.
    pub energy_final: f64,
    /// Exchange energy on the iteration grid, at full exchange.
    pub exchange_iterations: f64,
    /// Exchange energy on the final grid, at full exchange.
    pub exchange_final: f64,
    /// `energy_final − energy_iterations`, signed: the exchange-energy
    /// difference scaled by the exact-exchange fraction. A measurement of
    /// the step, not a bound on the final grid's error.
    pub change: f64,
    /// Largest absolute difference of any exchange-matrix element between
    /// the two grids.
    pub matrix_change: f64,
}

/// Density-weighted Schwarz screening of an integral-direct build as it ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DensityScreeningInfo {
    /// The threshold the quartet estimates were tested against, in Hartree.
    pub threshold: f64,
    /// Fock builds recorded.
    pub builds: u64,
    /// Quartets tested, summed over the builds.
    pub quartets_tested: u64,
    /// Quartets whose integrals were evaluated at all.
    pub quartets_evaluated: u64,
    /// Quartets digested into the Coulomb matrix.
    pub quartets_coulomb: u64,
    /// Quartets digested into the exchange matrix.
    pub quartets_exchange: u64,
    /// The Coulomb-matrix element bounds summed over every build.
    pub coulomb_bound: f64,
    /// The exchange-matrix element bounds summed over every build.
    pub exchange_bound: f64,
    /// The bound on the reported energy against the unscreened energy
    /// functional at the converged density, in Hartree. A bound, and loose
    /// by orders of magnitude: not an estimate of the error.
    pub energy_bound: f64,
    /// What `energy_bound` is and is not.
    pub energy_bound_label: String,
}

/// The numbers behind a stability verdict ([`Diagnostics::stability`]).
///
/// A record of what was computed, not a verdict. An eigenvalue below
/// `-threshold` proves a saddle point. One above it proves nothing: it is the
/// lowest the Davidson solves returned, each from one fixed starting subspace,
/// and so an upper bound on the lowest, and an unconverged solve that found
/// nothing negative has shown less still.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct StabilityDiagnostics {
    /// Whether every Davidson solve resolved the roots it followed (or
    /// diagonalized its whole rotation space): not evidence that no lower
    /// root exists. [`Self::search`] carries what would be.
    pub converged: bool,
    /// Lowest orbital-Hessian eigenvalue the solves returned over every class
    /// of rotation that was analysed, in Hartree. An upper bound on the
    /// lowest, unless [`StabilitySearch::exhaustive`] is set: until
    /// 2026-10-12, when the solve followed a single root, a density-fitted
    /// unrestricted run of the ethynyl radical returned `+0.055`, converged,
    /// in the spin-flip class, where an exact zero mode exists. Absent when
    /// the method had no rotation to vary (a full orbital space), whose
    /// lowest eigenvalue is `+∞`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowest_eigenvalue: Option<f64>,
    /// The class that eigenvalue belongs to: `real`, `spin`, `complex` or
    /// `spin-flip`.
    pub lowest_class: String,
    /// The threshold the run resolved: the solution is reported unstable when
    /// the eigenvalue lies below its negative.
    pub threshold: f64,
    /// Instabilities followed before this solution.
    pub follows: u32,
    /// What the solves searched to arrive at the eigenvalue, summed over the
    /// analysed classes.
    ///
    /// Additive: absent from a result written before the record existed
    /// (2026-10-12), where it means "not recorded".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<StabilitySearch>,
}

/// What the stability solves searched ([`StabilityDiagnostics::search`]):
/// the evidence behind an eigenvalue called lowest.
///
/// Every count is a sum over the classes of rotation that were analysed.
/// `exhaustive` is the one field that turns "the lowest eigenvalue found"
/// into "the lowest eigenvalue": it holds only when every class's rotation
/// space was small enough to be diagonalized whole. Otherwise the eigenvalue
/// is the lowest of the roots the subspace search followed, an upper bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct StabilitySearch {
    /// Independent starting vectors.
    pub starts: u32,
    /// How many of them the method supplied as directions it knows to be
    /// soft (the total-spin rotation of an open-shell determinant).
    pub supplied_starts: u32,
    /// Roots followed together.
    pub roots: u32,
    /// How many of those were resolved when the solves stopped.
    pub roots_converged: u32,
    /// Hessian-vector products spent.
    pub products: u32,
    /// Times a subspace was collapsed onto its lowest vectors.
    pub restarts: u32,
    /// Whether every analysed class's subspace spanned its whole rotation
    /// space, so that no lower root can exist.
    pub exhaustive: bool,
}

/// What the engine chose, and why.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlanInfo {
    /// Level of theory actually used, e.g. `RHF/STO-3G`.
    pub level: String,
    /// Why: `pinned` or `auto <- target 1 kcal/mol`.
    pub rationale: String,
    /// The accuracy contract's own accounting, when a target chose the level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract: Option<ContractInfo>,
}

/// What the accuracy contract expects of the level it chose.
///
/// # Why this is here and not in `unc`
///
/// These terms describe a **relative** energy — a reaction energy, a barrier —
/// while [`CalcResult::unc`] brackets the *absolute* energy this job computed.
/// Summing the two gives an interval about neither: on water the absolute
/// correlation term is `0.1` Ha against a relative-energy figure of `0.008`, so
/// the sum is both muddled and invisible. They are reported here, beside the
/// decision they justify, and a reader who wants an error bar on a reaction
/// energy composes them across the jobs of that reaction.
///
/// # Two terms, because the reference is not the truth
///
/// A calibrated level is calibrated **against the top of the ladder**, which is
/// the best this build can compute and not CCSD(T) or experiment. So the error
/// of a chosen level against the truth is its measured distance from the
/// reference *plus* the reference's own distance from the truth — and the
/// second is uncalibrated, because nothing here can measure it. Both are
/// reported, separately, so neither can be mistaken for the other.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ContractInfo {
    /// The target as it was parsed, in Hartree.
    pub target: f64,
    /// The chosen level's error relative to the reference level. `Calibrated`
    /// with a coverage when a model covers this level; `Heuristic` otherwise.
    pub level: ErrorTerm,
    /// The reference level every calibration is relative to.
    pub reference_level: String,
    /// The reference level's own error against the truth, always heuristic.
    ///
    /// Absent when the chosen level *is* the reference, whose `level` term then
    /// already carries this figure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<ErrorTerm>,
    /// The compute ceiling the caller gave, in seconds, when one was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_seconds: Option<f64>,
    /// The cost model's prediction for the chosen level, in seconds. A
    /// heuristic — see `cost_model` — and a property of the problem, so the
    /// same spec predicts the same number on every machine.
    #[serde(default)]
    pub predicted_seconds: f64,
    /// The cost model behind `predicted_seconds`, in one line.
    #[serde(default)]
    pub cost_model: String,
    /// Levels the executor tried and abandoned before this one, cheapest
    /// first: a run whose own error terms, known only once it ran, pushed it
    /// past the target is escalated to the next level that meets the target
    /// within the budget.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub escalated_from: Vec<String>,
    /// Whether the delivered result meets the target: its level's calibrated
    /// error plus the run's own terms is within the target. `false` when
    /// nothing above it could be run within the budget, or nothing above it
    /// exists; the warning says which.
    #[serde(default = "met_default")]
    pub met: bool,
    /// Whether benchmark coverage has been validated for this request.
    /// `met` is a numerical planning verdict, not a coverage certificate.
    #[serde(default)]
    pub coverage_verified: bool,
    /// What the contract made of a learned Δ-rung the job named
    /// (`task.learned`): chosen, or not and why. Absent on every job that
    /// named none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learned: Option<LearnedRungInfo>,
}

fn met_default() -> bool {
    true
}

/// The accuracy contract's consultation of a learned Δ-rung.
///
/// A learned rung is `E_high ≈ E_low + Δ(x)`: a cheap ladder level and a
/// regression of the difference to a dearer one on a descriptor `x` of the
/// geometry. Its interval is split-conformal, measured on held-out records,
/// and it says nothing outside the envelope those records define. The record
/// is the same whichever way the contract decided, so a reader can see why
/// a cheaper level was or was not taken.
///
/// When `chosen` is false the job ran the ordinary ladder and its energy is
/// that level's, bit for bit (the never-worse rule): a dropped prediction
/// replaces nothing. When it is true the energy is the low level's plus
/// `correction`, and the interval enters `unc` as a calibrated method term
/// labelled as the learned rung's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LearnedRungInfo {
    /// Content hash of the model: its identity, and its model card's.
    pub model_hash: String,
    /// Model class and version.
    pub implementation: String,
    /// The descriptor the geometry was read as, with its version and length.
    pub descriptor: String,
    /// Content hash of the descriptor and elements the model was queried at.
    pub input_hash: String,
    /// The cheap level the rung corrects.
    pub low_level: String,
    /// The level it corrects towards.
    pub high_level: String,
    /// Whether the contract chose the rung.
    pub chosen: bool,
    /// Why, as a stable word: `chosen`, `out_of_distribution`,
    /// `unseen_element`, `outside_descriptor`, `not_exchangeable`,
    /// `interval_exceeds_target`, `high_level_misses_target`,
    /// `low_level_unavailable`, `not_cheaper`, `over_budget` or
    /// `missed_after_run`.
    pub outcome: String,
    /// The same, in a sentence with its numbers.
    pub reason: String,
    /// The envelope statistic at the query, when the model was consulted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statistic: Option<f64>,
    /// The envelope threshold it is compared with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// The part of the target left for the rung's interval: the target less
    /// the high level's own expected error, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowance: Option<f64>,
    /// The correction added to the low-level energy, in Hartree, when the
    /// configuration was inside the envelope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correction: Option<f64>,
    /// The calibrated half-width of the correction, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_width: Option<f64>,
    /// Nominal marginal coverage of that interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<f64>,
    /// The cost model's prediction for the low level, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_seconds: Option<f64>,
    /// The exchangeability tests at the query, when the model was
    /// consulted: both p-values and the levels they are held to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchangeability: Option<LearnedExchangeability>,
}

/// Detected point-group symmetry, and whether a looser tolerance would find
/// more of it.
///
/// # Why this is plain data rather than the `qemicore-mol` types
///
/// `qemicore-common` is rank 0 of the layering order and `qemicore-mol` is
/// rank 2, so this crate cannot name `PointGroup` even though it would be more
/// convenient. That constraint is the right one anyway: a result document is
/// read by a GUI and by whatever a user writes next, and a Schoenflies string
/// with an operation count is legible to both without linking anything.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SymmetryBlock {
    /// Schoenflies label of the detected group, e.g. `C2v`.
    pub point_group: String,
    /// Number of symmetry operations, which is the group order.
    ///
    /// **Absent for a group with infinitely many.** A linear molecule is
    /// `Cinfv` or `Dinfh` and a lone atom is `Kh`; all three contain a continuum
    /// of rotations, and there is no integer to report. Absence says that;
    /// a sentinel would not, and the first version of this field carried
    /// `usize::MAX` into the JSON as `18446744073709551615`, which reads as a
    /// number rather than as its absence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<usize>,
    /// The geometric tolerance the group was detected at.
    ///
    /// Recorded because the answer is meaningless without it: every molecule is
    /// `C1` at a tight enough tolerance and `D2h` at a loose enough one.
    pub tolerance: f64,
    /// A larger group found at a looser tolerance, when there is one.
    ///
    /// This is the near-symmetry advisory: a structure that is `C1` at `1e-6`
    /// and `C2v` at `1e-3` was almost certainly *meant* to be `C2v` and has
    /// picked up noise — from a truncated coordinate file, a half-converged
    /// optimization somewhere else, or a hand edit. Nothing else in a result
    /// shows that, and it changes what the numbers mean: states that ought to
    /// be degenerate will not be.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearly: Option<NearSymmetry>,
}

/// A larger point group found at a looser geometric tolerance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NearSymmetry {
    /// Schoenflies label of the larger group.
    pub point_group: String,
    /// The looser tolerance at which it appears.
    pub tolerance: f64,
}

// The schema of an `f64` the engine writes as `null` when it is not finite
// (serde_json's spelling of NaN and infinity) and reads back through
// `nan_on_null` / `infinity_on_null`. Required on both sides: those readers
// have no serde default.
#[cfg(feature = "json-schema")]
fn nullable_number(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({ "type": ["number", "null"], "format": "double" })
}

/// Deserialize `null` as `NaN`, completing a round trip `serde_json` leaves open.
///
/// `serde_json` writes a non-finite float as `null` — JSON has no `NaN` — but
/// reads `null` into an `f64` as a type error. A [`CalcResult::failed`] document
/// carries four of them (`energy.total`, `energy.scf`, `energy.nuclear`,
/// `diag.residual`), so **the engine could not read its own failure documents
/// back**. The result file is the source of truth; a failure that
/// serializes in only one direction is a hole in exactly the path a GUI takes
/// when something goes wrong.
///
/// Found by a campaign test rather than by design review, which is the argument
/// for the container: storing a result and reading it back is a round trip that
/// writing one to a file and never reopening it never performs.
///
/// The wire format is unchanged. `null` is what was already emitted; this only
/// teaches the reader what it meant.
fn nan_on_null<'de, D>(deserializer: D) -> std::result::Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or(f64::NAN))
}

// A ratio with no stored factors.
// Preserve the existing null wire representation while restoring its meaning.
fn infinity_on_null<'de, D>(deserializer: D) -> std::result::Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<f64>::deserialize(deserializer).map(|v| v.unwrap_or(f64::INFINITY))
}

/// A fault-tolerant resource estimate.
///
/// A molecule in, a second-quantized Hamiltonian's
/// cost out. Every number here is about a machine that does not exist, which is
/// why `budget` travels with them — an estimate quoted without its error budget
/// answers a question about the algorithm rather than about the chemistry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ResourceInfo {
    /// Joint minimum referencing complete histories in the existing SF/DF/THC
    /// result locations; absent means no cross-family decision was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_allocation: Option<super::joint_allocation::Decision>,
    /// DF search history, also retained when no reference DF row exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_allocation: Option<super::df_allocation::DfAllocationInfo>,
    /// Source-enclosed DF history, separate from legacy point allocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_enclosed_allocation: Option<super::df_allocation::enclosed::Info>,
    /// Opt-in coefficient profiles; does not prune or change resource costs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparsity: Option<super::sparsity::SparsityInfo>,
    /// The particle-number shift the estimate was made under
    /// (`task.symmetry_shift`); absent, key and all, on every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry_shift: Option<Box<super::symmetry_shift::SymmetryShiftInfo>>,
    /// Opt-in classical spectral-sector diagnostic, separate from SCF/QPE budgets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral: Option<super::spectral::SpectralInfo>,
    /// Spatial orbitals in the Hamiltonian.
    pub orbitals: usize,
    /// Qubits holding the electronic state: one per spin orbital.
    pub system_qubits: u64,
    /// One-norm of the Hamiltonian coefficients, which dominates the cost.
    pub lambda: f64,
    /// One-body contribution to `lambda`.
    pub lambda_one_body: f64,
    /// Two-body contribution to `lambda`.
    pub lambda_two_body: f64,
    /// Target phase-estimation precision, in Hartree.
    pub precision: f64,
    /// Walk-operator applications phase estimation needs.
    pub queries: f64,
    /// Surface-code distance meeting the target failure probability.
    pub code_distance: u32,
    /// Physical data qubits. **Excludes magic-state factories**, which usually
    /// dominate — see `model`.
    pub physical_qubits: u64,
    /// Wall-clock seconds at the assumed cycle time.
    pub seconds: f64,
    /// The formulas and assumptions that produced these numbers.
    pub model: String,
    /// Error-budget terms this estimate cannot compute, each with the reason.
    ///
    /// Carried beside the interval rather than left to documentation: a budget
    /// missing the active-space term is missing what is usually its largest
    /// contribution, and an interval shown without that caveat reads as the
    /// whole uncertainty.
    pub budget_omits: Vec<String>,
    /// Error terms for the prospective quantum energy, in Hartree; distinct
    /// from the classical calculation's `unc`. Absent in older result files.
    ///
    /// On all-electron and retained-interaction jobs `budget.omitted` names
    /// every entry of `budget_omits`, after any scope statement an enclosed
    /// diagnostic put there first — which `budget_omits` names as well, so
    /// with that diagnostic those statements appear twice, as they do in each
    /// `encodings[].budget`; ECP and X2C jobs carry their route's scope
    /// statement there instead. Either way the list is never empty — the
    /// logical error at least is always unestimated — so this budget has no
    /// total and no overall confidence label: `Budget::total` is `(NaN, NaN)`
    /// and `Budget::basis` is `None`. The terms are what was estimated, each
    /// with its own label. All-electron result files written before the
    /// omissions were carried here have an empty list and are not served
    /// from a cache as current.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
    /// The ladder record behind the budget's basis-incompleteness term.
    ///
    /// Present exactly when `budget` and every `encodings[].budget` carry one
    /// `Basis` term, which is the term [`ResourceBasisInfo`] re-derives; absent
    /// means no basis term was composed and `budget_omits` says why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<ResourceBasisInfo>,
    /// Whether the requested precision is the largest of the estimated terms.
    ///
    /// The operational question the error budget exists to answer. When false, buying more
    /// QPE precision is wasted spend until the larger approximation improves —
    /// which is the difference between a resource estimate and a decision.
    /// Only the terms in `budget` are compared. When true, no estimated term
    /// exceeds the precision; a contribution named in `budget_omits` was not
    /// compared and may still be larger. Always false, and not a comparison,
    /// where the job makes no dominance claim: with the enclosed active-space
    /// diagnostic and on the ECP, X2C and retained-interaction routes.
    pub precision_is_dominant: bool,
    /// The cost of each block encoding the factorized Hamiltonian supports —
    /// Toffolis, logical qubits and the physical footprint under the same
    /// code — when `engine.cholesky_threshold` produced a factorization.
    /// Empty otherwise: a Toffoli count is a property of a circuit over a
    /// factorization, and there is none to cost without one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub encodings: Vec<EncodingInfo>,
    /// The active space the estimate was made for, when one was chosen;
    /// absent means every orbital.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_space: Option<ActiveSpaceInfo>,
    /// What one Hellmann–Feynman force over the active space costs in state
    /// preparations, when `task.force_cost` asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_cost: Option<ForceCostInfo>,
    /// Each encoding row laid out by lattice surgery, when
    /// `resource.layout` asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<super::costing::LayoutInfo>,
    /// The surface code's per-cycle logical error simulated beside the law,
    /// when `resource.refine` asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refinement: Option<super::costing::RefinementInfo>,
}

/// One Hellmann–Feynman force component as a measurement problem.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ForceComponentInfo {
    /// The atom moved, zero-based, in input order.
    pub atom: usize,
    /// The Cartesian axis: `x`, `y` or `z`.
    pub axis: String,
    /// Non-zero derivative integrals `∂(pq|rs)/∂x`: the two-particle
    /// reduced-density-matrix elements this component reads.
    pub rdm_terms: usize,
    /// `Σ |∂(pq|rs)/∂x|` over them, in Hartree per Bohr.
    pub rdm_weight: f64,
    /// Non-identity Pauli strings of the component's qubit operator.
    pub pauli_terms: usize,
    /// `λ = Σ |c_k|` over them, in Hartree per Bohr.
    pub one_norm: f64,
}

/// The quantum-force cost model's report: the state
/// preparations a Hellmann–Feynman force over the job's active space needs
/// for every component to be within `tolerance` with probability
/// `1 − failure_probability`.
///
/// A cost model, not a force: nothing here was measured or optimised.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ForceCostInfo {
    /// `ε_F`, in Hartree per Bohr.
    pub tolerance: f64,
    /// `δ`.
    pub failure_probability: f64,
    /// The measurement scheme.
    pub estimator: String,
    /// What the count rests on: `bound` or `estimate`.
    pub confidence: String,
    /// The inequality or approximation that produced the count.
    pub rule: String,
    /// Active orbitals the derivative Hamiltonians are written over.
    pub orbitals: usize,
    /// Each force component, atom by atom and `x`, `y`, `z` within an atom.
    pub components: Vec<ForceComponentInfo>,
    /// The largest `rdm_terms` of any component.
    pub rdm_terms: usize,
    /// The largest `one_norm` of any component, in Hartree per Bohr.
    pub one_norm: f64,
    /// Distinct Pauli strings across all components.
    pub distinct_strings: usize,
    /// Distinct measurement settings, for a grouped estimator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<usize>,
    /// State preparations for one force: every component is read from the
    /// same shots.
    pub state_preparations: u64,
    /// The same number: one geometry step is one force.
    pub preparations_per_geometry_step: u64,
    /// Geometry steps the count is multiplied out to.
    pub optimization_steps: u32,
    /// `optimization_steps × state_preparations`.
    pub preparations_per_optimization: u64,
    /// Walk-operator applications of one phase estimation at the job's
    /// `task.precision`: the estimate's `queries`.
    pub queries_per_preparation: f64,
    /// `state_preparations × queries_per_preparation`.
    pub queries_per_force: f64,
    /// `preparations_per_optimization × queries_per_preparation`.
    pub queries_per_optimization: f64,
    /// What the three products are: plain arithmetic, and on what.
    pub arithmetic: String,
    /// What the derivative Hamiltonians contain.
    pub included: String,
    /// What the count leaves out.
    pub excluded: String,
}

/// What a resource estimate's basis-incompleteness term was built from.
///
/// A resource job that names a correlation-consistent ladder builds its
/// Hamiltonian in the largest rung and runs the smaller ones only for their
/// energies. The term is the sum of the three magnitudes below on the lower
/// side and zero on the upper: a finite-basis ground state lies above the
/// complete-basis one. It is a Hartree–Fock and second-order heuristic for
/// the basis dependence of the exact-in-basis energy — not a bound, and not
/// calibrated. Recorded so the term can be re-derived from the result alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ResourceBasisInfo {
    /// The basis the encoded Hamiltonian is built in: the ladder's largest rung.
    pub largest: String,
    /// Rungs the ladder ran, the largest included.
    pub rungs: usize,
    /// Last Hartree–Fock increment, `|E_HF(largest) − E_HF(next smaller)|`,
    /// in Hartree.
    pub reference_residual_ha: f64,
    /// Distance of the largest rung's MP2 correlation energy from its
    /// extrapolated limit, in Hartree. The classical energy reports the limit;
    /// the encoded Hamiltonian is still this far from it.
    pub correlation_gap_ha: f64,
    /// The extrapolation's own residual, in Hartree: with two rungs the whole
    /// correction, with three the disagreement of the two adjacent pairs.
    pub correlation_residual_ha: f64,
}

/// The cost of phase estimation with one block encoding.
///
/// What a published resource table reports: the Toffoli count of a named
/// circuit over a named factorization, with the one-norm that circuit
/// normalizes by — which is not the plain `λ` above, since writing the
/// two-body term as a sum of squares moves part of it into the one-body one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EncodingInfo {
    /// Complete heterogeneous physical scenario, separate from legacy estimates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heterogeneous_optimization: Option<super::heterogeneous_optimization::Info>,
    /// Complete exhaustive factory scenario, separate from legacy estimates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factory_optimization: Option<super::factory_optimization::Info>,
    /// Complete THC-only allocation history. A selected candidate determines
    /// this row's rank, widths and QPE; otherwise it is an unallocated reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_allocation: Option<super::thc_allocation::Report>,
    /// Explicit-width SF/DF uniform-only replacement diagnostics and cost variant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<super::uniform_preparation::Info>,
    /// Explicit parallel-barrier factory scenario, separate from serial costs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_factory: Option<super::parallel_factory::Info>,
    /// Opt-in exact logical counts and Azure-named export for this row's final
    /// totals. Counts only: not a compiled T-depth or an estimator comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_counts: Option<super::logical_counts::Info>,
    /// Optional joint SF algorithmic allowance search. A selected candidate
    /// determines this row's rank, coefficient width, QPE precision and costs.
    /// With no selection this row remains the unallocated reference estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocation: Option<super::allocation::SfAllocationInfo>,
    /// Original-source enclosed SF prefix allocation, separate from point bounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sf_enclosed_allocation: Option<super::allocation::enclosed::Info>,
    /// Native nested SF coefficient-register replacement error. Absent for
    /// other encodings and old results; does not bound all circuit synthesis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient_precision: Option<CoefficientPrecisionInfo>,
    /// Actual finite-table SF operator enclosure on explicit enclosed factor jobs.
    /// Replaces separate coefficient/normal-ordering terms; not full circuit error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sf_operator_bound: Option<super::active_bound::SfOperatorBound>,
    /// Actual DF operator enclosure on explicit finite-angle enclosed factor jobs.
    /// Replaces overlapping truncation/coefficient/rotation/shift terms once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_operator_bound: Option<super::active_bound::DfOperatorBound>,
    /// Actual selected-fit finite THC comparison; legacy representation terms
    /// become descriptive only. Full native job replay authenticates this record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_operator_bound: Option<super::active_bound::ThcOperatorBound>,
    /// Native DF spectral-coefficient replacement at fixed ideal rotations.
    /// Absent for other encodings and old results; excludes rotation synthesis.
    /// Descriptive only when `df_operator_bound` replaces its budget contribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_coefficient_precision: Option<DfCoefficientPrecisionInfo>,
    /// Native THC triangular coefficient replacement, at fixed ideal orbitals.
    /// Absent in old results and other encodings; not total circuit accuracy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_coefficient_precision: Option<super::thc_precision::Info>,
    /// Opt-in DF orbital-angle replacement; separate from coefficient error.
    /// Descriptive only when `df_operator_bound` replaces its budget contribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_rotation_precision: Option<super::df_rotation::DfRotationPrecisionInfo>,
    /// Opt-in THC orbital-angle witnesses and separate replacement bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_rotation_precision: Option<super::thc_precision::RotationInfo>,
    /// Opt-in flagged THC preparation and explicit-width logical-cost witness.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_preparation: Option<super::thc_precision::PreparationInfo>,
    /// Actual local-fit diagnostics for opt-in THC; absent for SF/DF and old files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_fit: Option<ThcFitInfo>,
    /// Additive energy restoration for the ideal named block encoding,
    /// in Hartree. Absent in older results; not an uncertainty or computed QPE result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_offset: Option<EncodingEnergyOffset>,
    /// Explicit serial magic-state-factory scenario. Legacy data-only counts
    /// below retain their convention; this separate scenario includes storage,
    /// factory work and modeled idle errors. Absent in older results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factory: Option<FactoryInfo>,
    /// Prospective energy budget for this encoding's actual Hamiltonian:
    /// fixed T-prime for SF/DF, fixed normal-ordered h for THC. Includes
    /// representation-specific errors; omitted contributions prevent a full accuracy
    /// claim. Absent in older results. Not the classical `unc` or a shared
    /// budget shared by all encodings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
    /// `"single-factorization"`, `"double-factorization"` or `"tensor-hypercontraction"`.
    pub encoding: String,
    /// Coefficient register width `ℵ`; absent on older results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient_bits: Option<u32>,
    /// DF/THC Givens-angle width `β`; absent for SF and older results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_bits: Option<u32>,
    /// Legacy automatically selected or native explicitly requested root width `b_r`.
    /// Distinct from the DF/THC Givens-angle width; absent on older results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preparation_rotation_bits: Option<u32>,
    /// Factor count `L` for SF/DF; leaf count `M` for THC.
    pub rank: usize,
    /// Eigenvectors kept by the second factorization, `Ξ`; absent for the
    /// single factorization and THC, which have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eigenvectors: Option<usize>,
    /// The named encoding's normalization, `λ`.
    pub lambda: f64,
    /// Its one-body part, over the corrected operator `T′`.
    pub lambda_one_body: f64,
    /// Its two-body part: SF/DF `¼ Σ_l (Σ|coefficients of vector l|)²`,
    /// or THC `½ Σ_mu,nu |Z_tilde_mu,nu|`.
    pub lambda_two_body: f64,
    /// Toffolis per step of the walk operator.
    pub toffolis_per_step: u64,
    /// Walk steps, `⌈π·λ/(2ε)⌉` at this encoding's `λ`.
    pub steps: u64,
    /// Toffolis for the whole computation.
    pub toffolis: u64,
    /// Logical qubits, ancillas included.
    pub logical_qubits: u64,
    /// Surface-code distance meeting the target failure probability over
    /// the Toffoli count.
    pub code_distance: u32,
    /// Physical data qubits for the logical register set. **Excludes
    /// magic-state factories**, as `model` says.
    pub physical_qubits: u64,
    /// Wall-clock seconds, one syndrome cycle per unit distance per Toffoli.
    pub seconds: f64,
    /// The formulas, constants and sources that produced these numbers.
    pub model: String,
}

/// Coefficient-only error model for the actual nested SF alias preparations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoefficientPrecisionInfo {
    /// Versioned native model identifier.
    pub method: String,
    /// Shared root/conditional keep-register width.
    pub coefficient_bits: u32,
    /// Number of symmetry-unique spatial pairs per conditional table.
    pub orbital_pairs: usize,
    /// One-body branch, then input factors in their original order.
    pub branches: Vec<CoefficientBranchInfo>,
    /// Total root coefficient-change bound in Hartree.
    pub root_bound: f64,
    /// Total weighted conditional-operator bound in Hartree.
    pub conditional_bound: f64,
    /// Linear sum in Hartree. Normally included in the Numeric budget; when
    /// `EncodingInfo::sf_operator_bound` is present this is descriptive only,
    /// replaced by that enclosed term rather than added again.
    pub bound: f64,
    /// Operator convention and explicit exclusions.
    pub convention: String,
}

/// Coefficient-only DF error model, distinct from SF orbital-pair preparation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfCoefficientPrecisionInfo {
    /// Versioned native spectral-alias model identifier.
    pub method: String,
    /// Shared root/conditional keep-register width.
    pub coefficient_bits: u32,
    /// Compact sampler row to original branch label, one-body first. Empty
    /// factors have diagnostics but no row; length is the costed DF rank + 1.
    /// Empty when reading a pre-compaction report, which cache reuse must refresh.
    #[serde(default)]
    pub root_labels: Vec<usize>,
    /// Eigenvalue labels per conditional: one-body dimension, then each original
    /// factor's retained count. Empty factors retain zero-count diagnostic labels.
    pub conditional_eigenvalues: Vec<usize>,
    /// One-body branch followed by input factors, including empty spectra.
    pub branches: Vec<CoefficientBranchInfo>,
    /// Summed root-weight replacement contribution in Hartree.
    pub root_bound: f64,
    /// Summed conditional-spectrum replacement contribution in Hartree.
    pub conditional_bound: f64,
    /// Linear sum in Hartree, normally included once in the Numeric budget.
    /// Descriptive only when `EncodingInfo::df_operator_bound` is present.
    pub bound: f64,
    /// Fixed-rotation/operator/offset conventions and explicit exclusions.
    pub convention: String,
}

/// Per-root-label diagnostics of a nested coefficient preparation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoefficientBranchInfo {
    /// Original unnormalized label weight in Hartree.
    pub original_weight: f64,
    /// Finite root sampler's unnormalized label weight in Hartree.
    pub encoded_weight: f64,
    /// Normalized coefficient L1 difference (matrix entries for SF, spectrum for DF).
    pub l1_error: f64,
    /// Ideal normalized coefficient L1 norm in the encoding's coefficient basis.
    pub ideal_norm: f64,
    /// Finite normalized coefficient L1 norm in the encoding's coefficient basis.
    pub encoded_norm: f64,
    /// Root-weight replacement contribution in Hartree.
    pub root_bound: f64,
    /// Weighted conditional-operator contribution in Hartree.
    pub conditional_bound: f64,
}

/// Scalar restoration for an ideal named block encoding. All numeric
/// fields are Hartree. Add `total` to the unnormalized encoded eigenvalue, not
/// to a classical total energy. Finite-register/synthesis errors remain separate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EncodingEnergyOffset {
    /// Trace of the corrected spatial one-body operator T-prime.
    pub one_body_trace: f64,
    /// Minus one half of the sum of squared spatial factor traces;
    /// for THC, minus one half of the signed normalized core sum.
    pub factor_centering: f64,
    /// SF/DF positive identity restoration from 2 A² - I, equal to lambda_two_body.
    /// Zero for the nonorthogonal THC convention.
    pub amplification: f64,
    /// Nuclear repulsion, included exactly once.
    pub nuclear_repulsion: f64,
    /// Already-folded electronic frozen-core constant, excluding nuclei.
    pub core_energy: f64,
    /// Sum of the five preceding contributions.
    pub total: f64,
    /// Versioned operator, sign and normalization convention; not a circuit artifact.
    pub convention: String,
}

/// Native THC fit used by one resource encoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ThcFitInfo {
    /// Optional native ascending-rank decision, separate from local-fit stopping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_search: Option<ThcRankSearchInfo>,
    /// Versioned objective and fitting algorithm, not a published optimizer implementation.
    pub method: String,
    /// Fully materialized controls; their values also enter the canonical identity.
    pub settings: super::job::ThcSpec,
    /// residual_target, stationary, iteration_limit or line_search_stalled.
    pub stop: String,
    /// Actual accepted nonlinear updates; the initial linear fit is not a step.
    pub accepted_steps: usize,
    /// Half squared relative residual for the initial fit and accepted updates.
    pub loss_history: Vec<f64>,
    /// Final relative residual for settings.objective, not a Hartree error.
    pub relative_residual: f64,
    /// Factor residual reported separately for integral-objective fits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor_relative_residual: Option<f64>,
    /// Final projected-gradient norm, not an accuracy certificate.
    pub gradient_norm: f64,
    /// Final smallest/largest product-metric eigenvalue ratio.
    pub metric_ratio: f64,
    /// Separate fixed-normal-ordered-h replacement bound, also in the encoding budget.
    pub replacement_error: super::error_term::ErrorTerm,
}

/// Recorded THC rank search against an allocated fixed-one-body error bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ThcRankSearchInfo {
    /// Versioned order, initializer and selection rule.
    pub method: String,
    /// Positive allowance in Hartree; excludes prior and omitted errors.
    pub replacement_target_ha: f64,
    /// First searched rank in the actual full/active spatial basis.
    pub min_rank: usize,
    /// Inclusive caller-supplied rank ceiling.
    pub max_rank: usize,
    /// Rank of the actual fitted operator costed by the encoding.
    pub selected_rank: usize,
    /// True only if its measured replacement bound meets the allowance.
    pub met: bool,
    /// All completed candidate fits, in ascending rank order.
    pub candidates: Vec<ThcRankCandidateInfo>,
}

/// One measured local-fit outcome in a native THC rank decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ThcRankCandidateInfo {
    /// Number of leaves fitted.
    pub rank: usize,
    /// Local-fit stopping reason, not the rank-search outcome.
    pub stop: String,
    /// Number of accepted local steps.
    pub accepted_steps: usize,
    /// Relative residual of the selected objective.
    pub relative_residual: f64,
    /// Relative factor residual for this candidate.
    pub factor_relative_residual: f64,
    /// Fixed-normal-ordered-h replacement bound in Hartree.
    pub replacement_bound_ha: f64,
}

/// One native factory scenario, not a compiled layout or hardware guarantee.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum FactoryInfo {
    /// A level and distance meet the explicitly stated heuristic model.
    Estimated {
        /// Counts and expected times under that model.
        resources: FactoryResources,
        /// Noise, scheduling, sources and omissions.
        model: String,
    },
    /// The bounded search cannot support the requested target.
    Unavailable {
        /// Why no physical count is reported.
        reason: String,
        /// The model that was attempted, including its search limits.
        model: String,
    },
    /// Magic-state cultivation (`resource.factory_model = "cultivation"`):
    /// the printed table's per-state error, discard rate and attempts. Not a
    /// physical count: no qubits and no time are reported.
    Cultivated {
        /// The table's quantities for the encoding's `T` states.
        resources: super::costing::CultivationResources,
        /// Sources, assumptions and the quantities refused by name.
        model: String,
    },
}

/// Ideal independent-input distillation profile for one concatenation level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DistillationLevelInfo {
    /// Input Z-error probability.
    pub input_error: f64,
    /// Ideal check acceptance probability.
    pub acceptance: f64,
    /// Output error conditional on acceptance, excluding circuit faults.
    pub output_error: f64,
    /// Serial preparation work including rejected batches, in d-cycle steps.
    pub expected_steps_per_output: f64,
    /// Raw states consumed including retries at all lower levels.
    pub expected_raw_states_per_output: f64,
}

/// Counts for the explicitly modeled serial factory, with one common distance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FactoryResources {
    /// Concatenation levels (zero for a zero-Toffoli job).
    pub levels: u32,
    /// Selected odd code distance.
    pub distance: u32,
    /// Four T states per Toffoli.
    pub t_states: u64,
    /// Algorithm tiles plus the additional Toffoli ancilla.
    pub data_tiles: u64,
    /// The reusable distillation block's tiles.
    pub factory_tiles: u64,
    /// Intermediate and ready-to-consume state storage.
    pub buffer_tiles: u64,
    /// Physical data-register qubits including measurement qubits.
    pub data_qubits: u64,
    /// Physical factory qubits including measurement qubits.
    pub factory_qubits: u64,
    /// Physical storage qubits including measurement qubits.
    pub buffer_qubits: u64,
    /// Sum of data, factory and storage; excludes routing/injection infrastructure.
    pub total_qubits: u64,
    /// Expected serial runtime, not a deadline bound.
    pub expected_seconds: f64,
    /// Part of the expected runtime spent preparing distilled states.
    pub expected_factory_seconds: f64,
    /// Expected syndrome-extraction cycles, including preparation waits.
    pub expected_code_cycles: f64,
    /// Expected raw injected states consumed.
    pub expected_raw_states: f64,
    /// Final ideal-protocol output error, excluding logical circuit faults.
    pub output_error: f64,
    /// N_T times ideal output error; dimensionless, not Hartree.
    pub magic_state_failure_estimate: f64,
    /// Phenomenological tile-cycle fault estimate, including idle storage/data.
    pub logical_failure_estimate: f64,
    /// Sum of the two modeled probabilities, not a hardware certificate.
    pub total_failure_estimate: f64,
    /// Target used in the bounded level/distance search.
    pub target_failure: f64,
    /// Ideal profiles in preparation order, from raw inputs upward.
    pub level_profiles: Vec<DistillationLevelInfo>,
}

/// An active space as it was used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ActiveSpaceInfo {
    /// Opt-in enclosed finite-model comparison; not a physical accuracy bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<super::active_bound::ActiveBoundInfo>,
    /// Opt-in actual selected-space correction; never replaces the legacy MP2 value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correction: Option<super::active_correction::ActiveCorrectionInfo>,
    /// Electrons in the active orbitals.
    pub electrons: usize,
    /// Active `[alpha, beta]` electron counts of a restricted open-shell
    /// reference, summing to `electrons`. Absent for a closed-shell reference,
    /// where each is `electrons / 2`. The encoded operator is spin-free and
    /// does not itself select this sector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_electrons: Option<[usize; 2]>,
    /// Active orbital count.
    pub orbitals: usize,
    /// Doubly occupied orbitals folded into the mean field.
    pub core_orbitals: usize,
    /// `"window"`, `"natural"`, `"avas"` or `"entropy"`.
    pub selection: String,
    /// The core's electronic energy, in Hartree.
    pub core_energy: f64,
    /// Natural occupations of the active orbitals, for a natural selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occupations: Option<Vec<f64>>,
    /// Signed MP2 correlation outside a same-sized canonical window, in Hartree.
    /// Its absolute value supplies the default heuristic `active_space` term;
    /// an explicit `correction` or finite-model `bound` supplies the term
    /// instead, never additionally.
    /// For rotated selections this is a proxy, not their discarded correlation
    /// or a rigorous/calibrated truncation bound.
    ///
    /// `null` when no such diagnostic was computed, which
    /// `correlation_outside_omitted` then explains: the correlation outside
    /// the space is unestimated, not zero, and the budget carries no
    /// `active_space` term for it. A space that leaves nothing outside is
    /// `null` as well, with a reason that says so: nothing was computed.
    /// Every closed-shell selection records a number here.
    pub correlation_outside: Option<f64>,
    /// Why `correlation_outside` is `null`; absent whenever it is a number.
    /// The budget names this same text where the term would stand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_outside_omitted: Option<String>,
    /// For `avas`: the atomic orbitals projected on, as resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atomic_orbitals: Option<Vec<String>>,
    /// For `avas`: the overlap threshold that decided; for `entropy`: the
    /// fraction of the largest single-orbital entropy that did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// For `entropy`: each active orbital's single-orbital entropy, from its
    /// natural occupation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropies: Option<Vec<f64>>,
    /// For `avas`: each active orbital's overlap with the chosen span.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projections: Option<Vec<f64>>,
}

/// A real-time evolution's product-formula step bound.
///
/// Everything here is either exact arithmetic over the qubit Hamiltonian's
/// terms or a bound proven from it; `model` says which, and what is left out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DynamicsInfo {
    /// Qubits: one per spin orbital.
    pub qubits: usize,
    /// Pauli terms in the mapped Hamiltonian.
    pub terms: usize,
    /// Evolution time in atomic units.
    pub time_au: f64,
    /// The same time in femtoseconds, for a reader.
    pub time_fs: f64,
    /// The operator-norm error the step count guarantees.
    pub error: f64,
    /// `"first"` or `"second"`: the order `steps` is for.
    pub order: String,
    /// Steps at the requested order.
    pub steps: u64,
    /// Steps a first-order formula would need.
    pub steps_first_order: u64,
    /// Steps a second-order formula would need.
    pub steps_second_order: u64,
    /// Exponentials `exp(−iθP)` executed at the requested order.
    pub exponentials: u64,
    /// `Σ_{γ<γ'} ‖[H_γ, H_γ']‖`, exactly.
    pub commutator_sum_first: f64,
    /// The second-order nested-commutator sum, as an upper bound.
    pub commutator_sum_second: f64,
    /// `Σ|c|` of the qubit Hamiltonian.
    pub one_norm: f64,
    /// Formulas, confidence basis, and what is not included.
    pub model: String,
}

/// Population analysis.
///
/// # These are conventions, not measurements
///
/// An atomic charge is not an observable — the electron density is, and how much
/// of it belongs to each nucleus is a choice. Two schemes are reported rather
/// than one precisely because they disagree: a reader seeing both learns
/// something true that a single number would have hidden.
///
/// Mulliken in particular must **never** be compared across basis sets. It
/// splits the overlap population evenly between centres regardless of how
/// different they are, and drifts without limit as the basis grows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Properties {
    /// Requested native atom-pair indices, or an explicit diagnostic refusal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bond_orders: Option<super::bond_order::BondOrderResult>,
    /// Mulliken partial charges, per atom, in the input's atom order.
    pub mulliken: Vec<f64>,
    /// Löwdin partial charges. Better behaved with basis size; prefer these
    /// when only one number is wanted.
    pub lowdin: Vec<f64>,
    /// Mulliken spin populations, when the reference is open-shell.
    ///
    /// The quantitative answer to "where is the unpaired electron", and what a
    /// broken-symmetry calculation exists to produce. Absent for a closed shell,
    /// where it is identically zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<Vec<f64>>,
    /// The electric dipole moment, when the reference density is available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dipole: Option<DipoleBlock>,
    /// The traceless electric quadrupole moment, beside the dipole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadrupole: Option<QuadrupoleBlock>,
    /// The traceless electric octupole moment, beside the quadrupole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub octupole: Option<OctupoleBlock>,
    /// Traceless Buckingham electric hexadecapole; absent in older results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hexadecapole: Option<HexadecapoleBlock>,
    /// Explicitly requested compact multipoles, or a typed refusal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multipoles: Option<MultipoleResult>,
    /// Charges fitted to the electrostatic potential, when `task.charges`
    /// asked for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub esp: Option<EspBlock>,
    /// Explicitly constrained two-stage RESP; distinct from legacy stage one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resp: Option<RespResult>,
    /// Charges partitioned from the density against spherical free atoms,
    /// when `task.charges` asked for `hirshfeld` or `cm5`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hirshfeld: Option<HirshfeldBlock>,
    /// Native Becke fuzzy-cell populations, or a typed diagnostic refusal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub becke: Option<BeckeResult>,
    /// Native attraction-basin integration and explicit atomic associations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bader: Option<super::bader::BaderResult>,
    /// Native iterative Hirshfeld populations, including explicit failures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hirshfeld_i: Option<super::hirshfeld_i::HirshfeldIResult>,
    /// Localised occupied orbitals, when `task.localize` asked for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub localized: Option<LocalizedBlock>,
    /// Every orbital's irrep, when `task.irreps` asked for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irreps: Option<IrrepBlock>,
}

/// Requested native Cartesian multipoles, separate from the legacy tensors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MultipoleResult {
    /// Every requested rank was evaluated from the reference density.
    Computed {
        /// Compact tensors, units, normalization and origin.
        #[serde(flatten)]
        data: MultipoleBlock,
    },
    /// A requested diagnostic failed; the converged energy can still be used.
    Unavailable {
        /// Canonical requested ranks; no missing rank is interpreted as zero.
        ranks: Vec<u8>,
        /// Typed reason for failure.
        error: QError,
    },
}

/// A set of compact, symmetric Cartesian electric multipoles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MultipoleBlock {
    /// Versioned normalization and packing convention.
    pub convention: String,
    /// `scf-spin-summed`; also a reference-density property on correlated jobs.
    pub density: String,
    /// `centre-of-nuclear-charge` or `explicit-bohr`.
    pub origin_kind: String,
    /// Actual origin, in bohr in the evaluated geometry's coordinate frame.
    pub origin_bohr: [f64; 3],
    /// Ranks in ascending order, each containing every unique component.
    pub moments: Vec<MultipoleMoment>,
}

/// One rank of raw and Buckingham-traceless charge moments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MultipoleMoment {
    /// Tensor rank.
    pub rank: u8,
    /// Atomic unit label, `e*bohr^rank` with the actual integer rank.
    pub unit: String,
    /// Index counts sorted by descending x then descending y power.
    /// Values are tensor components without multinomial factors.
    pub components: Vec<MultipoleComponent>,
}

/// One permutation-independent tensor component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MultipoleComponent {
    /// Numbers of x, y and z indices, summing to the tensor rank.
    pub powers: [u8; 3],
    /// Raw moment, in the rank's atomic units.
    pub raw_au: f64,
    /// Traceless Buckingham moment, in the rank's atomic units.
    pub traceless_au: f64,
}

/// Requested Becke analysis; an unavailable diagnostic is never silently omitted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BeckeResult {
    /// Quadrature completed; no population renormalization or accuracy claim.
    Computed {
        /// Charges, spin and actual quadrature diagnostics.
        #[serde(flatten)]
        data: BeckeBlock,
    },
    /// The density, grid, memory or cancellation contract could not be met.
    Unavailable {
        /// Typed failure, distinct from the converged SCF energy.
        error: QError,
    },
}

/// Becke populations on a molecular quadrature, in input atom order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BeckeBlock {
    /// Versioned partition and integration convention.
    pub method: String,
    /// Nuclear charge minus integrated population, in elementary charges.
    pub charges: Vec<f64>,
    /// Unrenormalized atomic electron populations.
    pub populations: Vec<f64>,
    /// Integrated alpha-minus-beta populations, if supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<Vec<f64>>,
    /// Total density integrated on this same grid.
    pub electrons: f64,
    /// Molecular electron count for comparison; not imposed on the quadrature.
    pub expected_electrons: f64,
    /// Signed integrated-minus-expected count, not a per-atom error bound.
    pub electron_difference: f64,
    /// Total spin density integrated on this grid, if supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integrated_spin: Option<f64>,
    /// Molecular alpha-minus-beta count for comparison, if supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_spin: Option<f64>,
    /// Fully materialized quadrature controls, independent of the SCF grid.
    pub grid: super::job::GridSpec,
    /// Actual retained molecular quadrature points.
    pub points: usize,
}

/// The orbitals labelled by the irreps of the abelian point group.
///
/// Labels rather than energies re-sorted by symmetry: the orbital order is
/// the coefficient matrix's, so a label sits beside the energy the `diag`
/// block already lists at the same index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IrrepBlock {
    /// The abelian group the labels are irreps of, e.g. `C2v`. `C1` labels
    /// everything `A`.
    pub group: String,
    /// The operations the characters were measured under, in the character
    /// table's order.
    pub operations: Vec<String>,
    /// One label per orbital in coefficient order — the restricted set, or
    /// the alpha set of an unrestricted reference. `?` where the characters
    /// name no irrep.
    pub labels: Vec<String>,
    /// The beta set's labels, for an unrestricted reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta_labels: Option<Vec<String>>,
    /// The largest distance any character sat from `±1`: quadrature noise
    /// for a symmetric set, the degree of mixing for one that is not.
    pub deviation: f64,
}

/// The orbital table of the reference an export was written from: energies
/// and occupations, without the coefficients.
///
/// The level diagram and the HOMO/LUMO a viewer labels are read from here; the
/// coefficients stay in the molden or checkpoint file, which exists to carry
/// them and which this block summarizes rather than replaces. Offered only
/// beside an export because those jobs bypass the result store: a table on
/// every result would put a cached document from before it existed one field
/// short of a fresh run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct OrbitalsBlock {
    /// `restricted` (one set, occupations 2 or 0), `unrestricted` (an alpha
    /// and a beta set, occupations 1 or 0), `restricted-open` (one set,
    /// occupations 2, 1 or 0) or `natural` (the one set of a multireference
    /// job: core orbitals at 2, the natural orbitals of the active space by
    /// descending occupation, external orbitals at 0, **not** in ascending
    /// energy; the energies are expectation values of the mean-field Fock
    /// operator of the job's density and `homo` is the last orbital holding
    /// one electron or more).
    pub reference: String,
    /// One set for a restricted or restricted-open reference, alpha then beta
    /// for an unrestricted one.
    pub sets: Vec<OrbitalSetInfo>,
}

/// One orbital set, in ascending energy: the order of the coefficients in the
/// exported file and of `props.irreps` labels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct OrbitalSetInfo {
    /// `alpha` or `beta` for an unrestricted set; absent for a set that holds
    /// both spins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<String>,
    /// Orbital energies, Hartree.
    pub energies: Vec<f64>,
    /// Electrons in each orbital.
    pub occupations: Vec<f64>,
    /// Zero-based index of the highest occupied orbital; absent when the set
    /// holds no electron.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub homo: Option<usize>,
    /// Zero-based index of the lowest unoccupied orbital above the HOMO;
    /// absent when the basis has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lumo: Option<usize>,
}

/// Hirshfeld's stockholder partition, and its CM5 correction when asked.
///
/// An atomic charge is not an observable; a partition is a convention, and
/// this block carries the two numbers that say how well the convention was
/// carried out — the electron counts the grid integrated the molecule and
/// the reference atoms to. Both should be the electron count; the gap is
/// the quadrature error every charge here inherits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HirshfeldBlock {
    /// `"hirshfeld"` or `"cm5"`, as requested.
    pub scheme: String,
    /// The Hirshfeld charges, one per atom in input order.
    pub charges: Vec<f64>,
    /// The CM5 charges, present when the scheme was `cm5`: the Hirshfeld
    /// charges plus Marenich's pairwise bond-order correction, which sums
    /// to zero over the molecule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cm5: Option<Vec<f64>>,
    /// `∫ρ` on the grid, against the molecule's electron count.
    pub electrons: f64,
    /// `∫Σ_A ρ_A⁰` on the grid, against the same count.
    pub promolecule_electrons: f64,
    /// Grid points integrated over.
    pub points: usize,
}

/// Localised occupied orbitals: the chemistry of a determinant made legible
/// as cores, bonds and lone pairs, each with a centroid, a spread and the
/// atoms it lives on. The density and every energy are unchanged by the
/// rotation that produced them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct LocalizedBlock {
    /// `boys` or `pipek-mezey`.
    pub scheme: String,
    /// The scheme's functional at the canonical orbitals.
    pub functional_before: f64,
    /// The functional at the localised ones, larger.
    pub functional_after: f64,
    /// Jacobi sweeps taken.
    pub sweeps: usize,
    /// One entry per occupied orbital.
    pub orbitals: Vec<LocalizedOrbital>,
}

/// One localised orbital.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct LocalizedOrbital {
    /// `⟨i|r|i⟩` in bohr.
    pub centroid_bohr: [f64; 3],
    /// `⟨i|r²|i⟩ − |⟨i|r|i⟩|²` in bohr².
    pub spread_bohr2: f64,
    /// Mulliken population on each atom, in atom order, summing to one.
    pub populations: Vec<f64>,
}

/// The traceless (Buckingham) electric quadrupole moment of the molecule,
/// `Θ_kl = ½ Σ q (3 r_k r_l − r² δ_kl)`.
///
/// About the centre of nuclear charge, as the dipole is: a quadrupole is
/// origin-independent only for a species with neither charge nor dipole, so
/// the origin travels with the tensor. Symmetric and traceless by
/// construction; `zz` of a linear molecule along `z` is the number the
/// literature quotes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QuadrupoleBlock {
    /// `Θ` in atomic units (`e·a₀²`), rows and columns `x`, `y`, `z`.
    pub au: [[f64; 3]; 3],
    /// `Θ` in Debye·ångström, the `10⁻²⁶ esu·cm²` of the older literature.
    pub debye_angstrom: [[f64; 3]; 3],
    /// The origin the moment is taken about, in bohr: the centre of nuclear
    /// charge.
    pub origin_bohr: [f64; 3],
}

/// The default route, for documents written before the field.
fn finite_field() -> String {
    "finite-field".to_owned()
}

/// The static dipole polarizability, `α_ij = ∂μ_i/∂F_j`.
///
/// A response obtained from six SCF runs in applied fields or from the
/// coupled-perturbed equations at one converged reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PolarizabilityBlock {
    /// `finite-field` or `analytic`: how the derivative was taken.
    #[serde(default = "finite_field")]
    pub method: String,
    /// Krylov iterations per field direction, for the analytic
    /// route; absent for the finite-field one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<Vec<usize>>,
    /// Native CPKS diagnostics; absent for older documents and other routes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kohn_sham: Option<KohnShamResponseBlock>,
    /// `α` in atomic units (`e²a₀²/E_h`), symmetrized, rows and columns
    /// `x`, `y`, `z`.
    pub au: [[f64; 3]; 3],
    /// `ᾱ = tr(α)/3`, the isotropic mean.
    pub isotropic_au: f64,
    /// `Δα`, the anisotropy. Zero for a spherical top.
    pub anisotropy_au: f64,
    /// The field the central difference was taken at, in atomic units;
    /// zero for the analytic route, which takes no field step.
    ///
    /// Part of the job's identity, and reported for the same reason a
    /// finite-difference gradient reports its step: the truncation is `O(F²)`,
    /// so a number without its field has no error bar.
    pub field_au: f64,
    /// Largest `|α_ij − α_ji|` before symmetrization.
    ///
    /// Exactly zero for an exact second derivative of a smooth energy. Screened
    /// XC stationarity equations may also contribute nonvariational asymmetry;
    /// this is not solely a solver residual or an accuracy bound.
    pub asymmetry: f64,
}

/// Diagnostics of native static coupled-perturbed Kohn–Sham response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct KohnShamResponseBlock {
    /// Versioned solver identity, not a physical-accuracy certificate.
    pub algorithm: String,
    /// `RKS` (shared rotation) or `UKS` (coupled independent spin rotations).
    pub reference: String,
    /// Raw unsymmetrized response: row is applied field, column is dipole
    /// component, in e²a₀²/E_h. The parent `au` retains its symmetric contract.
    pub raw_au: [[f64; 3]; 3],
    /// Largest verified true, unpreconditioned relative orbital-equation residual.
    pub relative_residual: f64,
    /// Required ceiling for that residual, not a property error bound.
    pub tolerance: f64,
}

/// Diagnostics of native restricted, coupled-spin or shared-orbital HF response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HartreeFockResponseBlock {
    /// Versioned electronic solver identity, not an accuracy certificate.
    pub algorithm: String,
    /// `RHF`, `UHF` or `ROHF`; the latter uses nonredundant shared rotations.
    pub reference: String,
    /// Raw unsymmetrized response in a0^3, applied-field row/dipole column.
    pub raw_au: [[f64; 3]; 3],
    /// CG iterations in x, y, z field order.
    pub iterations: Vec<usize>,
    /// Largest relative residual from the CG recurrence. Unlike the native
    /// CPKS field, this is not an independently recomputed true residual.
    pub relative_residual: f64,
    /// Electronic residual ceiling, not a property error bound.
    pub tolerance: f64,
}

/// Static first dipole hyperpolarizability, `β_ijk = −∂³E/∂F_i∂F_j∂F_k`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HyperpolarizabilityBlock {
    /// `finite-field`; no analytic or frequency-dependent response is implied.
    pub method: String,
    /// Fully permutation-symmetrized tensor in `e³ a₀³ / E_h²`, axes x, y, z.
    pub au: [[[f64; 3]; 3]; 3],
    /// Cartesian field component used by the central stencil, in atomic units.
    pub field_au: f64,
    /// Maximum permutation spread before averaging; not an accuracy bound.
    pub asymmetry: f64,
    /// Number of dipoles evaluated by the response stencil (including zero).
    pub evaluations: usize,
}

/// Fourth-rank Buckingham electric moment, with every Cartesian permutation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HexadecapoleBlock {
    /// Tensor Φ_ijkl in e·a₀⁴; indices x, y, z. Symmetric and pair-traceless.
    pub au: [[[[f64; 3]; 3]; 3]; 3],
    /// The same tensor in Debye·ångström³.
    pub debye_angstrom_cubed: [[[[f64; 3]; 3]; 3]; 3],
    /// Centre of nuclear charge in the input frame, in bohr.
    /// Moving this origin alone generally changes the moment.
    pub origin_bohr: [f64; 3],
}

/// The traceless electric octupole moment of the molecule.
///
/// The leading term of the field of a molecule whose charge, dipole *and*
/// quadrupole all vanish — methane and neopentane are the textbook cases, where
/// symmetry kills every lower moment and this is the whole electrostatics.
///
/// Ten of the twenty-seven components are distinct, the tensor being symmetric
/// under every permutation of its indices; all twenty-seven are reported
/// because a consumer indexing `[k][l][m]` should not have to know the
/// convention that packs them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct OctupoleBlock {
    /// `Ω` in atomic units (`e·a₀³`), indices `x`, `y`, `z`.
    pub au: [[[f64; 3]; 3]; 3],
    /// `Ω` in Debye·ångström², the `10⁻³⁴ esu·cm³` of the older literature.
    pub debye_angstrom_squared: [[[f64; 3]; 3]; 3],
    /// The origin the moment is taken about, in bohr: the centre of nuclear
    /// charge. An octupole is origin-independent only when the charge, the
    /// dipole and the quadrupole all vanish, which is a stronger condition than
    /// either lower moment needs — so the origin is not optional information.
    pub origin_bohr: [f64; 3],
}

/// Native two-stage RESP, with typed diagnostic failure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RespResult {
    /// Both stages converged; stage-two charges are the final result.
    Computed {
        /// Chemical choices, reference density and stage diagnostics.
        #[serde(flatten)]
        data: Box<RespBlock>,
    },
    /// Explicit per-conformer variables, never a fictitious shared charge vector.
    ComputedMapped {
        /// Canonical variable map, joint stages and per-conformer provenance.
        #[serde(flatten)]
        data: Box<RespMappedBlock>,
    },
    /// The energy is retained but no partial charge fit is supplied.
    Unavailable {
        /// Typed reason for refusal.
        error: QError,
    },
}

/// Both stages of the native explicitly constrained RESP fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RespBlock {
    /// Versioned fit convention.
    pub method: String,
    /// `scf-spin-summed`, including on correlated-energy jobs.
    pub density: String,
    /// Canonical zero-based caller assertions; no inferred connectivity.
    pub settings: super::job::RespSpec,
    /// Number of shared native Connolly-surface samples.
    pub points: usize,
    /// Weakly restrained first-stage result.
    pub stage_one: RespStage,
    /// Final charges, including untouched frozen stage-one values.
    pub stage_two: RespStage,
    /// Stage two had no free atoms; its charges equal stage one without a solve.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stage_two_skipped: bool,
    /// Present for automatic assignment from an explicit topology.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<RespTopologyBlock>,
    /// Joint-fit diagnostics, absent on existing single-geometry requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensemble: Option<RespEnsembleBlock>,
    /// Final point-charge dipole about the nuclear-charge centre, in e bohr.
    pub dipole_au: [f64; 3],
}

/// Conformer provenance; the owning result defines charge-variable semantics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RespEnsembleBlock {
    /// Canonical explicit request (relative weights have maximum one).
    pub input: super::job::RespEnsembleSpec,
    /// Native AO basis used for every reference density.
    pub basis: String,
    /// Primary geometry first, then additional geometries in request order.
    pub conformers: Vec<RespConformerBlock>,
    /// Actual retained-provider references, primary first; absent for ordinary SCF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained: Option<RespRetainedEnsemble>,
}

/// Native retained-interaction provenance for a joint charge fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RespRetainedEnsemble {
    /// Versioned composition and full-reference interpretation.
    pub convention: String,
    /// One entry per conformer, in the same primary-first order.
    pub references: Vec<RespRetainedReference>,
    /// Explicit density, provider, fitting and physical-accuracy limitations.
    pub model: String,
}

/// One actual full SCF density and the native provider that generated it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RespRetainedReference {
    /// Restricted, unrestricted or ROHF full reference, never an active/MP2 density.
    pub reference: String,
    /// Ordered overlap, total density and available separate spin densities.
    pub density_hash: String,
    /// Source/provider-only record; family selection, properties and resources absent.
    pub source: Box<super::interaction::InteractionInfo>,
}

/// Geometry-specific residuals and final point-charge dipole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RespConformerBlock {
    /// Full native molecule content hash, including geometry, charge and spin.
    pub molecule_hash: String,
    /// Positive normalized objective weight (sum one).
    pub weight: f64,
    /// Number of native surface samples for this geometry.
    pub points: usize,
    /// Unweighted stage-one residual RMS, in Hartree per unit probe charge.
    pub stage_one_rms: f64,
    /// Stage-one RMS divided by this geometry's potential RMS.
    pub stage_one_relative_rms: f64,
    /// Unweighted stage-two residual RMS.
    pub stage_two_rms: f64,
    /// Stage-two RMS divided by this geometry's potential RMS.
    pub stage_two_relative_rms: f64,
    /// Final dipole about this geometry's nuclear-charge centre, in e bohr.
    pub dipole_au: [f64; 3],
    /// Additional native SCF evaluation. Primary SCF is reported by the root job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scf: Option<RespConformerScf>,
}

/// Native reference diagnostics, not a correlated energy or accuracy certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RespConformerScf {
    /// Converged native SCF total energy, in Hartree.
    pub energy_hartree: f64,
    /// SCF iterations performed.
    pub iterations: u32,
    /// Final SCF commutator residual.
    pub residual: f64,
    /// unchecked, stable, unstable, or unconverged (stability analysis only).
    pub stability: String,
}

/// Charges and numerical diagnostics for one RESP stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RespStage {
    /// Charges in input atom order, in e.
    pub charges: Vec<f64>,
    /// Nonlinear bordered solves performed.
    pub iterations: usize,
    /// Non-hydrogen hyperbolic restraint strength, in atomic units.
    pub strength: f64,
    /// Hyperbolic width, in e.
    pub width: f64,
    /// Last bordered system's absolute eigenvalue ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditioning: Option<f64>,
    /// Potential residual RMS, in Hartree per unit probe charge.
    pub rms: f64,
    /// Residual RMS divided by sampled potential RMS.
    pub relative_rms: f64,
    /// Scaled nonlinear KKT stationarity residual; not an accuracy certificate.
    pub stationarity: f64,
    /// Signed fitted-minus-molecular charge residual, in e.
    pub charge_residual: f64,
}

/// Explicit mapped-conformer fit with no aggregate atomic charge vector/dipole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RespMappedBlock {
    /// Versioned variable, weight and constraint convention.
    pub method: String,
    /// Full SCF spin-summed reference, not a correlated-density fit.
    pub density: String,
    /// Canonical zero-based explicit sharing and free-site assertions.
    pub settings: super::job::RespVariablesSpec,
    /// Total samples, before conformer weighting.
    pub points: usize,
    /// Weakly restrained first-stage charges and joint diagnostics.
    pub stage_one: RespMappedStage,
    /// Final charges with each frozen first-stage value preserved.
    pub stage_two: RespMappedStage,
    /// No sites were selected for the second solve.
    pub stage_two_skipped: bool,
    /// Actual geometry, density-provider and unweighted residual provenance.
    pub ensemble: RespEnsembleBlock,
}

/// Joint numerical diagnostics and primary-first charge vectors for one stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RespMappedStage {
    /// Charges in conformer/atom order, in elementary charges.
    pub charges: Vec<Vec<f64>>,
    /// Nonlinear bordered solves performed; zero if skipped.
    pub iterations: usize,
    /// Hyperbolic restraint strength before normalized conformer weighting.
    pub strength: f64,
    /// Hyperbolic width, in elementary charges.
    pub width: f64,
    /// Last nonredundant bordered system's absolute eigenvalue ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditioning: Option<f64>,
    /// Independent free-charge variables; zero if skipped.
    pub variables: usize,
    /// Numerical rank of molecular-charge equations; not an accuracy certificate.
    pub constraint_rank: usize,
    /// Scaled nonlinear stationarity residual.
    pub stationarity: f64,
    /// Fitted-minus-molecular charge residual for every original conformer.
    pub charge_residuals: Vec<f64>,
    /// Weighted global potential RMS, divided by weighted sample count.
    pub rms: f64,
    /// Global RMS divided by the weighted reference-potential RMS.
    pub relative_rms: f64,
}

/// Topology and complete graph orbits behind automatically derived RESP settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RespTopologyBlock {
    /// Canonical explicitly supplied graph, not inferred bonds.
    pub input: super::job::RespTopologySpec,
    /// Versioned exact graph automorphism algorithm.
    pub orbit_method: String,
    /// Disjoint complete orbit partition, including singletons, in atom order.
    pub orbits: Vec<Vec<usize>>,
    /// Actual search work, not a numerical error estimate.
    pub search_nodes: u64,
}

/// Atom-centred charges fitted to the molecular electrostatic potential.
///
/// The other two charge sets on this result partition a wavefunction; these
/// partition a field, and the fields they were fitted to are reported beside
/// them so a reader can tell how well they did it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EspBlock {
    /// `"chelpg"`, `"mk"` or `"resp"` — the sampling surface and whether the
    /// fit was restrained. Different schemes give different charges, so the
    /// name is part of the answer rather than a note about it.
    pub scheme: String,
    /// One charge per atom in input order, in elementary charges. Sums to the
    /// molecular charge exactly, by construction.
    pub charges: Vec<f64>,
    /// Sample points that survived the exclusion rules.
    pub points: usize,
    /// Root-mean-square deviation of the point-charge potential from the true
    /// one, over those points, in Hartree per unit probe charge.
    pub rms: f64,
    /// The same as a fraction of the root-mean-square potential itself: what
    /// share of the field atom-centred monopoles cannot reproduce.
    pub relative_rms: f64,
    /// Largest over smallest magnitude eigenvalue of the fitted system.
    ///
    /// The honest measure of how determined these charges are. An atom the
    /// sampling surface cannot see barely affects the potential there, so its
    /// charge is barely constrained, and this number says by how much. It is
    /// what the restraint in `"resp"` exists to control.
    pub conditioning: f64,
    /// The dipole the fitted charges alone produce, about the centre of nuclear
    /// charge, in atomic units — comparable term by term with `dipole.au`.
    pub dipole_au: [f64; 3],
}

/// The electric dipole moment of the molecule.
///
/// About the centre of nuclear charge, which makes the value of a charged
/// species well defined: a dipole depends on the origin by the total charge
/// times the displacement, so reporting an ion's dipole without saying where
/// from would report a number with no meaning attached.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DipoleBlock {
    /// Components in atomic units (`e·a₀`), `x`, `y`, `z`.
    pub au: [f64; 3],
    /// Components in Debye.
    pub debye: [f64; 3],
    /// Magnitude in Debye.
    pub magnitude_debye: f64,
    /// The origin the moment is taken about, in bohr: the centre of nuclear
    /// charge.
    pub origin_bohr: [f64; 3],
}

/// The electric dipole moment of a correlated or multireference method's own
/// total energy, by central differences in a uniform electric field:
/// `μ_k = −(E(+F e_k) − E(−F e_k)) / 2F`, each energy the method's total with
/// the reference re-converged in the field and the method re-run on it —
/// the orbital-relaxed (response) dipole of the method, where
/// `props.dipole` stays the reference determinant's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FieldDipoleBlock {
    /// The energy differenced: the job's `multireference.reported` line, or
    /// the correlated method's name.
    pub method: String,
    /// Components, in atomic units (e·a₀).
    pub au: [f64; 3],
    /// Components, in debye.
    pub debye: [f64; 3],
    /// Length, in debye.
    pub magnitude_debye: f64,
    /// The field strength `F`, in atomic units (`engine.field`).
    pub field_au: f64,
    /// Field energies evaluated: six, two per axis.
    pub evaluations: usize,
    /// The origin the field's potential is measured from, in bohr: the
    /// coordinate origin. A charged molecule's dipole depends on it.
    pub origin_bohr: [f64; 3],
}

/// What the permutational-symmetry check of a transformed integral array
/// found and did ([`IntegralSymmetryInfo`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ArraySymmetryInfo {
    /// Largest difference between permutation images as the transformation
    /// left them, relative to the array's largest element.
    pub defect: f64,
    /// Whether the array was replaced by the mean of its images.
    pub symmetrised: bool,
    /// Largest fraction of the derived roundoff bound any difference
    /// reached, when the bound was evaluated: at most one for a symmetrised
    /// array.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_fraction: Option<f64>,
}

/// The records of a Hamiltonian's two arrays.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HamiltonianSymmetryInfo {
    /// The one-electron matrix.
    pub one_body: ArraySymmetryInfo,
    /// The two-electron integrals.
    pub two_body: ArraySymmetryInfo,
}

/// Roundoff removed from the permutational symmetry of a multireference
/// job's transformed integrals.
///
/// Present only when an array was replaced by the mean of its permutation
/// images: in a basis with diffuse functions the transformation's rounding
/// leaves the images unequal by more than the configuration solver accepts,
/// and the engine averages it away when — and only when — every difference
/// is within the derived rounding bound of the transformation. A job in
/// which nothing was replaced carries no record and is the bytes it was
/// before the record existed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IntegralSymmetryInfo {
    /// The relative defect the configuration solver accepts.
    pub tolerance: f64,
    /// The active-space Hamiltonian the method starts in: the one a selected
    /// CI is solved in and the reference determinant is checked in.
    pub start: HamiltonianSymmetryInfo,
    /// The all-orbital integrals at the CASSCF orbitals, which the
    /// perturbation theories read. Absent for selected CI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub casscf: Option<HamiltonianSymmetryInfo>,
    /// Whether the CASSCF configuration solver itself was given symmetrised
    /// integrals at the returned orbitals. `false` beside a symmetrised
    /// `casscf` record means only the returned array needed it, and the
    /// CASSCF energy is the bits a run without the check produces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver_integrals_symmetrised: Option<bool>,
}

/// The three-index factors a factorised coupled-cluster job was computed
/// from, and what is known about their error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CoupledClusterFactorization {
    /// `"cholesky"` or `"density_fitting"`.
    pub kind: String,
    /// Vectors contracted.
    pub vectors: usize,
    /// Cholesky: the threshold asked for, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// Cholesky: the largest remaining diagonal, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    /// Density fitting: the correlation auxiliary basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<String>,
    /// Density fitting: auxiliary functions the basis offered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary_offered: Option<usize>,
    /// What the Fock matrix and the reference energy were built from.
    pub mean_field: String,
    /// Cholesky: a bound on the error of every `(ia|jb)`, in Hartree, under
    /// the decomposition's positive-semidefinite-residual premise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integral_bound: Option<f64>,
    /// Cholesky: a bound, under the same premise, on the change of the CCSD
    /// energy functional at the returned amplitudes, in Hartree. Not a bound
    /// on the converged energy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_amplitude_bound: Option<f64>,
    /// The factorisation error budgeted on the correlation energy, in
    /// Hartree. A heuristic, built from neither bound.
    pub error_estimate: f64,
    /// How much to trust `error_estimate`.
    pub error_basis: crate::schema::error_term::ConfidenceBasis,
    /// What `error_estimate` is, in the method's own words.
    pub error_label: String,
}

/// A value with an asymmetric interval, in stated units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerValue {
    /// What the value is: `"k"`, `"K"`, `"pKa"`, `"E"`, `"ΔG‡"`.
    pub label: String,
    /// The value.
    pub value: f64,
    /// Lower deviation, a non-negative magnitude. `NaN` (JSON `null`) for an
    /// incomplete budget, which has no interval.
    #[serde(deserialize_with = "nan_on_null")]
    #[cfg_attr(feature = "json-schema", schemars(schema_with = "nullable_number"))]
    pub minus: f64,
    /// Upper deviation, likewise.
    #[serde(deserialize_with = "nan_on_null")]
    #[cfg_attr(feature = "json-schema", schemars(schema_with = "nullable_number"))]
    pub plus: f64,
    /// Units of the value and of both deviations.
    pub units: String,
}

/// One error source's share of an answer's interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerContribution {
    /// The source's identity.
    pub id: String,
    /// Which approximation it accounts for.
    pub kind: crate::schema::error_term::TermKind,
    /// How much to trust it.
    pub basis: crate::schema::error_term::ConfidenceBasis,
    /// Signed deviation of the answer when the source is at its upper
    /// extreme, in the answer's units.
    pub at_upper: f64,
    /// Signed deviation of the answer when the source is at its lower
    /// extreme.
    pub at_lower: f64,
    /// Fraction of the whole interval attributable to this source. `NaN`
    /// (JSON `null`) for an incomplete budget.
    #[serde(deserialize_with = "nan_on_null")]
    #[cfg_attr(feature = "json-schema", schemars(schema_with = "nullable_number"))]
    pub fraction: f64,
}

/// One species an answer was computed from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerSpecies {
    /// Its label.
    pub label: String,
    /// Its role in the relation, or its stoichiometric coefficient as text.
    pub role: String,
    /// The stored run the record was filled from, when the job named one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Its Gibbs free energy at its own standard state, in Hartree.
    pub gibbs: f64,
    /// The standard state that free energy is referred to.
    pub standard_state: String,
    /// For a species the job computed from a structure: the jobs it ran and
    /// the numbers its record was filled from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub computed: Option<AnswerComputedRecord>,
}

/// The ordinary jobs a computed species of an answer job ran, and what its
/// record took from each.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerComputedRecord {
    /// Run id of the geometry optimisation.
    pub optimize_run: String,
    /// Run id of the frequencies job at the optimised structure: the
    /// gas-phase thermochemistry.
    pub frequencies_run: String,
    /// Run id of the continuum single point at the same structure. Absent
    /// for a gas-phase species, which runs none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation_run: Option<String>,
    /// The level the jobs ran at, as the last job's plan names it: the
    /// solvated single point's, or for a gas-phase species the frequencies
    /// job's.
    pub level: String,
    /// The single point's gas-phase total energy, in Hartree. Absent for a
    /// gas-phase species.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gas_energy: Option<f64>,
    /// Its total energy in the continuum, in Hartree. Absent for a gas-phase
    /// species.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvated_energy: Option<f64>,
    /// `solvated_energy − gas_energy`: the electrostatic solvation free
    /// energy the record carries, at fixed concentration, in Hartree. Absent
    /// for a gas-phase species.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation_free_energy: Option<f64>,
    /// The single point's solvation certificate σ, Hartree, when the job's
    /// solvation model asked for one; its parameters are the record's
    /// signed, shared solvation error sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certificate_sigma: Option<f64>,
    /// The cluster–continuum evaluation, for a species with an explicit
    /// shell: then `solvation_free_energy` is its estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_continuum: Option<ClusterContinuumInfo>,
}

/// A species' cluster–continuum solvation free energy
/// (`qemicore_opt::cluster_continuum`), Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ClusterContinuumInfo {
    /// One entry per shell size, `n = 0` (the continuum alone) first.
    pub steps: Vec<ClusterStepInfo>,
    /// `ΔG(n) − ΔG(n−1)`, one per shell size after the first.
    pub increments: Vec<f64>,
    /// The plateau rule.
    pub extrapolation: String,
    /// The convergence term's half-width.
    pub convergence_term: f64,
    /// Whether the last increment is within chemical accuracy.
    pub converged: bool,
    /// The estimate, fixed concentration.
    pub estimate: f64,
    /// Its downward reach; absent when an input's budget is incomplete
    /// (an omission), so the estimate has no interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate_minus: Option<f64>,
    /// Its upward reach; absent as `estimate_minus` is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate_plus: Option<f64>,
    /// The convention the estimate is stated in.
    pub convention: String,
    /// The species the jobs computed, with their run ids.
    pub runs: Vec<ClusterRunInfo>,
    /// Conditions a reader must know, by code and message.
    pub warnings: Vec<String>,
}

/// One shell size of a cluster–continuum evaluation, Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ClusterStepInfo {
    /// Explicit waters.
    pub n: u32,
    /// The monomer cycle's value.
    pub monomer: f64,
    /// The water-cluster cycle's value, where it was available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster: Option<f64>,
    /// The value reported at this `n`.
    pub reported: f64,
}

/// One species a cluster–continuum evaluation computed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ClusterRunInfo {
    /// `A`, `W`, `A·W2`, `W2#1`, ...
    pub label: String,
    /// Run ids of its optimisation, frequencies and continuum single point.
    pub runs: Vec<String>,
    /// Its fixed-concentration solvation free energy.
    pub solvation_free_energy: f64,
}

/// The parts of a rate constant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerRate {
    /// Molecularity.
    pub molecularity: usize,
    /// `ΔH‡`, in Hartree.
    pub enthalpy_of_activation: f64,
    /// `ΔS‡` at the stated standard state, in Hartree per Kelvin.
    pub entropy_of_activation: f64,
    /// Zero-point-corrected barrier from the reactants, in Hartree.
    pub forward_barrier: f64,
    /// Zero-point-corrected barrier from the products, when they were given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverse_barrier: Option<f64>,
    /// `k_B T / h`, per second.
    pub frequency_factor: f64,
    /// The standard concentration, in moles per litre.
    pub standard_concentration: f64,
    /// The reaction-path degeneracy that multiplied the rate.
    pub path_degeneracy: f64,
    /// How symmetry was counted.
    pub symmetry: String,
    /// The tunnelling model: `"none"`, `"wigner"` or `"eckart"`.
    pub tunnelling: String,
    /// The transmission coefficient `κ`.
    pub transmission: f64,
    /// `hν‡ / k_B T`, when a correction was applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reduced_frequency: Option<f64>,
    /// The quadrature's own error estimate on `κ`; zero without one.
    pub transmission_quadrature_error: f64,
    /// Arrhenius activation energy `E_a = −R d ln k / d(1/T)`, in Hartree.
    pub activation_energy: f64,
    /// Arrhenius prefactor `A`, in the rate constant's units.
    pub prefactor: f64,
    /// The part of `E_a` that comes from `κ(T)`, in Hartree.
    pub tunnelling_activation_term: f64,
    /// How that part was differentiated.
    pub tunnelling_derivative: String,
    /// A bimolecular rate constant in cm³ molecule⁻¹ s⁻¹, as
    /// `[lower, value, upper]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cm3_per_molecule_second: Option<[f64; 3]>,
    /// Whether the transmission coefficient's dependence on the imaginary
    /// wavenumber reached the interval, and from what error terms; or why
    /// it did not. Absent without a tunnelling correction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transmission_uncertainty: Option<String>,
    /// The transmission coefficient's own interval, `[lower, value, upper]`,
    /// when error sources were carried into it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa_interval: Option<[f64; 3]>,
    /// The Eckart forward barrier `V₁` (zero-point levels, Hartree) as
    /// `[lower, value, upper]`, when the records' sources were carried into
    /// `κ` through it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forward_barrier_interval: Option<[f64; 3]>,
    /// The Eckart reverse barrier `V₂`, likewise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverse_barrier_interval: Option<[f64; 3]>,
}

/// The parts of an equilibrium constant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerEquilibrium {
    /// `ΔH°`, in Hartree.
    pub enthalpy: f64,
    /// `ΔS°` at the species' own standard states, in Hartree per Kelvin.
    pub entropy: f64,
    /// `K_c`, in `(mol/L)^Δν`.
    pub concentration_constant: AnswerValue,
    /// `Δν`, the exponent of `K_c`'s unit.
    pub delta_nu: i32,
    /// `K_p`, in `bar^Δν`, when every species is a gas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_constant: Option<AnswerValue>,
    /// `d ln K / dT = ΔH° / k_B T²`, per Kelvin.
    pub van_t_hoff_slope: f64,
}

/// The parts of a pKa.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerAcidity {
    /// Net standard-state correction that entered the free energy, in
    /// Hartree.
    pub standard_state_correction: f64,
    /// The proton's free energy in solution as used, in Hartree; absent on
    /// the relative cycle, where it cancels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proton_free_energy: Option<f64>,
}

/// The parts of a reduction potential.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerRedox {
    /// Electrons transferred.
    pub electrons: u32,
    /// The absolute potential, in volts.
    pub absolute: AnswerValue,
    /// The reference electrode, as supplied.
    pub reference: String,
    /// The electron convention: `"ion"`, `"boltzmann"` or `"fermi-dirac"`.
    pub electron_convention: String,
    /// The electron's free energy as counted, in Hartree.
    pub electron_free_energy: f64,
}

/// What one error source must come down to for a target to be met.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerRequirement {
    /// The source's identity.
    pub id: String,
    /// Which approximation it accounts for.
    pub kind: crate::schema::error_term::TermKind,
    /// Its present reach on the governing energy, in Hartree.
    pub current: f64,
    /// The reach it must come down to with every other source unchanged, in
    /// Hartree. Absent when removing it entirely would still not meet the
    /// target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required: Option<f64>,
    /// The budget's half-width were this source removed entirely, in
    /// Hartree.
    pub floor: f64,
}

/// Whether the present budget meets `task.target`, stated in the answer's
/// units and resolved to the energy that governs it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerTarget {
    /// The target as the job spelled it.
    pub requested: String,
    /// The tolerance on the governing free-energy difference, in Hartree.
    pub tolerance: f64,
    /// The budget's half-width on that energy, in Hartree. Absent for an
    /// incomplete budget, which has no interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved: Option<f64>,
    /// Whether the budget meets the target. Never true for an incomplete
    /// budget.
    pub met: bool,
    /// The basis the verdict rests on: the budget's weakest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<crate::schema::error_term::ConfidenceBasis>,
    /// The factor by which every source together would have to shrink.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_scale: Option<f64>,
    /// For an unmet target, one entry per source, the first being the
    /// energy to improve.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requirements: Vec<AnswerRequirement>,
    /// The identity of the budget's dominant source, met or not — for a
    /// potential, the reference electrode's literature range when it
    /// dominates. Absent for an incomplete budget or one of zero width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dominant: Option<String>,
    /// When the target names a temperature that differs from the answer's
    /// within the accepted tolerance, the statement of the match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_match: Option<String>,
    /// The accuracy contract's ladder against the tolerance: what each rung's
    /// method error would make of the budget, and the verdict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract: Option<AnswerContract>,
}

/// One rung of the accuracy contract's ladder, set against an answer-unit
/// target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerContractRung {
    /// `method/basis`, or `functional/basis`.
    pub level: String,
    /// The contract's expected error of the rung on a relative energy, in
    /// Hartree, taken as one method source on the governing free energy.
    /// `NaN` (JSON `null`) for a rung with no figure when no job is in hand:
    /// the coupled-cluster composite, whose model is of closed-shell
    /// molecules, where an answer's species carry no spin class.
    #[serde(deserialize_with = "nan_on_null")]
    #[cfg_attr(feature = "json-schema", schemars(schema_with = "nullable_number"))]
    pub method_error: f64,
    /// The governing free energy's half-width with the species' own method
    /// terms replaced by that source, every other source unchanged, in
    /// Hartree. `NaN` (JSON `null`) for a rung with no usable figure.
    #[serde(deserialize_with = "nan_on_null")]
    #[cfg_attr(feature = "json-schema", schemars(schema_with = "nullable_number"))]
    pub predicted: f64,
    /// Whether `predicted` meets the tolerance. Never true for an incomplete
    /// budget.
    pub met: bool,
}

/// The accuracy contract climbed to an answer-unit target: the target as a
/// tolerance on the governing free energy, every rung of the ladder with the
/// budget it would give, and a typed verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerContract {
    /// The tolerance on the governing free energy, in Hartree.
    pub tolerance: f64,
    /// The sources treated as the species' method error, which a rung
    /// replaces.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub method_sources: Vec<String>,
    /// The half-width every other source leaves with no method error at
    /// all, in Hartree: no rung goes below it.
    pub floor: f64,
    /// Every rung, cheapest first.
    pub rungs: Vec<AnswerContractRung>,
    /// `"met"`, `"not_met"` or `"incomplete"`.
    pub verdict: String,
    /// The cheapest rung that meets the tolerance, when one does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// The term that stops the climb when none does: the largest other
    /// source, or the method error itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dominant: Option<String>,
    /// The verdict in words, with what the job did not do.
    pub statement: String,
}

/// A chemist's answer computed from supplied thermochemistry: a
/// rate constant, an equilibrium constant, a pKa or a reduction potential,
/// with the interval its inputs' error terms give it through the relation.
///
/// The job that carries this block ran no electronic structure: its energy
/// block is empty and its error budget is that of the governing free-energy
/// difference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerInfo {
    /// `"rate"`, `"equilibrium"`, `"pka"` or `"redox"`.
    pub kind: String,
    /// The answer, with its interval and units.
    pub answer: AnswerValue,
    /// The weakest confidence basis among the inputs. Absent without error
    /// sources and for an incomplete budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<crate::schema::error_term::ConfidenceBasis>,
    /// The rule that combined distinct error sources.
    pub combination: crate::schema::error_term::Combination,
    /// How the interval reached the answer: `"linear"`,
    /// `"monotone_endpoints"` or `"first_order"`.
    pub propagation: String,
    /// The relation, in words: the theory, the tunnelling model, the cycle.
    pub route: String,
    /// Temperature, in Kelvin.
    pub temperature: f64,
    /// The standard state the answer is reported in.
    pub standard_state: String,
    /// The free-energy difference that governs the answer, in Hartree, with
    /// its interval: the energy a target resolves to.
    pub free_energy: AnswerValue,
    /// Every error source's share of the answer's interval, largest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contributions: Vec<AnswerContribution>,
    /// The id of the source with the largest share: the energy to improve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dominant: Option<String>,
    /// Known contributions to the error nobody estimated. Non-empty means
    /// the answer has no interval.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<String>,
    /// The species the answer was computed from.
    pub species: Vec<AnswerSpecies>,
    /// The parts of a rate constant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<AnswerRate>,
    /// The parts of an equilibrium constant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equilibrium: Option<AnswerEquilibrium>,
    /// The parts of a pKa.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acidity: Option<AnswerAcidity>,
    /// The parts of a reduction potential.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redox: Option<AnswerRedox>,
    /// The verdict on `task.target`, when the job carried one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<AnswerTarget>,
    /// What climbing the accuracy contract did, when the job asked for it
    /// (`answer.climb`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub climb: Option<AnswerClimb>,
}

/// The accuracy contract held against one answer-unit target, species by
/// species: the budget's half-width plus what the contract claims for the
/// level each species' energy came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ContractCheck {
    /// The tolerance on the governing free-energy difference, in Hartree.
    pub tolerance: f64,
    /// The budget's half-width on that energy, in Hartree; absent for an
    /// incomplete budget. Under the one-level rule, once the species have
    /// been re-run: `Σ |ν| ×` each run's own terms — what its run added
    /// that its level's measured interval does not already hold — as the
    /// job-level contract counts them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved: Option<f64>,
    /// The claim, on a relative energy, of the one level every species ran
    /// at, taken once: the widest over the species' classes. In Hartree;
    /// absent when a species' energy carries no claim or the species ran at
    /// more than one level. (Under the split rule a network's climb followed
    /// until 2026-11-29: `Σ |ν| × claim` over the species.)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claimed: Option<f64>,
    /// The species whose energy carries no contract claim: computed at a
    /// pinned level, which the contract says nothing about.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unclaimed: Vec<String>,
    /// The one level every species' energy came from. Absent when a species
    /// is unclaimed, and when the species ran at more than one level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// The distinct levels, when the species ran at more than one. A claim is of a relative energy at one level, so
    /// nothing is claimed for such a relation and it is not met.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levels: Vec<String>,
    /// Whether `achieved + claimed` is within the tolerance, every species
    /// claimed and the budget complete.
    pub met: bool,
}

/// One species re-run, or refused, by a climb of the accuracy contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ClimbedSpecies {
    /// The species.
    pub name: String,
    /// The tolerance its single point was held against, in Hartree: in a
    /// graph the tightest over the targets it was climbed for; on an answer
    /// job the relation's own tolerance. Not divided between the species.
    pub tolerance: f64,
    /// The `task.target` its single point carried.
    pub target: String,
    /// The targets it was climbed for, by reaction; empty on an answer job.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reactions: Vec<String>,
    /// The step that ran its single point, in a graph.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<String>,
    /// The step its energy came from before the climb, in a graph; absent
    /// where it came from a frequencies step, and the single point is added.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaces: Option<String>,
    /// The run id its energy came from before the climb.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_run: Option<String>,
    /// The run id of its single point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// The level it ran at — the one its relation, or in a graph its group
    /// of targets, runs at — as the single point's plan names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// The contract's calibrated error for that level, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim: Option<f64>,
    /// Whether that level's claim for this species is within the tolerance
    /// its single point carried (`plan.contract.met`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract_met: Option<bool>,
    /// Levels the executor abandoned on the way, cheapest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub escalated_from: Vec<String>,
    /// Whether its single point was served from the store.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cached: bool,
    /// Why it was not re-run: the contract's refusal, or its single point's
    /// failure, in the engine's words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
}

/// An answer job's climb of the accuracy contract (`answer.climb`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnswerClimb {
    /// The rule the climb follows, and why: one level for every species of
    /// the relation, its claim taken once.
    pub rule: String,
    /// The coefficient of each species in the governing free energy.
    pub coefficients: std::collections::BTreeMap<String, i32>,
    /// The tolerance every species' single point is held against, in
    /// Hartree: the relation's own, not a share of it.
    pub species_tolerance: f64,
    /// The level every species was run at, when the species were re-run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// Levels every species was run at and that were abandoned together,
    /// cheapest first, when the runs' own terms pushed the relation past
    /// its tolerance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub abandoned: Vec<String>,
    /// The contract's verdict on the first pass.
    pub before: ContractCheck,
    /// The answer of the first pass.
    pub first_answer: AnswerValue,
    /// Whether the species were re-run.
    pub climbed: bool,
    /// The verdict on the answer this block sits on, once the species were
    /// re-run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<ContractCheck>,
    /// The species, re-run or refused.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub species: Vec<ClimbedSpecies>,
    /// Why nothing was re-run, when nothing was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// One force constant of an anharmonic force field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ForceConstant {
    /// The modes it differentiates along, ascending; three for a cubic and
    /// four for a quartic constant.
    pub modes: Vec<usize>,
    /// The constant, in cm⁻¹, in dimensionless normal coordinates.
    pub value: f64,
}

/// The finite-difference quartic force field of an anharmonic job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ForceFieldInfo {
    /// Displacement used, in dimensionless normal coordinates.
    pub step: f64,
    /// Gradient evaluations performed: `2M² + 2M + 1`.
    pub gradient_evaluations: usize,
    /// Largest Cartesian gradient component at the reference geometry, in
    /// Hartree per bohr.
    pub max_cartesian_gradient: f64,
    /// Largest disagreement between the differenced harmonic constants and
    /// the harmonic wavenumbers, in cm⁻¹.
    pub harmonic_residual: f64,
    /// Largest spread between independent routes to one cubic constant, in
    /// cm⁻¹, before averaging. A diagnostic, not a bound.
    pub cubic_asymmetry: f64,
    /// The same for the quartic constants.
    pub quartic_asymmetry: f64,
    /// Largest change of a semi-diagonal cubic constant on doubling the
    /// step, in cm⁻¹: three times its leading truncation error.
    pub step_sensitivity: f64,
    /// Unique non-zero cubic constants the force field holds.
    pub cubic_count: usize,
    /// Unique non-zero quartic constants the force field holds.
    pub quartic_count: usize,
    /// Which of them are listed below.
    pub listed: String,
    /// Cubic constants `φ_ijk`, by ascending modes.
    pub cubic: Vec<ForceConstant>,
    /// Quartic constants `φ_ijkl`, by ascending modes.
    pub quartic: Vec<ForceConstant>,
    /// Quartic constants with four distinct indices, which the
    /// gradient-difference scheme does not determine and the expansion
    /// leaves out.
    pub omitted_four_mode_quartic: usize,
    /// The further gradients spent on the four-mode quartic constants,
    /// when they were asked for (included in `gradient_evaluations`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub four_mode_evaluations: Option<usize>,
}

/// A small denominator of second-order vibrational perturbation theory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ResonanceInfo {
    /// `"overtone"` (`2ω_i ≈ ω_k`) or `"combination"` (`ω_i + ω_j ≈ ω_k`).
    pub kind: String,
    /// `[i, j, k]`; `i == j` for an overtone.
    pub modes: [usize; 3],
    /// `ω_i + ω_j − ω_k`, in cm⁻¹.
    pub detuning: f64,
    /// The force constant `φ_ijk`, in cm⁻¹.
    pub force_constant: f64,
    /// `|W⁴/Δ³|`, in cm⁻¹: the leading error of treating the pair to second
    /// order.
    pub two_level_error: f64,
}

/// Second-order vibrational perturbation theory on the force field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Vpt2Info {
    /// Anharmonic constants `x_ij`, in cm⁻¹, row by row.
    pub anharmonic_constants: Vec<Vec<f64>>,
    /// Fundamentals `ν_i`, in cm⁻¹.
    pub fundamentals: Vec<f64>,
    /// Second-order energy of the vibrationless state, in cm⁻¹.
    pub zero_point_energy: f64,
    /// The two-level error at which a resonance is reported, in cm⁻¹.
    pub resonance_threshold: f64,
    /// Detected resonances. A flagged fundamental still contains the
    /// resonant term.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resonances: Vec<ResonanceInfo>,
    /// Whether each mode takes part in a detected resonance.
    pub resonant: Vec<bool>,
}

/// The vibrational self-consistent field of the ground state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VscfInfo {
    /// Total vibrational energy, in cm⁻¹, zero-point energy included.
    pub energy: f64,
    /// Quanta per mode of the state converged.
    pub occupation: Vec<usize>,
    /// Sweeps taken.
    pub iterations: usize,
    /// Final residual, in cm⁻¹.
    pub residual: f64,
}

/// One configuration of a VCI state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VciContribution {
    /// Quanta per mode.
    pub occupation: Vec<usize>,
    /// Squared coefficient.
    pub weight: f64,
}

/// One VCI state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VciState {
    /// Energy in cm⁻¹, zero-point energy included.
    pub energy: f64,
    /// Energy above the lowest state, in cm⁻¹.
    pub excitation: f64,
    /// What the leading configuration is: `"ground"`, `"fundamental 2"`,
    /// `"overtone 2 x3"` or `"combination"`.
    pub assignment: String,
    /// The largest configurations, by descending weight.
    pub contributions: Vec<VciContribution>,
}

/// The energies of one step of a VCI convergence sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VciLevel {
    /// Total-quanta limit of the step.
    pub max_total_quanta: usize,
    /// Size of its configuration space.
    pub configurations: usize,
    /// Its lowest energies in cm⁻¹, ascending.
    pub energies: Vec<f64>,
}

/// Vibrational configuration interaction in the VSCF modals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VciInfo {
    /// The one-mode basis: `"vscf_modals"` or `"harmonic"`.
    pub basis: String,
    /// Size of the final configuration space.
    pub configurations: usize,
    /// The lowest states at the requested truncation.
    pub states: Vec<VciState>,
    /// Energies at each total-quanta limit, the requested one last.
    pub convergence: Vec<VciLevel>,
    /// Largest change of a reported energy between the last two limits, in
    /// cm⁻¹. Measured, not a bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_change: Option<f64>,
}

/// What one qubit encoding of the vibrational Hamiltonian costs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BosonicEncodingInfo {
    /// `"unary"` or `"binary"`.
    pub encoding: String,
    /// Qubits. A definition of the encoding.
    pub qubits: usize,
    /// `"constructed"` when the encoded operator was built and its strings
    /// counted, `"upper_bound"` when nothing was built and the figures bound
    /// the counts from above.
    pub basis: String,
    /// Non-identity Pauli strings.
    pub pauli_terms: usize,
    /// `λ = Σ |c_P|` over the non-identity strings, in cm⁻¹.
    pub one_norm: f64,
    /// Pauli rotations in one first-order Trotter step.
    pub rotations_per_trotter_step: usize,
    /// Coefficient of the identity, in cm⁻¹, when the operator was built.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity_coefficient: Option<f64>,
    /// Strings whose merged coefficient cancelled, when the operator was
    /// built.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelled_terms: Option<usize>,
}

/// What simulating the vibrational Hamiltonian on qubits costs, as
/// definitions and exact constructions. A count for the *bosonic* problem:
/// it shares nothing with the electronic `resource` block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BosonicResourceInfo {
    /// Retained levels per mode.
    pub levels: Vec<usize>,
    /// Anharmonic monomials coupling exactly `k` modes, at index `k`.
    pub coupling_terms: Vec<usize>,
    /// Products of one-mode operators in the Hamiltonian.
    pub product_terms: usize,
    /// One entry per encoding the job asked for.
    pub encodings: Vec<BosonicEncodingInfo>,
}

/// Vibrational analysis beyond the harmonic approximation
/// (`task.prop = "anharmonic"`): a finite-difference quartic force field,
/// second-order perturbation theory, the variational VSCF and VCI levels,
/// and the qubit cost of the same vibrational Hamiltonian.
///
/// Every energy is in cm⁻¹ and every constant is in dimensionless
/// rectilinear normal coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnharmonicInfo {
    /// Vibrational modes.
    pub modes: usize,
    /// Harmonic wavenumbers the expansion is about, in cm⁻¹.
    pub harmonic: Vec<f64>,
    /// Displacement of the finite-difference Hessian those came from, in
    /// bohr.
    pub hessian_step: f64,
    /// The force field and its diagnostics.
    pub force_field: ForceFieldInfo,
    /// What the vibrational Hamiltonian does not contain, in the method's
    /// own words.
    pub omitted: Vec<String>,
    /// Second-order perturbation theory.
    pub vpt2: Vpt2Info,
    /// The ground-state VSCF.
    pub vscf: VscfInfo,
    /// The VCI built on it. Absent only when `engine.anharmonic.selected_vci`
    /// replaced it (`selected_vci` then holds the variational states).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vci: Option<VciInfo>,
    /// The qubit cost of the same Hamiltonian.
    pub bosonic: BosonicResourceInfo,
    /// Second-order perturbation theory with its Fermi resonances treated,
    /// when `engine.anharmonic.gvpt2` asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gvpt2: Option<Gvpt2Info>,
    /// Bosonic Hamiltonian simulation of the same truncated Hamiltonian,
    /// when `engine.anharmonic.quantum` asked for it (research track).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantum: Option<super::quantum_solvers::AnharmonicQuantumInfo>,
    /// The wavepacket along one mode, when `engine.anharmonic.wavepacket`
    /// asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wavepacket: Option<super::quantum_solvers::WavepacketInfo>,
    /// Anharmonic infrared intensities, when `engine.anharmonic.intensities`
    /// asked for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensities: Option<super::anharmonic::AnharmonicIntensityInfo>,
    /// The full resonance treatment, when `engine.anharmonic.resonances`
    /// asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resonances: Option<super::anharmonic::ResonanceTreatmentInfo>,
    /// Threshold-free levels, when `engine.anharmonic.threshold_free` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold_free: Option<super::anharmonic::ThresholdFreeInfo>,
    /// Selected VCI, when `engine.anharmonic.selected_vci` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_vci: Option<super::anharmonic::SelectedVciInfo>,
    /// The resonance ensemble, when `engine.anharmonic.ensemble` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensemble: Option<super::anharmonic::EnsembleInfo>,
    /// The hybrid-level combination, when `engine.anharmonic.hybrid` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<super::anharmonic::HybridInfo>,
    /// The mode partition, when `engine.anharmonic.partition` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition: Option<super::anharmonic::PartitionInfo>,
}

/// Second-order constants and fundamentals with Fermi resonances detected,
/// deperturbed and, for the variational treatment, diagonalised in their
/// polyads. Every energy in cm⁻¹.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Gvpt2Info {
    /// `flag`, `deperturbed` or `variational`.
    pub treatment: String,
    /// Detuning window of a candidate, cm⁻¹.
    pub max_detuning: f64,
    /// Two-level error at which a candidate is treated, cm⁻¹.
    pub two_level_threshold: f64,
    /// Every cubic coupling inside the window.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<Gvpt2Candidate>,
    /// `x_ij`, row by row, with the treated terms removed unless the
    /// treatment only flags.
    pub anharmonic_constants: Vec<Vec<f64>>,
    /// The fundamental of each mode.
    pub fundamentals: Vec<Gvpt2Level>,
    /// Second-order energy of the vibrationless state.
    pub zero_point_energy: f64,
}

/// A cubic coupling inside the detuning window of a resonance-treated
/// perturbation theory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Gvpt2Candidate {
    /// `"overtone"` or `"combination"`.
    pub kind: String,
    /// `[i, j, k]` with `ω_i + ω_j ≈ ω_k`; `i == j` for an overtone.
    pub modes: [usize; 3],
    /// `ω_i + ω_j − ω_k`.
    pub detuning: f64,
    /// `φ_ijk`.
    pub force_constant: f64,
    /// The coupling matrix element `W`.
    pub coupling: f64,
    /// `|W⁴/Δ³|`.
    pub two_level_error: f64,
    /// Whether the candidate passed the threshold and was treated.
    pub treated: bool,
}

/// One vibrational level of a resonance-treated perturbation theory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Gvpt2Level {
    /// Quanta per mode.
    pub quanta: Vec<usize>,
    /// `G(n) − G(0)`: the polyad eigenvalue under the variational
    /// treatment, the term value of the constants otherwise.
    pub energy: f64,
    /// The term value of the constants: the polyad's diagonal element.
    pub deperturbed: f64,
    /// The states of the polyad, this one first.
    pub polyad: Vec<Vec<usize>>,
    /// Weight of each polyad state in this level's eigenvector.
    pub weights: Vec<f64>,
}

/// What re-contracting the basis set for the molecule did
/// (`method.basis_adapt`, `qemicore_scf::basis_adapt`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisAdaptationInfo {
    /// The published set the adaptation started from.
    pub base: String,
    /// The name the adapted set is known by: `adapted-` and the first
    /// sixteen hex digits of its content hash. The job ran in this set, and
    /// its text is `method.basis_definition` of the job the result echoes.
    pub name: String,
    /// The adapted set as `.qbas` text.
    pub definition: String,
    /// What the set was adapted to: `closed-shell Hartree-Fock energy`, or
    /// `closed-shell MP2 total energy` (then see `correlated`).
    pub objective: String,
    /// Functions of the published and of the adapted set on the molecule.
    pub functions: usize,
    /// Functions of the set's primitives on the molecule.
    pub primitive_functions: usize,
    /// One entry per `(element, l)` block.
    pub blocks: Vec<BasisAdaptationBlock>,
    /// Hartree–Fock energy in the published contraction, in Hartree.
    pub energy_published: f64,
    /// Hartree–Fock energy in the adapted set, in Hartree: never above
    /// `energy_published` when the Hartree–Fock energy was the objective.
    /// With the MP2 objective it is the Hartree–Fock energy in the kept set,
    /// which that objective does not bound.
    pub energy_adapted: f64,
    /// Hartree–Fock energy in the primitives of the adapted set, in Hartree:
    /// a lower bound on `energy_adapted`, so their difference bounds what
    /// any re-contraction of these primitives could still gain at this
    /// level. With `exponents_adapted` the primitives are the moved ones.
    pub energy_primitive: f64,
    /// Whether the exponents were adapted as well as the coefficients.
    #[serde(default)]
    pub exponents_adapted: bool,
    /// Hartree–Fock energy after the coefficients alone were adapted, at the
    /// published exponents, in Hartree; `energy_adapted` when the exponents
    /// were not moved.
    #[serde(default)]
    pub energy_coefficients: f64,
    /// Accepted moves of the exponents; zero when they were not adapted.
    #[serde(default)]
    pub exponent_steps: usize,
    /// Accepted steps of the coefficients at the published exponents, plus
    /// the accepted moves of the exponents.
    pub iterations: usize,
    /// Whether the energy criterion was met within the iteration limit. A
    /// set that did not is still a valid set at the energy stated.
    pub converged: bool,
    /// The energy criterion, in Hartree.
    pub tolerance: f64,
    /// Self-consistent calculations the adaptation ran.
    pub scf_runs: usize,
    /// The MP2 total energies the choice of contraction was made on, when
    /// the objective was the MP2 total energy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlated: Option<BasisAdaptationCorrelated>,
    /// The species the set was adapted for together, when the job named
    /// others (`method.basis_adapt.shared_with`). The energies above are
    /// then those of the job's own molecule in the shared set, and
    /// `energy_adapted` may be above `energy_published`: the sum over the
    /// species is what was lowered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared: Option<BasisAdaptationShared>,
}

/// One set adapted for several molecules together
/// (`method.basis_adapt.shared_with`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisAdaptationShared {
    /// Distance, in Bohr, the species were set apart for the adaptation.
    pub separation: f64,
    /// Sum of the species' Hartree–Fock energies in the published set, as
    /// the adaptation computed it on the species together, in Hartree.
    pub energy_published: f64,
    /// The same sum in the shared set: never above `energy_published`.
    pub energy_adapted: f64,
    /// Each species alone, the job's molecule first, then `shared_with` in
    /// its order.
    pub species: Vec<BasisAdaptationSpecies>,
}

/// One species of a shared adaptation, run alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisAdaptationSpecies {
    /// Hartree–Fock energy in the published set, in Hartree.
    pub energy_published: f64,
    /// Hartree–Fock energy in the shared set, in Hartree.
    pub energy_adapted: f64,
}

/// The MP2 total energies (RHF plus all-electron MP2 correlation, in Hartree)
/// of the molecule in the candidate contractions of an MP2-objective
/// adaptation (`qemicore_corr::basis_natural`), and which was kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisAdaptationCorrelated {
    /// The contraction kept, the lowest in MP2 total energy: `mp2-natural`,
    /// `hartree-fock-adapted` or `published`.
    pub kept: String,
    /// In the published contraction.
    pub energy_published: f64,
    /// In the contraction adapted to the Hartree–Fock energy.
    pub energy_hartree_fock_adapted: f64,
    /// In the molecule's MP2 natural functions.
    pub energy_natural: f64,
    /// In the primitives: the value a contraction of them approaches. MP2
    /// is not variational, so this is not a bound.
    pub energy_primitive: f64,
}

/// One block of an adapted basis set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisAdaptationBlock {
    /// Atomic number.
    pub z: u32,
    /// Angular momentum.
    pub l: u32,
    /// Primitives of the block.
    pub primitives: usize,
    /// Functions of the block.
    pub functions: usize,
    /// Whether the block was re-contracted; `false` when it was carried over
    /// as published (already uncontracted, or a Cartesian block above `p`).
    pub adapted: bool,
}

/// The basis treatment the engine chose for a job that named none
/// (`method.basis = "auto"`, `qemicore_basis::auto::select`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisSelectionInfo {
    /// What the job asked for: `auto`.
    pub requested: String,
    /// What `method.basis` became: a vendored set or a ladder. The job ran
    /// as the job naming this set, and has that job's run id.
    pub chosen: String,
    /// How the method's energy converges in the basis set, which decides the
    /// list: `reference` or `correlated`.
    pub class: String,
    /// Why the chosen treatment stands where it does in the list.
    pub rationale: String,
    /// The treatments considered, best first, up to and including the chosen
    /// one.
    pub candidates: Vec<BasisSelectionCandidate>,
    /// The last increment of the basis-set sequence, when it was measured:
    /// a single set, an energy job, and a smaller set of the family that the
    /// job admits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<BasisSelectionResidual>,
    /// Where the basis-set error of the result is stated when `residual` is
    /// absent, or why it was not estimated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_note: Option<String>,
    /// The climb to `method.basis_auto.tolerance`, when the job gave one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub climb: Option<BasisSelectionClimb>,
    /// Orbitals of the conventional core that `"auto"` froze: the job said
    /// nothing of its core, its method is MP2 or coupled cluster, and every
    /// set offered is a valence set without core functions. The job ran as
    /// the job naming this count as `method.frozen_core`. Absent when the
    /// job named its core treatment (`"none"` keeps all electrons), has no
    /// core, or is of another method.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_core: Option<usize>,
}

/// A climb through basis treatments to a tolerance on the basis-set error
/// of the energy (`method.basis_auto.tolerance`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisSelectionClimb {
    /// The tolerance, in Hartree.
    pub tolerance: f64,
    /// Whether the estimate at the treatment the job ran in is within it.
    /// `false` when the climb ended at the largest treatment the job admits
    /// and the machine holds with the estimate still above the tolerance.
    pub met: bool,
    /// The estimate at the treatment the job ran in, in Hartree; absent when
    /// only one treatment could be run, which leaves nothing to estimate from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<f64>,
    /// How the estimate is made: the ladder's extrapolation residual, or the
    /// last increment between successive sets.
    pub estimator: String,
    /// The treatments run, smallest first; the last is the job's.
    pub steps: Vec<BasisSelectionStep>,
}

/// One treatment of a climb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisSelectionStep {
    /// The set or ladder.
    pub basis: String,
    /// Total energy of the job in it, in Hartree.
    pub energy: f64,
    /// The estimated basis-set error at this step, in Hartree; absent at the
    /// first set of a sequence of single sets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<f64>,
}

/// One treatment considered for `method.basis = "auto"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisSelectionCandidate {
    /// The set or ladder.
    pub basis: String,
    /// Basis functions of its largest set on the molecule, when the job with
    /// it could be planned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub functions: Option<usize>,
    /// Whether it was taken.
    pub chosen: bool,
    /// Why it was taken, or why it was passed over: the refusal of the job
    /// naming it, its size against the policy's limit, or memory.
    pub reason: String,
}

/// The last increment of the basis-set sequence at the chosen set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisSelectionResidual {
    /// The next smaller set of the family.
    pub lower: String,
    /// Total energy of the same job in that set, in Hartree.
    pub energy_lower: f64,
    /// `energy(chosen) − energy(lower)`, in Hartree.
    pub increment: f64,
    /// `|increment|`, in Hartree: the estimate of what the chosen set still
    /// misses. Both convergence laws (exponential for a one-determinant
    /// energy, `X⁻³` for a correlation energy) leave less than the last step.
    pub estimate: f64,
    /// What the estimate is: always `heuristic` — one increment, no second
    /// to check it against.
    pub confidence: String,
}

/// A completed calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CalcResult {
    /// What `method.basis = "auto"` chose, when the job asked for the
    /// choice. Additive: absent, key and all, from every other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_selection: Option<BasisSelectionInfo>,
    /// What `method.basis_adapt` did to the basis set, when the job asked
    /// for it. Additive: absent, key and all, from every other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_adaptation: Option<BasisAdaptationInfo>,
    /// Registered scalar ECP pairing and native numerical diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ecp: Option<super::ecp::EcpResult>,
    /// Invocation-local sampled native cache verification, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_audit: Option<super::cache::CacheAudit>,
    /// Native fixed-geometry fragment counterpoise, separate from absolute uncertainty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counterpoise: Option<super::counterpoise::CounterpoiseResult>,
    /// Native scalar one-electron relativistic Hamiltonian diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x2c: Option<super::x2c::X2cResult>,
    /// Periodic cell, explicit point charges and native result provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell: Option<super::cell::CellResult>,
    /// The plane-wave Kohn–Sham calculation of a `PW-DFT` cell job: energies,
    /// k points, and whichever of forces, stress, bands, density of states,
    /// convergence ladder and downfolded model the job asked for. Additive:
    /// absent, key and all, from every other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plane_wave: Option<super::cell::PlaneWaveResult>,
    /// The Gaussian Bloch calculation of a `GTO-HF`, `GTO-DFT` or `GTO-MP2`
    /// cell job: the energy per cell and its decomposition, the gap, the
    /// k-points, the fit's counts and the two Coulomb-accuracy figures.
    /// Additive: absent, key and all, from every other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gaussian_bloch: Option<super::cell::GaussianBlochResult>,
    /// What a model-Hamiltonian job (`task.prop = "crossover"` or `"dmft"`)
    /// computed: the classical solvers side by side, or the DMFT solution.
    /// Additive: absent, key and all, from every other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<super::lattice_model::ModelResult>,
    /// Schema version of this document.
    pub schema: String,
    /// Terminal state.
    pub status: Status,
    /// Run-varying metadata, segregated from the numbers.
    pub run: RunInfo,
    /// Molecular formula, for display and querying.
    pub formula: String,
    /// What was chosen and why.
    pub plan: PlanInfo,
    /// Energy components.
    pub energy: Energies,
    /// Error budget. Populated even when the consumer ignores it.
    pub unc: Budget,
    /// Convergence diagnostics.
    pub diag: Diagnostics,
    /// Nuclear gradient, when one was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient: Option<GradientBlock>,
    /// Integral factorization, when one was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factorization: Option<FactorizationInfo>,
    /// Density fitting of the two-electron integrals, when `engine.fock` asked
    /// for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitting: Option<DensityFittingInfo>,
    /// The correlated method's details, when one ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation: Option<CorrelationInfo>,
    /// The coupled-cluster calculation's details, when one ran. Additive:
    /// absent from every result that is not coupled cluster, which is
    /// therefore the bytes it was before the block existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupled_cluster: Option<CoupledClusterInfo>,
    /// The multireference calculation's details, when the job named
    /// `CASSCF`, `NEVPT2`, `CASPT2` or `SCI`. Additive in the same way:
    /// absent, key and all, from every other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multireference: Option<MultireferenceInfo>,
    /// The dipole moment of a correlated or multireference job's own energy,
    /// when it asked for `task.prop = "dipole"` (finite field). Additive in
    /// the same way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_dipole: Option<FieldDipoleBlock>,
    /// The excited states, when the job asked for `task.prop =
    /// "excitations"`. Additive in the same way: absent, key and all, from
    /// every other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excitations: Option<ExcitationsInfo>,
    /// A rate constant, equilibrium constant, pKa or reduction potential
    /// computed from supplied thermochemistry, when the job asked for
    /// `task.prop = "rate"`, `"equilibrium"`, `"pka"` or `"redox"`. Additive
    /// in the same way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<AnswerInfo>,
    /// The anharmonic vibrational analysis, when the job asked for
    /// `task.prop = "anharmonic"`. Additive in the same way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anharmonic: Option<AnharmonicInfo>,
    /// The implicit-solvent calculation's details, when the job named a
    /// solvation model. Additive: absent from every gas-phase result, which is
    /// therefore the bytes it was before the block existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation: Option<SolvationInfo>,
    /// The point-charge embedding's details, when the job carried external
    /// charges. Additive in the same way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingInfo>,
    /// The empirical dispersion correction a Kohn–Sham job named. Additive:
    /// absent from every other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispersion: Option<DispersionInfo>,
    /// The quantum embedding's details, when the job carried a
    /// `fragmentation` block: not the point charges of `embedding`. Additive
    /// in the same way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragmentation: Option<FragmentationInfo>,
    /// Detected point group, and the near-symmetry advisory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<SymmetryBlock>,
    /// Static dipole polarizability, when one was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polarizability: Option<PolarizabilityBlock>,
    /// Static first hyperpolarizability, when explicitly requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hyperpolarizability: Option<HyperpolarizabilityBlock>,
    /// NMR shieldings, hyperfine tensors, the spin–orbit-free `g`-shift or
    /// spin–orbit couplings, for `task.prop = "nmr"`, `"hyperfine"`,
    /// `"gshift"` or `"soc"`. Additive: absent, key and all, from every
    /// other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectroscopy: Option<super::spectroscopy::SpectroscopyResult>,
    /// Molecular G₀W₀ quasiparticle energies and Bethe–Salpeter
    /// excitations, for `task.prop = "gw"` (research track). Absent, key
    /// and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gw: Option<Box<super::gw::GwResult>>,
    /// The direct-RPA or σ-functional energy of `method.method = "RPA"`,
    /// itemised. Absent, key and all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpa: Option<Box<super::rpa::RpaInfo>>,
    /// The density-based basis-set correction added to the correlated
    /// energy (`method.basis_correction`). Absent, key and all, from every
    /// other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_correction: Option<Box<super::basis_correction::BasisCorrectionInfo>>,
    /// A Born–Oppenheimer trajectory, its decorrelated sample and its
    /// diagnostics, for `task.prop = "md"`. Absent, key and all, from every
    /// other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md: Option<Box<super::md::MdResult>>,
    /// Fault-tolerant resource estimate, when one was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<ResourceInfo>,
    /// Real-time evolution step bound, when one was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamics: Option<DynamicsInfo>,
    /// Geometry optimization trace and final structure, when one was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opt: Option<OptimizationBlock>,
    /// Harmonic frequencies, when they were requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq: Option<FrequencyBlock>,
    /// Opt-in analytic nuclear-Hessian frequencies, exclusive with `freq`.
    /// No finite-difference displacement is fabricated for this route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq_analytic: Option<super::frequency::AnalyticFrequencyBlock>,
    /// Thermochemistry, computed alongside the frequencies it needs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermo: Option<ThermoBlock>,
    /// Reaction path, when one was followed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irc: Option<IrcBlock>,
    /// Elastic band, when one was relaxed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neb: Option<NebBlock>,
    /// Population analysis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub props: Option<Properties>,
    /// The converged reference's orbital energies and occupations, when the
    /// job exported its orbitals (`task.molden`, `task.cubes` or `task.fchk`).
    /// Additive: absent, key and all, from every other result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbitals: Option<OrbitalsBlock>,
    /// Every decision a provider named in `task.providers` took for this
    /// job, in the order taken: the site, who was asked, its model card,
    /// the inputs' hash, the decision used, and whether the proposal was
    /// accepted, refused by the never-worse check or failed.
    /// Additive: absent, key and all, from every job that names no
    /// provider.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decisions: Vec<crate::provenance::record::DecisionRecord>,
    /// Non-fatal diagnostics. A degraded capability lands here; it never
    /// succeeds silently.
    #[serde(default)]
    pub warnings: Vec<Warning>,
    /// The way through each refusal and warning above, as data an agent can
    /// apply: a JSON Patch against the job, or a named alternative, with the
    /// effect stated. Keyed by `trigger` to the error's code or a warning's.
    /// Empty when nothing here carries a way through.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remediation: Vec<super::remediation::Remediation>,
    /// Structured failure, when `status` is `fail`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<QError>,
}

impl CalcResult {
    /// A failure result carrying the structured error.
    #[must_use]
    pub fn failed(run: RunInfo, formula: String, error: QError) -> Self {
        Self {
            basis_selection: None,
            basis_adaptation: None,
            cache_audit: None,
            ecp: None,
            x2c: None,
            counterpoise: None,
            cell: None,
            plane_wave: None,
            gaussian_bloch: None,
            model: None,
            schema: RESULT_SCHEMA.to_string(),
            status: Status::Fail,
            run,
            formula,
            plan: PlanInfo {
                level: String::new(),
                rationale: String::new(),
                contract: None,
            },
            energy: Energies {
                total: f64::NAN,
                scf: f64::NAN,
                nuclear: f64::NAN,
                correlation: None,
            },
            unc: Budget::new(),
            diag: Diagnostics {
                converged: false,
                iterations: 0,
                residual: f64::NAN,
                xc_electrons: None,
                homo: None,
                lumo: None,
                s_squared: None,
                s_squared_exact: None,
                stability: None,
                mean_field: None,
            },
            gradient: None,
            factorization: None,
            fitting: None,
            correlation: None,
            coupled_cluster: None,
            multireference: None,
            field_dipole: None,
            excitations: None,
            answer: None,
            anharmonic: None,
            solvation: None,
            embedding: None,
            dispersion: None,
            fragmentation: None,
            symmetry: None,
            polarizability: None,
            hyperpolarizability: None,
            spectroscopy: None,
            gw: None,
            rpa: None,
            basis_correction: None,
            md: None,
            resource: None,
            dynamics: None,
            opt: None,
            freq: None,
            freq_analytic: None,
            thermo: None,
            irc: None,
            neb: None,
            props: None,
            orbitals: None,
            decisions: Vec::new(),
            warnings: Vec::new(),
            remediation: Vec::new(),
            error: Some(error),
        }
    }

    /// Render as JSON — the machine contract Qemica reads.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if serialization fails.
    pub fn to_json(&self) -> crate::Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| QError::Internal {
            location: "CalcResult::to_json".into(),
            message: e.to_string(),
        })
    }

    /// Parse from JSON.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] on malformed JSON.
    pub fn from_json(text: &str) -> crate::Result<Self> {
        serde_json::from_str(text).map_err(|e| QError::InvalidInput {
            field: "result".into(),
            message: format!("malformed result JSON: {e}"),
        })
    }
}

#[cfg(test)]
mod tests {
    /// **A result file reproduces its own numbers, bit for bit.**
    ///
    /// `result.json` is the source of truth, so a document that parsed
    /// back to different floats than were written would quietly undermine the
    /// reproducibility promise — the record would disagree with the
    /// calculation in the last bits, and nothing would say so.
    ///
    /// It did. `serde_json` writes the shortest decimal that identifies an `f64`
    /// and, without the `float_roundtrip` feature, parses it back to a different
    /// bit pattern; the measured error was 2 ulp on a nuclear repulsion energy.
    /// Found by the result store, whose whole promise is that a cache hit equals
    /// a fresh run — writing a file and never reading it back never performs
    /// this comparison.
    ///
    /// Bit patterns are compared rather than values, because an `f64` comparison
    /// would treat the two as equal at any tolerance a chemist would accept, and
    /// the point is that they are not the same number.
    #[test]
    fn a_result_reproduces_its_own_floats_exactly() {
        // Values with full mantissas: a short decimal like 1.5 round-trips
        // under any implementation and would make this test vacuous.
        let awkward = [
            9.188_258_417_450_937_f64,
            0.203_590_237_302_381_18,
            -76.026_760_737_428_37,
            1.234_567_890_123_456_7e-9,
        ];
        for value in awkward {
            let text = serde_json::to_string(&value).expect("serialize");
            let back: f64 = serde_json::from_str(&text).expect("parse");
            assert_eq!(
                value.to_bits(),
                back.to_bits(),
                "{value} serialized as {text} and parsed back as {back}, which is \
                 a different f64; enable serde_json/float_roundtrip"
            );
        }
    }

    /// **A failed result can be read back.**
    ///
    /// It could not, until a campaign test tripped over it. `serde_json` writes
    /// a non-finite float as `null` and refuses to read `null` into an `f64`, so
    /// every document `CalcResult::failed` produced was write-only — in the one
    /// path a GUI takes when something goes wrong, and against a contract
    /// that names the result file as the source of truth.
    ///
    /// Writing a file and never reopening it never performs this round trip,
    /// which is why three months of tests did not see it.
    #[test]
    fn a_failed_result_round_trips_through_json() {
        let failed = CalcResult::failed(
            RunInfo {
                id: "abc123".into(),
                cached: false,
                version: "0.0.0".into(),
                numerical_convention: None,
                engine: "native-md".into(),
                wall_seconds: 0.0,
                determinism: "strong".into(),
                memory_limit_bytes: 0,
                intent: None,
                experiment: None,
                distributed: None,
                files: Vec::new(),
            },
            "H2".into(),
            QError::InvalidInput {
                field: "method.basis".into(),
                message: "no such basis".into(),
            },
        );
        let text = failed.to_json().expect("serialize");
        let read = CalcResult::from_json(&text).expect("a failure document must parse");

        assert_eq!(read.status, Status::Fail);
        assert!(read.energy.total.is_nan(), "NaN must survive as NaN");
        assert!(read.diag.residual.is_nan());
        assert!(read.error.is_some(), "the error must survive the trip");
        assert_eq!(read.run.id, "abc123");
    }

    #[test]
    fn numerical_convention_is_additive_and_preserved() {
        let legacy = sample();
        let text = legacy.to_json().unwrap();
        assert!(!text.contains("numerical_convention"));
        assert!(
            CalcResult::from_json(&text)
                .unwrap()
                .run
                .numerical_convention
                .is_none()
        );
        let mut current = legacy;
        current.run.numerical_convention = Some("test-native-convention/1".into());
        let read = CalcResult::from_json(&current.to_json().unwrap()).unwrap();
        assert_eq!(
            read.run.numerical_convention,
            current.run.numerical_convention
        );
    }

    use super::*;
    use crate::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};

    fn sample() -> CalcResult {
        let mut unc = Budget::new();
        unc.push(ErrorTerm::symmetric(
            TermKind::Numeric,
            1e-8,
            ConfidenceBasis::Bound,
        ));
        CalcResult {
            basis_selection: None,
            basis_adaptation: None,
            cache_audit: None,
            counterpoise: None,
            ecp: None,
            x2c: None,
            cell: None,
            plane_wave: None,
            gaussian_bloch: None,
            model: None,
            schema: RESULT_SCHEMA.to_string(),
            status: Status::Ok,
            run: RunInfo {
                id: "9f3a2c1e".into(),
                cached: false,
                version: "0.0.0".into(),
                numerical_convention: None,
                engine: "native-s".into(),
                wall_seconds: 0.01,
                determinism: "strong/fp64".into(),
                memory_limit_bytes: 4 << 30,
                intent: None,
                experiment: None,
                distributed: None,
                files: Vec::new(),
            },
            formula: "H2".into(),
            plan: PlanInfo {
                level: "RHF/STO-3G".into(),
                rationale: "pinned".into(),
                contract: None,
            },
            energy: Energies {
                total: -1.116_714_3,
                scf: -1.116_714_3,
                nuclear: 0.714_285_714,
                correlation: None,
            },
            unc,
            diag: Diagnostics {
                converged: true,
                iterations: 7,
                residual: 1e-9,
                homo: Some(-0.578),
                lumo: Some(0.670),
                xc_electrons: None,
                s_squared: None,
                s_squared_exact: None,
                stability: None,
                mean_field: None,
            },
            gradient: None,
            factorization: None,
            fitting: None,
            correlation: None,
            coupled_cluster: None,
            multireference: None,
            field_dipole: None,
            excitations: None,
            answer: None,
            anharmonic: None,
            solvation: None,
            embedding: None,
            dispersion: None,
            fragmentation: None,
            symmetry: None,
            polarizability: None,
            hyperpolarizability: None,
            spectroscopy: None,
            gw: None,
            rpa: None,
            basis_correction: None,
            md: None,
            resource: None,
            dynamics: None,
            opt: None,
            freq: None,
            freq_analytic: None,
            thermo: None,
            irc: None,
            neb: None,
            props: None,
            orbitals: None,
            decisions: Vec::new(),
            warnings: Vec::new(),
            remediation: Vec::new(),
            error: None,
        }
    }

    #[test]
    fn json_round_trips() {
        let a = sample();
        let b = CalcResult::from_json(&a.to_json().expect("to_json")).expect("from_json");
        assert_eq!(a, b);
    }

    /// The fields Qemica's parser reads must be present at their documented
    /// paths. This is the front-end contract expressed as a test.
    #[test]
    fn the_qemica_surface_is_present() {
        let json = sample().to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert!(v["energy"]["total"].is_number(), "total_energy path");
        assert!(v["energy"]["scf"].is_number(), "scf_energy path");
        assert!(v["diag"]["homo"].is_number(), "homo path");
        assert!(v["diag"]["lumo"].is_number(), "lumo path");
        assert!(v["diag"]["converged"].is_boolean(), "converged path");
        assert!(v["warnings"].is_array(), "warnings channel");
        assert_eq!(v["status"], "ok");
        assert_eq!(v["schema"], RESULT_SCHEMA);
    }

    /// `diag.stability` is additive: a result without it writes no such key
    /// and reads back without one, a result with it round-trips, and a full
    /// orbital space, whose lowest eigenvalue is `+∞`, writes no eigenvalue
    /// rather than a `null` a reader could take for a number.
    #[test]
    fn the_stability_block_is_additive_and_omits_an_eigenvalue_that_does_not_exist() {
        let plain = sample();
        let json = plain.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert!(v["diag"].get("stability").is_none());
        assert!(
            CalcResult::from_json(&json)
                .expect("read")
                .diag
                .stability
                .is_none()
        );

        let mut analysed = sample();
        analysed.diag.stability = Some(StabilityDiagnostics {
            converged: true,
            lowest_eigenvalue: Some(-0.611_84),
            lowest_class: "spin".into(),
            threshold: 1e-6,
            follows: 0,
            search: None,
        });
        let json = analysed.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(v["diag"]["stability"]["lowest_eigenvalue"], -0.611_84);
        assert_eq!(v["diag"]["stability"]["lowest_class"], "spin");
        assert_eq!(v["diag"]["stability"]["threshold"], 1e-6);
        assert_eq!(v["diag"]["stability"]["converged"], true);
        // The search record is additive in its turn: a block without it
        // writes no key and reads back without one.
        assert!(v["diag"]["stability"].get("search").is_none());
        assert_eq!(CalcResult::from_json(&json).expect("read"), analysed);

        let mut searched = analysed.clone();
        searched.diag.stability.as_mut().expect("block").search = Some(StabilitySearch {
            starts: 57,
            supplied_starts: 1,
            roots: 12,
            roots_converged: 12,
            products: 131,
            restarts: 2,
            exhaustive: false,
        });
        let json = searched.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let record = &v["diag"]["stability"]["search"];
        assert_eq!(record["starts"], 57);
        assert_eq!(record["supplied_starts"], 1);
        assert_eq!(record["roots"], 12);
        assert_eq!(record["roots_converged"], 12);
        assert_eq!(record["products"], 131);
        assert_eq!(record["restarts"], 2);
        assert_eq!(record["exhaustive"], false);
        assert_eq!(CalcResult::from_json(&json).expect("read"), searched);

        let mut full_space = analysed;
        full_space
            .diag
            .stability
            .as_mut()
            .expect("block")
            .lowest_eigenvalue = None;
        let json = full_space.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert!(v["diag"]["stability"].get("lowest_eigenvalue").is_none());
        assert_eq!(CalcResult::from_json(&json).expect("read"), full_space);
    }

    /// `correlation.no_pairs` is additive and written only when set: a block
    /// that correlated a pair is the bytes it was before the marker existed,
    /// a block stored without the key reads back unset, and a set marker
    /// round-trips.
    #[test]
    fn the_no_pairs_marker_is_written_only_when_set() {
        let mut correlated = sample();
        correlated.correlation = Some(CorrelationInfo {
            frozen_core: 0,
            same_spin: -0.01,
            opposite_spin: -0.03,
            smallest_denominator: 0.62,
            no_pairs: false,
            fno: None,
            f12: None,
            variant: None,
            double_hybrid: None,
        });
        let json = correlated.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(v["correlation"]["smallest_denominator"], 0.62);
        assert!(v["correlation"].get("no_pairs").is_none());
        assert_eq!(CalcResult::from_json(&json).expect("read"), correlated);

        let mut lone = correlated.clone();
        {
            let block = lone.correlation.as_mut().expect("block");
            block.no_pairs = true;
            block.same_spin = 0.0;
            block.opposite_spin = 0.0;
            block.smallest_denominator = 0.088;
        }
        let json = lone.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(v["correlation"]["no_pairs"], true);
        assert_eq!(v["correlation"]["smallest_denominator"], 0.088);
        assert_eq!(CalcResult::from_json(&json).expect("read"), lone);
    }

    /// The coupled-cluster block is additive: a result without one writes no
    /// key for it and is the bytes it was, a document stored before the block
    /// existed reads back without it, and a block round-trips with its
    /// optional members elided when absent.
    #[test]
    fn the_coupled_cluster_block_is_written_only_when_present() {
        let plain = sample();
        let json = plain.to_json().expect("json");
        assert!(!json.contains("coupled_cluster"));
        assert_eq!(CalcResult::from_json(&json).expect("read"), plain);

        let mut ccsd = sample();
        ccsd.energy.correlation = Some(-0.0706);
        ccsd.coupled_cluster = Some(CoupledClusterInfo {
            factorization: None,
            open_shell: None,
            frozen_natural: None,
            focal_point: None,
            method: "CCSD".into(),
            frozen_core: 1,
            active_occupied: 4,
            virtuals: 2,
            mp2_correlation: None,
            ccsd_correlation: -0.0706,
            triples_correction: None,
            t1_diagnostic: 0.006,
            t1_threshold: 0.02,
            iterations: 12,
            residual_norm: 3e-8,
            reference_energy_deviation: 1e-11,
            largest_singles: Vec::new(),
            largest_doubles: Vec::new(),
            pno: None,
        });
        let json = ccsd.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let block = &v["coupled_cluster"];
        assert_eq!(block["method"], "CCSD");
        assert_eq!(block["ccsd_correlation"], -0.0706);
        for absent in [
            "mp2_correlation",
            "triples_correction",
            "largest_singles",
            "largest_doubles",
            "pno",
        ] {
            assert!(block.get(absent).is_none(), "{absent} written when absent");
        }
        // Nothing second-order is written for a coupled-cluster result.
        assert!(v.get("correlation").is_none());
        assert_eq!(CalcResult::from_json(&json).expect("read"), ccsd);
        assert!(
            !ccsd
                .coupled_cluster
                .as_ref()
                .expect("block")
                .suspect_reference()
        );

        let mut triples = ccsd.clone();
        {
            let block = triples.coupled_cluster.as_mut().expect("block");
            block.method = "CCSD(T)".into();
            block.mp2_correlation = Some(-0.0491);
            block.triples_correction = Some(-0.0001);
            block.t1_diagnostic = 0.031;
            block.largest_singles = vec![CoupledClusterSingle {
                occupied: 3,
                virtual_orbital: 5,
                amplitude: -0.012,
            }];
            block.largest_doubles = vec![CoupledClusterDouble {
                occupied: [4, 4],
                virtual_orbitals: [5, 5],
                amplitude: -0.057,
            }];
        }
        let json = triples.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(v["coupled_cluster"]["triples_correction"], -0.0001);
        assert_eq!(
            v["coupled_cluster"]["largest_singles"][0]["virtual_orbital"],
            5
        );
        assert_eq!(
            v["coupled_cluster"]["largest_doubles"][0]["virtual_orbitals"][1],
            5
        );
        assert_eq!(CalcResult::from_json(&json).expect("read"), triples);
        assert!(
            triples
                .coupled_cluster
                .as_ref()
                .expect("block")
                .suspect_reference()
        );
    }

    /// The excitations block and the PNO member of the coupled-cluster block
    /// are additive: a result without them writes no key for either, and each
    /// round-trips with the members its method does not have elided.
    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "two literal blocks and the keys each must and must not write"
    )]
    fn the_excitation_and_pno_blocks_are_written_only_when_present() {
        let plain = sample();
        let json = plain.to_json().expect("json");
        for key in ["\"excitations\"", "\"pno\"", "\"spectrum\""] {
            assert!(!json.contains(key), "{key} written when absent");
        }

        let forbidden = ExcitedStateInfo {
            spin: "triplet".into(),
            energy: 0.25,
            energy_ev: 6.802_846_561_497,
            wavelength_nm: Some(182.253_410_116),
            spin_forbidden: true,
            symmetry: None,
            oscillator_strength: None,
            transition_dipole: None,
            transition_moments: None,
            x_norm: Some(1.0),
            y_norm: Some(0.0),
            r0: None,
            singles_weight: None,
            residual: 2e-7,
            contributions: vec![ExcitationContribution {
                occupied: 0,
                virtual_orbital: 1,
                amplitude: 1.0,
                deexcitation: None,
                weight: Some(1.0),
            }],
            doubles: Vec::new(),
            budget: None,
            solvent: None,
        };
        let mut excited = sample();
        excited.excitations = Some(ExcitationsInfo {
            method: "CIS".into(),
            ground_state: "the Hartree-Fock energy of the reference".into(),
            spin: "triplet".into(),
            roots: 1,
            approximation: Some("tda".into()),
            integrals: "dense".into(),
            symmetry_group: None,
            occupied: 1,
            virtuals: 1,
            frozen_core: None,
            gauge: "length".into(),
            tolerance: 1e-6,
            solves: vec![ExcitationSolve {
                spin: "triplet".into(),
                algorithm: "block Davidson on A".into(),
                iterations: 1,
                products: 1,
                restarts: Some(0),
                exhaustive: Some(true),
            }],
            states: vec![forbidden],
            sum_rule: None,
            eom: None,
            method_error: "not estimated".into(),
            budget: Some(Budget::new()),
            spectrum: Some(SpectrumInfo {
                shape: "gaussian".into(),
                fwhm_ev: 0.4,
                energies_ev: vec![6.0, 7.0],
                intensity_per_ev: vec![0.0, 0.0],
            }),
            factorization: None,
            solvent: None,
        });
        let json = excited.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let block = &v["excitations"];
        assert_eq!(block["method"], "CIS");
        assert_eq!(block["states"][0]["energy"], 0.25);
        assert_eq!(block["states"][0]["spin_forbidden"], true);
        assert_eq!(block["spectrum"]["energies_ev"][1], 7.0);
        for absent in [
            "oscillator_strength",
            "transition_dipole",
            "transition_moments",
            "r0",
            "singles_weight",
            "doubles",
            "budget",
        ] {
            assert!(
                block["states"][0].get(absent).is_none(),
                "{absent} written when absent"
            );
        }
        for absent in ["frozen_core", "sum_rule", "eom"] {
            assert!(block.get(absent).is_none(), "{absent} written when absent");
        }
        // The ground-state energy is the result's own, untouched.
        assert_eq!(v["energy"]["total"], plain.energy.total);
        assert_eq!(CalcResult::from_json(&json).expect("read"), excited);

        let mut local = sample();
        local.coupled_cluster = Some(CoupledClusterInfo {
            factorization: None,
            open_shell: None,
            frozen_natural: None,
            focal_point: None,
            method: "PNO-CCSD(T)".into(),
            frozen_core: 0,
            active_occupied: 5,
            virtuals: 2,
            mp2_correlation: Some(-0.0491),
            ccsd_correlation: -0.0706,
            triples_correction: Some(-0.0001),
            t1_diagnostic: 0.006,
            t1_threshold: 0.02,
            iterations: 12,
            residual_norm: 3e-8,
            reference_energy_deviation: 1e-11,
            largest_singles: Vec::new(),
            largest_doubles: Vec::new(),
            pno: Some(PnoInfo {
                extrapolation: None,
                model: "PNO-LCCSD(T) on dense integrals".into(),
                cut_pno: 1e-7,
                cut_pairs: 1e-5,
                cut_tno: None,
                singles_scale: 0.03,
                localization: "Foster-Boys".into(),
                localization_sweeps: 7,
                strong_pairs: 15,
                weak_pairs: 0,
                pair_natural_orbitals: vec![2; 15],
                singles_spaces: vec![2; 5],
                strong_pair_correlation: -0.0705,
                weak_pair_correlation: 0.0,
                pno_correction: -0.0001,
                truncated_mp2_correlation: -0.0490,
                triples: Some(PnoTriplesInfo {
                    mode: "canonical".into(),
                    evaluated: 35,
                    skipped: 0,
                    neglected_fock: 0.31,
                    approximation: None,
                    semicanonical: None,
                    iterations: None,
                }),
                truncation: vec![PnoTruncationTerm {
                    source: "pair natural orbitals".into(),
                    applied: -0.0001,
                    uncertainty: 0.0001,
                    evidence: "heuristic".into(),
                    note: "the whole correction".into(),
                }],
                truncation_uncertainty: 0.0001,
                domains: None,
            }),
        });
        let json = local.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let block = &v["coupled_cluster"]["pno"];
        assert_eq!(block["cut_pno"], 1e-7);
        assert_eq!(block["truncation"][0]["evidence"], "heuristic");
        assert_eq!(block["triples"]["mode"], "canonical");
        for absent in ["cut_tno", "convergence"] {
            assert!(block.get(absent).is_none(), "{absent} written when absent");
        }
        assert!(block["triples"].get("approximation").is_none());
        assert_eq!(CalcResult::from_json(&json).expect("read"), local);
    }

    /// The multireference block is additive: a result without one writes no
    /// key for it, a document stored before the block existed reads back
    /// without it, and a block round-trips with the members its method does
    /// not have elided.
    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one block in its three shapes, each written out member by member"
    )]
    fn the_multireference_block_is_written_only_when_present() {
        let plain = sample();
        let json = plain.to_json().expect("json");
        assert!(!json.contains("multireference"));
        assert_eq!(CalcResult::from_json(&json).expect("read"), plain);

        let space = MultireferenceSpace {
            electrons: 2,
            orbitals: 2,
            core_orbitals: 0,
            frozen_core: 0,
            selection: "window".into(),
            alpha: 1,
            beta: 1,
        };
        let casscf = CasscfInfo {
            energy_total: -1.137,
            energy_core: 0.0,
            energy_active: -1.851,
            energy_nuclear: 0.714,
            iterations: 1,
            gradient_norm: 0.0,
            lowest_curvature: None,
            rotations: 0,
            natural_occupations: vec![1.97, 0.03],
            spin_squared: 0.0,
            leading_determinants: vec![LeadingDeterminant {
                occupation: "20".into(),
                coefficient: 0.993,
            }],
            states: Vec::new(),
            start_retained: Vec::new(),
            relaxed_curvature: None,
            saddle_escapes: None,
            selected: None,
        };
        let mut scf = sample();
        scf.energy.correlation = Some(-0.0206);
        scf.multireference = Some(MultireferenceInfo {
            pdft: None,
            uno: None,
            integral_symmetry: None,
            factorization: None,
            method: "CASSCF".into(),
            reported: "CASSCF".into(),
            space: space.clone(),
            spin_squared_expected: 0.0,
            reference_energy_deviation: 1e-12,
            casscf: Some(casscf.clone()),
            baseline: Vec::new(),
            perturbation: None,
            selected_ci: None,
            selected_space: None,
        });
        let json = scf.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let block = &v["multireference"];
        assert_eq!(block["method"], "CASSCF");
        assert_eq!(block["space"]["selection"], "window");
        assert_eq!(
            block["casscf"]["leading_determinants"][0]["occupation"],
            "20"
        );
        for absent in ["baseline", "perturbation", "selected_ci"] {
            assert!(block.get(absent).is_none(), "{absent} written when absent");
        }
        assert!(block["casscf"].get("lowest_curvature").is_none());
        assert!(v.get("correlation").is_none());
        assert!(v.get("coupled_cluster").is_none());
        assert_eq!(CalcResult::from_json(&json).expect("read"), scf);

        let mut pt2 = scf.clone();
        {
            let block = pt2.multireference.as_mut().expect("block");
            block.method = "CASPT2".into();
            block.reported = "CASPT2 (imaginary shift 0.2)".into();
            block.baseline = vec![
                BaselineEntry {
                    method: "CASSCF".into(),
                    total: -1.137,
                    correction: 0.0,
                    classes: Vec::new(),
                    smallest_denominator: None,
                    reference_weight: None,
                },
                BaselineEntry {
                    method: "CASPT2 (imaginary shift 0.2)".into(),
                    total: -1.150,
                    correction: -0.013,
                    classes: vec![ClassEnergy {
                        class: "V(-2)_ab".into(),
                        energy: -0.013,
                    }],
                    smallest_denominator: Some(1.4),
                    reference_weight: Some(0.99),
                },
            ];
            block.perturbation = Some(PerturbationInfo {
                regularizer: None,
                uncorrected: None,
                evaluation: None,
                solver: None,
                states: Vec::new(),
                contraction: None,
                shift: Some(LevelShiftInfo {
                    kind: "imaginary".into(),
                    value: 0.2,
                }),
                ipea_shift: Some(0.0),
                small_denominator_threshold: 0.1,
                small_denominators: vec![SmallDenominator {
                    value: 0.05,
                    contribution: -0.001,
                    class: "V(-1)_a".into(),
                }],
                quasidegenerate: None,
                multistate: None,
                intermediates: None,
            });
        }
        let json = pt2.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let block = &v["multireference"];
        assert_eq!(block["perturbation"]["ipea_shift"], 0.0);
        assert_eq!(block["perturbation"]["shift"]["kind"], "imaginary");
        assert!(block["perturbation"].get("contraction").is_none());
        assert!(block["baseline"][0].get("classes").is_none());
        assert_eq!(block["baseline"][1]["classes"][0]["class"], "V(-2)_ab");
        assert_eq!(CalcResult::from_json(&json).expect("read"), pt2);

        let mut sci = sample();
        sci.multireference = Some(MultireferenceInfo {
            pdft: None,
            uno: None,
            integral_symmetry: None,
            factorization: None,
            selected_space: None,
            method: "SCI".into(),
            reported: "SCI E_var + E_PT2".into(),
            space: MultireferenceSpace {
                selection: "full".into(),
                ..space
            },
            spin_squared_expected: 0.0,
            reference_energy_deviation: 0.0,
            casscf: None,
            baseline: Vec::new(),
            perturbation: None,
            selected_ci: Some(SelectedCiInfo {
                pt2: None,
                spin_closure: None,
                extrapolation: None,
                criterion: "heat-bath".into(),
                epsilon1: 1e-4,
                epsilon2: 1e-8,
                energy_variational: -1.137,
                energy_pt2: 0.0,
                energy_total: -1.137,
                dimensions: vec![1, 2],
                sector_dimension: 4,
                complete: false,
                external_determinants: 2,
                smallest_denominator: Some(1.2),
                spin_squared: 0.0,
                natural_occupations: vec![1.97, 0.03],
                residual_norm: 1e-10,
                states_below: Vec::new(),
                leading_determinants: Vec::new(),
            }),
        });
        let json = sci.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let block = &v["multireference"];
        assert!(block.get("casscf").is_none());
        assert_eq!(block["selected_ci"]["dimensions"][1], 2);
        assert!(block["selected_ci"].get("states_below").is_none());
        assert_eq!(CalcResult::from_json(&json).expect("read"), sci);
    }

    /// The solvation and embedding blocks are additive: a result without
    /// them writes no key for either and is the bytes it was, and each block
    /// round-trips with its typed statements of what is excluded.
    #[test]
    fn the_environment_blocks_are_written_only_when_present() {
        let plain = sample();
        let json = plain.to_json().expect("json");
        assert!(!json.contains("solvation"));
        assert!(!json.contains("embedding"));
        assert_eq!(CalcResult::from_json(&json).expect("read"), plain);

        let mut solvated = sample();
        solvated.solvation = Some(SolvationInfo {
            model: "cpcm".into(),
            dielectric: 78.39,
            screening_factor: 77.39 / 78.39,
            radius_scale: 1.2,
            frequency: 3,
            surface_elements: 190,
            cavity_area: 140.5,
            cavity_volume: 151.25,
            energy_reported: ReportedEnergy::Solvated,
            energy_solvated: -75.997_5,
            energy_gas: -75.984_25,
            gas_iterations: 11,
            gas_residual: 4e-9,
            free_energy_electrostatic: -0.013_25,
            reaction_field_energy: -0.015_5,
            surface_charge: 0.012_5,
            ideal_surface_charge: 0.0,
            gauss_defect: 0.012_5,
            non_electrostatic: Exclusion::Excluded,
            smd: None,
            solvent_name: None,
            solver: None,
            ief_diagonal: None,
            certificate: None,
            outlying: None,
            conductor: None,
            corrected: None,
            sccs: None,
        });
        let json = solvated.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let block = &v["solvation"];
        assert_eq!(block["model"], "cpcm");
        assert_eq!(block["dielectric"], 78.39);
        assert_eq!(block["energy_reported"], "solvated");
        assert_eq!(block["non_electrostatic"], "excluded");
        assert_eq!(block["free_energy_electrostatic"], -0.013_25);
        assert!(v.get("embedding").is_none());
        assert_eq!(CalcResult::from_json(&json).expect("read"), solvated);

        let mut embedded = sample();
        embedded.embedding = Some(EmbeddingInfo {
            schema: "qemicore.embedding/1".into(),
            charges: 2,
            total_charge: 0.0,
            electronic: 0.25,
            nuclear: -0.125,
            interaction: 0.125,
            charge_self_energy: Exclusion::Excluded,
            potential: vec![0.5, -0.5],
            field: vec![[0.0, 0.0, 0.25], [0.0, 0.0, -0.25]],
            forces_on_charges: vec![[0.0, 0.0, 0.125], [0.0, 0.0, 0.125]],
        });
        let json = embedded.to_json().expect("json");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let block = &v["embedding"];
        assert_eq!(block["schema"], "qemicore.embedding/1");
        assert_eq!(block["charge_self_energy"], "excluded");
        assert_eq!(block["forces_on_charges"][1][2], 0.125);
        assert!(v.get("solvation").is_none());
        assert_eq!(CalcResult::from_json(&json).expect("read"), embedded);
    }

    /// Run-varying data must be confined to `run`, or `diff` stops being a
    /// determinism check.
    #[test]
    fn run_varying_fields_are_confined_to_run() {
        let mut a = sample();
        let mut b = sample();
        b.run.wall_seconds = 99.0;
        b.run.id = "different".into();
        // Everything outside `run` must be untouched by timing differences.
        a.run = b.run.clone();
        assert_eq!(
            a, b,
            "only the `run` block may vary between identical inputs"
        );
    }

    #[test]
    fn a_failure_carries_its_code() {
        let run = sample().run;
        let r = CalcResult::failed(
            run,
            "H2".into(),
            QError::ScfNoConvergence {
                iterations: 60,
                residual: 4.1e-5,
                threshold: 1e-8,
                stage: "scf/diis".into(),
            },
        );
        assert_eq!(r.status, Status::Fail);
        let json = r.to_json().expect("json");
        assert!(
            json.contains("SCF_NO_CONV"),
            "stable code must reach the JSON"
        );
    }
}
