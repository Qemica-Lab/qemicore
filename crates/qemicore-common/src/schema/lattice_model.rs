//! Model-Hamiltonian jobs: a one-band Hubbard model given by its parameters
//! rather than by a structure ([`crate::schema::job::JobSpec::model`]), and
//! what such a job reports ([`crate::schema::result::CalcResult::model`]).
//!
//! Two properties read the block. `task.prop = "crossover"` solves one finite
//! half-filled cluster — a chain or a rectangle — by every classical method
//! the engine has and reports them side by side, each with the error it
//! states. `task.prop = "dmft"` runs single-site dynamical mean-field theory
//! on the band of a one-orbital tight-binding model: a downfolded model
//! (`qemicore.tight-binding/1`, inline or by file) or the nearest-neighbour
//! band of a chain or a square lattice.
//!
//! Energies are in the unit of the model: the unit of `t` for a lattice given
//! by its parameters, Hartree for a tight-binding document, which is written
//! in Hartree. Nothing converts between them.
//!
//! Every member is optional except `u`, and absent members are not written
//! into the canonical document, so a job's identity is what it wrote.

use serde::{Deserialize, Serialize};

/// Largest tight-binding file a job may name, bytes.
pub const MAX_TIGHT_BINDING_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// A one-band Hubbard model, `task.prop = "crossover"` or `"dmft"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    /// `"chain"` or `"rectangle"`: the cluster of a crossover, or the
    /// nearest-neighbour band of a DMFT job (the infinite chain or square
    /// lattice). Required by a crossover; a DMFT job gives it or a
    /// tight-binding model, not both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lattice: Option<String>,
    /// Sites along the first direction of a crossover cluster.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lx: Option<u32>,
    /// Sites along the second direction of a crossover rectangle; a chain
    /// takes none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ly: Option<u32>,
    /// Nearest-neighbour hopping amplitude `t`; the Hamiltonian holds `−t`.
    /// Required with `lattice`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t: Option<f64>,
    /// On-site interaction `U`, in the unit of the model; nonnegative.
    pub u: f64,
    /// Boundary of a crossover cluster: `"open"` or `"periodic"` for every
    /// direction, or one per direction of a rectangle. Default: open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary: Option<ModelBoundarySpec>,
    /// Electron count of a crossover: `"half"`, the only sector the
    /// comparison is made in. Default: half.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filling: Option<String>,
    /// A one-orbital `qemicore.tight-binding/1` document — what a downfold
    /// job writes with `cell.downfold.export = ["json"]` — for a DMFT job.
    /// Energies in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tight_binding: Option<serde_json::Value>,
    /// The same document by path, relative to the job file. The file's reader
    /// replaces it by `tight_binding`, so the two are one job with one run id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tight_binding_file: Option<String>,
    /// The Γ-centred k mesh the DMFT job samples the band on. Default: the
    /// tight-binding document's own mesh; required with `lattice`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<[u32; 3]>,
    /// Controls of the AFQMC row of a crossover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub afqmc: Option<ModelAfqmcSpec>,
    /// Controls of the DMFT loop: the DMFT row of a crossover, or a DMFT job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dmft: Option<ModelDmftSpec>,
    /// Controls of the DMRG row of a crossover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dmrg: Option<ModelDmrgSpec>,
}

/// The boundary of a crossover cluster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum ModelBoundarySpec {
    /// One boundary for every direction.
    Uniform(String),
    /// One boundary per direction of a rectangle, `[x, y]`.
    PerDirection([String; 2]),
}

/// Controls of constrained-path AFQMC. Every member is optional; each absent
/// one takes the solver's default. The seed is the job's `rng_seed`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelAfqmcSpec {
    /// Imaginary-time step `Δτ`, in inverse units of the model's energy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_step: Option<f64>,
    /// Walkers kept by population control.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub walkers: Option<u32>,
    /// Steps before measurement begins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equilibration_steps: Option<u32>,
    /// Steps measured, at least 16.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurement_steps: Option<u32>,
    /// Steps between population controls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_interval: Option<u32>,
    /// Population controls over which discarded weight is restored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_window: Option<u32>,
    /// Steps between re-orthonormalisations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orthonormalisation_interval: Option<u32>,
    /// `"free"` (the ground state of the hopping) or `"uhf"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trial: Option<String>,
    /// `ε` of the guiding function `√(⟨Ψ_T|φ⟩² + ε²⟨φ|φ⟩)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regularisation: Option<f64>,
}

/// Controls of single-site DMFT. Every member is optional; each absent one
/// takes the solver's default.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelDmftSpec {
    /// Chemical potential `μ`, DMFT jobs only. Default: `ε̄ + U/2`, with `ε̄`
    /// the mean of the sampled band — half filling of a particle–hole
    /// symmetric band. A crossover fixes `μ = U/2` and refuses it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu: Option<f64>,
    /// Fictitious inverse temperature of the Matsubara grid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    /// Positive Matsubara frequencies; every one is reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequencies: Option<u32>,
    /// The lowest frequencies the bath is fitted on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_frequencies: Option<u32>,
    /// Bath sites, one to five.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bath_sites: Option<u32>,
    /// Weight of the new hybridisation in the mixing, in `(0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixing: Option<f64>,
    /// Convergence threshold, on each of `max_n |ΔG_loc(iω_n)|`, the bath's
    /// change `max_n |ΔΔ_bath(iω_n)|` and the energy's change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// Most iterations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// The physical temperature, DMFT jobs only: the loop then runs at
    /// finite temperature through `qemicore_embed::dmft::run_thermal` (the
    /// grid's `β` is the physical one, the impurity solved by a thermal
    /// Lehmann sum) and `beta` is refused beside it. Absent, the loop is the
    /// zero-temperature one of `qemicore_wannier::dmft`, unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<super::quantum_solvers::ModelTemperatureSpec>,
    /// Who solves the impurity, DMFT jobs only: `"auto"` (the default; no
    /// crossover verdict is held at this step, so the classical default
    /// runs), `"classical"` (exact diagonalisation) or `"quantum"` (the
    /// quantum Krylov solver of `qemicore_estim` on the statevector
    /// simulator, research; it refuses a finite temperature and an impurity
    /// above its qubit budget, and exact diagonalisation then runs, the
    /// refusal recorded in `model.dmft.solver`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
}

/// Controls of the DMRG row of a crossover. Every member is optional; each
/// absent one takes the solver's default. The seed of the random starting
/// state is the job's `rng_seed`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelDmrgSpec {
    /// Most states kept on a bond.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bond: Option<u32>,
    /// Sweeps after which the run stops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_sweeps: Option<u32>,
    /// Change in the sweep energy below which the run is converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_tolerance: Option<f64>,
    /// Fraction of the squared weight below which singular values are
    /// discarded besides those `max_bond` drops, in `[0, 1)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff: Option<f64>,
}

/// What a model-Hamiltonian job computed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ModelResult {
    /// `"crossover"` or `"dmft"`.
    pub property: String,
    /// The energy unit of every number: `"t"` for a lattice given by its
    /// parameters, `"hartree"` for a tight-binding document.
    pub unit: String,
    /// The comparison, for `task.prop = "crossover"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crossover: Option<ModelCrossover>,
    /// The mean-field solution, for `task.prop = "dmft"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dmft: Option<ModelDmft>,
}

/// One cluster solved by every classical method, side by side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ModelCrossover {
    /// Sites of the cluster.
    pub sites: usize,
    /// Bonds of the cluster.
    pub bonds: usize,
    /// On-site `U`.
    pub u: f64,
    /// Spin-up electrons.
    pub up: usize,
    /// Spin-down electrons.
    pub down: usize,
    /// One row per method that ran: exact diagonalisation (when the sector
    /// fits), AFQMC, DMFT, DMRG (when the cluster fits), in that order.
    pub rows: Vec<ModelRow>,
    /// Methods that did not run, and why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<ModelOmission>,
    /// The rows as a plain-text table.
    pub table: String,
}

/// One method's line of a crossover.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ModelRow {
    /// `"exact_diagonalisation"`, `"afqmc"`, `"dmft"` or `"dmrg"`.
    pub method: String,
    /// Energy per site.
    pub energy_per_site: f64,
    /// Its error per site, when the method states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_error: Option<f64>,
    /// What the error is: `"residual"` (a Lanczos residual, bounding the
    /// distance to an eigenvalue), `"statistical"` (one reblocked standard
    /// error), `"variational_upper_bound"` (the energy of a state, above the
    /// sector's ground energy; no number) or `"none"` (an approximation whose
    /// error is not estimated).
    pub energy_error_kind: String,
    /// Double occupancy `⟨n↑n↓⟩` per site.
    pub double_occupancy: f64,
    /// Its statistical error, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub double_occupancy_error: Option<f64>,
    /// What the double occupancy is: `"exact"`, `"mixed"` (biased by the
    /// trial), `"local"` (the impurity's) or `"variational_state"` (of the
    /// state DMRG returned).
    pub double_occupancy_kind: String,
    /// The method's own cost counters.
    pub cost: Vec<ModelCounter>,
    /// Qualifications a reader needs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// One named cost counter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ModelCounter {
    /// What is counted.
    pub name: String,
    /// The count.
    pub value: u64,
}

/// A method of a crossover that did not run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ModelOmission {
    /// The method, spelled as in [`ModelRow::method`].
    pub method: String,
    /// Why.
    pub reason: String,
}

/// Single-site DMFT on a sampled band.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ModelDmft {
    /// Where the band came from: `"tight_binding"`, `"chain"` or
    /// `"rectangle"`.
    pub lattice: String,
    /// The k mesh the band was sampled on.
    pub mesh: [u32; 3],
    /// Levels of the sampled density of states (k points).
    pub levels: usize,
    /// Mean `ε̄` of the sampled band: the lattice's on-site energy.
    pub mean_level: f64,
    /// Variance of the sampled band.
    pub variance: f64,
    /// On-site `U`.
    pub u: f64,
    /// Chemical potential `μ` the loop ran at.
    pub mu: f64,
    /// Inverse temperature of the grid: fictitious on a zero-temperature
    /// loop, the physical one on a finite-temperature loop
    /// ([`Self::temperature`]).
    pub beta: f64,
    /// Bath sites.
    pub bath_sites: usize,
    /// Frequencies the bath was fitted on.
    pub fit_frequencies: usize,
    /// Mixing weight.
    pub mixing: f64,
    /// Convergence threshold, on each of `max_n |ΔG_loc|`, the bath's change
    /// and the energy's change.
    pub tolerance: f64,
    /// Iteration limit.
    pub max_iterations: usize,
    /// Whether the convergence criterion was met. A loop that reached its
    /// limit is reported, with this false and its last change.
    pub converged: bool,
    /// `max_n |ΔG_loc|` of every iteration after the first; on a
    /// finite-temperature loop, the largest change of the self-energy,
    /// `qemicore_embed::dmft`'s criterion.
    pub changes: Vec<f64>,
    /// The positive Matsubara frequencies `ω_n`.
    pub matsubara: Vec<f64>,
    /// `G_imp(iω_n)` as `[re, im]`.
    pub impurity_green: Vec<[f64; 2]>,
    /// `G_loc(iω_n)` as `[re, im]`.
    pub local_green: Vec<[f64; 2]>,
    /// `Σ(iω_n)` as `[re, im]`.
    pub self_energy: Vec<[f64; 2]>,
    /// `Z = [1 − Im Σ(iω₀)/ω₀]⁻¹`: a Matsubara estimate at the fictitious `β`.
    pub quasiparticle_weight: f64,
    /// `⟨n↑ n↓⟩` of the impurity.
    pub double_occupancy: f64,
    /// `⟨n↑ + n↓⟩` of the impurity.
    pub occupation: f64,
    /// Kinetic energy per site, measured from `mean_level`, as half the
    /// impurity's hybridisation energy.
    pub kinetic_energy: f64,
    /// `kinetic_energy + U · double_occupancy + mean_level · occupation`: the
    /// energy per site of the band as given. Results written before
    /// 2026-11-30 left the last term out; it is zero when `mean_level` is.
    pub energy_per_site: f64,
    /// `max_n |G_imp − G_loc|`: how far the discrete bath is from the
    /// self-consistent hybridisation.
    pub bath_mismatch: f64,
    /// `√χ²` of the last bath fit.
    pub fit_residual: f64,
    /// Levels `ε_l` of the last bath, from the chemical potential.
    pub bath_energies: Vec<f64>,
    /// Couplings `V_l` of the last bath.
    pub bath_couplings: Vec<f64>,
    /// Degeneracy of the last impurity ground state.
    pub degeneracy: usize,
    /// What the loop cost.
    pub cost: Vec<ModelCounter>,
    /// The bath's change between iterations, `max_n |ΔΔ_bath(iω_n)|`, of
    /// every iteration after the first: the loop also converges on it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bath_changes: Vec<f64>,
    /// `|ΔE|` of the energy per site of every iteration after the first: the
    /// loop also converges on it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub energy_changes: Vec<f64>,
    /// Kinetic energy per site from the lattice side,
    /// `(4/β) Σ_n Re[Δ G_loc]` with its tail in closed form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lattice_kinetic_energy: Option<f64>,
    /// The stated uncertainty of `energy_per_site`: the last energy change
    /// carried to the fixed point, the discrete bath's kinetic energy against
    /// the lattice's, the truncation of the lattice's Matsubara sum, and
    /// `|mean_level|` times the impurity's occupation against the lattice's,
    /// added linearly. Measured, not a bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_uncertainty: Option<f64>,
    /// Which impurity solver ran and why: the solver registry's record of
    /// its one selection for the loop (`qemicore_wannier::solver::Choice`).
    /// Absent on results from before the registry was consulted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
    /// The physical temperature of a finite-temperature loop; absent, key
    /// and all, from a zero-temperature one, whose `beta` is fictitious.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<super::quantum_solvers::ModelDmftTemperature>,
    /// The typed error terms of a finite-temperature loop
    /// (`matsubara.temperature`, the bath fit's, and the thermal solver's
    /// `thermal.*` terms of its last iteration); empty, key and all, on a
    /// zero-temperature one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<super::quantum_solvers::SolverErrorTerm>,
}
