//! Model-Hamiltonian jobs: `task.prop = "crossover"` and `"dmft"` on a
//! one-band Hubbard model given in the job's `model` block.
//!
//! The methods live in `qemicore_wannier` (exact diagonalisation, AFQMC,
//! single-site DMFT with its exact-diagonalisation impurity solver, and the
//! crossover that runs the three side by side) and in `qemicore_stateprep`
//! (DMRG), each with its own card. This module writes a request's numbers
//! into their settings, calls them, and writes down what they returned.
//!
//! # The crossover
//!
//! A finite cluster — a chain of `lx` sites or an `lx × ly` rectangle, open
//! or periodic, at half filling — is solved by `qemicore_wannier::crossover::run`,
//! which gives the exact-diagonalisation row (when the sector fits), the
//! AFQMC row and the DMFT row, each with the error its method states. The
//! DMRG row is added here: `qemicore-wannier` sits below the quantum stack
//! and may not call `qemicore_stateprep::dmrg`, so the crossover lists DMRG as
//! omitted for a caller above both to fill. This module is that caller. The
//! cluster becomes a `qemicore_stateprep::System` — one-body `h = K` (the
//! hopping matrix, `−t` on each bond) and the two-body array zero but for
//! `(ii|ii) = U`, which is `U Σ_i n_i↑ n_i↓` in the system's convention — in
//! the sector `(N/2, N/2)`, and the energy DMRG returns is `⟨ψ|H|ψ⟩` of the
//! state it returns: a variational upper bound on the sector's ground energy,
//! with no number for its distance from it. The double occupancy of that row
//! is the doubly occupied weight of each site's one-orbital reduced density
//! matrix (`qemicore_stateprep::entropy`), averaged over sites. Above the
//! DMRG's orbital ceiling the row is omitted with the reason.
//!
//! The AFQMC seed and the DMRG starting state's seed are the job's
//! `rng_seed`.
//!
//! # DMFT
//!
//! The band of a one-orbital tight-binding model is sampled on a Γ-centred
//! mesh by `qemicore_wannier::dmft::Lattice::from_tight_binding` and the loop
//! run by `qemicore_wannier::dmft::run_with`, its impurity solver selected
//! once from the solver registry (`crate::solver_choice`: the classical
//! exact diagonalisation of `qemicore_wannier::active_ed`, the selection
//! recorded as `model.dmft.solver`, and its workspace admitted by
//! `active_ed::workspace_bytes`). The model is either a
//! `qemicore.tight-binding/1` document — what a downfold job writes beside its
//! result, in Hartree — inline or by file, or the nearest-neighbour band of
//! the infinite chain or square lattice, built here as the same document
//! with unit lattice vectors and hoppings `−t` to the two or four nearest
//! cells. `μ` defaults to `ε̄ + U/2`, `ε̄` the mean of the sampled band.
//!
//! `qemicore_embed` has a DMFT loop and an impurity solver of its own,
//! reached through the `embed` verb on Hubbard lattices built from cells; that
//! route refuses a downfolded model by name and is unchanged. This job
//! is the route for a band given as a tight-binding model, and it uses the
//! `qemicore_wannier` implementation, whose `from_tight_binding` is the
//! sampler.
//!
//! # What is refused
//!
//! Everything a model job does not read — a structure, a cell, a level of
//! theory, engine settings, any task member but `prop`, `intent` and
//! `experiment` — by name; the `model` block on every other property; and
//! within the block every member the property does not read.

use std::time::Instant;

use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::job::{JobSpec, MethodSpec, TaskSpec};
use qemicore_common::schema::lattice_model::{
    ModelAfqmcSpec, ModelBoundarySpec, ModelCounter, ModelCrossover, ModelDmft, ModelDmftSpec,
    ModelDmrgSpec, ModelOmission, ModelResult, ModelRow, ModelSpec,
};
use qemicore_common::schema::plan::{BasisNeed, CostEstimate, MemoryNeed, PlanDocument};
use qemicore_common::schema::quantum_solvers::{ModelDmftTemperature, SolverErrorTerm};
use qemicore_common::schema::result::{CalcResult, PlanInfo, Status};
use qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN;
use qemicore_common::{QError, Result};
use qemicore_stateprep::{System, dmrg, entropy};
use qemicore_tensor::dense::Matrix;
use qemicore_wannier::solver::Verdict;
use qemicore_wannier::{
    afqmc,
    crossover::{self, DoubleKind, ErrorKind, Method},
    dmft, ed,
    hubbard::{Boundary, Cluster, Filling},
    interpolate::{self, TightBinding},
};
use serde_json::{Value, json};

use crate::plan::PLAN_SCHEMA;

/// The properties this module answers to.
pub const PROPERTIES: [&str; 2] = ["crossover", "dmft"];

/// The engine name a model result carries.
pub const ENGINE: &str = "native-lattice-model";

/// Lattices a model block names.
pub const LATTICES: [&str; 2] = ["chain", "rectangle"];

/// Boundaries a crossover cluster takes.
pub const BOUNDARIES: [&str; 2] = ["open", "periodic"];

/// AFQMC trial spellings.
pub const TRIALS: [&str; 2] = ["free", "uhf"];

/// Most Matsubara frequencies a DMFT loop may report: every one is written
/// into the result, so the count is bounded here rather than truncated.
pub const MAX_REPORTED_FREQUENCIES: usize = 1024;

/// The warning raised when a DMFT loop reached its iteration limit.
pub const DMFT_WARNING: &str = "MODEL_DMFT_NOT_CONVERGED";

/// The warning raised when the AFQMC constraint acted.
pub const AFQMC_CONSTRAINED_WARNING: &str = "MODEL_AFQMC_CONSTRAINED";

/// The warning raised when AFQMC reblocking found no plateau.
pub const AFQMC_PLATEAU_WARNING: &str = "MODEL_AFQMC_NO_PLATEAU";

/// The warning raised when the DMRG sweeps did not settle.
pub const DMRG_WARNING: &str = "MODEL_DMRG_NOT_CONVERGED";

/// What a model result's budget says of `energy.total`.
pub const ENERGY_OMISSION: &str = "a model job reports energies per site in the model's unit in its model block, each row with the error its method states; energy.total is not reported and carries no budget";

/// What a model job reads, as its refusals state it.
const READS: &str = "a model job (task.prop = \"crossover\" or \"dmft\") solves the one-band \
    Hubbard model of its `model` block and reads `model`, `task.prop`, `task.intent`, \
    `task.experiment` and, for a crossover, `rng_seed`; nothing else, and a setting accepted \
    and discarded is not offered";

/// Which property a job asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The classical solvers side by side on one cluster.
    Crossover,
    /// Single-site DMFT on a sampled band.
    Dmft,
}

impl Kind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Crossover => PROPERTIES[0],
            Self::Dmft => PROPERTIES[1],
        }
    }
}

/// The property a job names, when it is one of this module's.
pub(crate) fn requested(spec: &JobSpec) -> Option<Kind> {
    match spec.task.prop.as_str() {
        "crossover" => Some(Kind::Crossover),
        "dmft" => Some(Kind::Dmft),
        _ => None,
    }
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

fn refuse(what: impl Into<String>) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(READS.into()),
    }
}

/// The controls of a crossover, every default filled.
#[derive(Debug, Clone)]
pub(crate) struct CrossoverControls {
    /// The cluster.
    pub cluster: Cluster,
    /// The AFQMC and DMFT controls handed to `crossover::run`.
    pub settings: crossover::Settings,
    /// The DMRG controls.
    pub dmrg: dmrg::Options,
}

/// The controls of a DMFT job, every default filled but `μ`, which needs
/// the sampled band.
#[derive(Debug, Clone)]
pub(crate) struct DmftControls {
    /// `"tight_binding"`, `"chain"` or `"rectangle"`.
    pub source: &'static str,
    /// The model.
    pub model: TightBinding,
    /// The k mesh.
    pub mesh: [u32; 3],
    /// `U`.
    pub u: f64,
    /// `μ`, when given.
    pub mu: Option<f64>,
    /// The loop's controls, with `μ` still to be set; on a
    /// finite-temperature loop `beta` is the physical one.
    pub settings: dmft::Settings,
    /// The physical temperature, when the job gave one: the loop is then
    /// `qemicore_embed::dmft::run_thermal`'s.
    pub temperature: Option<Thermal>,
    /// The verdict the impurity solver is selected under.
    pub verdict: Verdict,
}

/// The physical temperature of a finite-temperature DMFT job.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Thermal {
    /// `β`, inverse model units.
    pub beta: f64,
    /// Kelvin, when the job gave them.
    pub kelvin: Option<f64>,
}

/// A request resolved to the solvers' settings.
#[derive(Debug, Clone)]
pub(crate) enum Controls {
    /// A crossover.
    Crossover(Box<CrossoverControls>),
    /// A DMFT job.
    Dmft(Box<DmftControls>),
}

/// Refuse, by name, the `model` block on any other property, and on a model
/// job everything it does not read and every malformed control.
///
/// # Errors
/// `INVALID_INPUT` and `UNSUPPORTED`, naming the member.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let Some(kind) = requested(spec) else {
        if spec.model.is_some() {
            return Err(invalid(
                "model",
                format!(
                    "the model block is read by task.prop = {}; task.prop is {:?}, which reads \
                     none of it. Drop the block, or name one of those",
                    PROPERTIES.join(", "),
                    spec.task.prop
                ),
            ));
        }
        return Ok(());
    };
    refuse_what_is_not_read(spec, kind)?;
    controls(spec, kind).map(|_| ())
}

fn refuse_what_is_not_read(spec: &JobSpec, kind: Kind) -> Result<()> {
    let name = kind.label();
    let read = TaskSpec {
        prop: TaskSpec::default().prop,
        intent: None,
        experiment: None,
        ..spec.task.clone()
    };
    let unread = [
        ("a structure (mol.geom)", !spec.mol.geom.trim().is_empty()),
        (
            "mol.charge, mol.mult or mol.format",
            spec.mol.charge != 0 || spec.mol.mult != 1 || spec.mol.format.is_some(),
        ),
        ("a cell", spec.cell.is_some()),
        ("a second structure (product)", spec.product.is_some()),
        ("embedding charges", spec.embedding.is_some()),
        ("a fragmentation block", spec.fragmentation.is_some()),
        ("an answer block", spec.answer.is_some()),
        (
            "a level of theory (method)",
            spec.method != MethodSpec::default(),
        ),
        ("engine settings (engine)", !spec.engine.is_empty()),
        ("params", !spec.params.is_empty()),
        (
            "a task member other than prop, intent and experiment",
            read != TaskSpec::default(),
        ),
        (
            "rng_seed, which no DMFT step reads",
            kind == Kind::Dmft && spec.rng_seed != 0,
        ),
    ];
    match unread.iter().find(|(_, set)| *set) {
        None => Ok(()),
        Some((what, _)) => Err(refuse(format!(
            "{what} on a model job (task.prop = {name:?})"
        ))),
    }
}

fn block(spec: &JobSpec, kind: Kind) -> Result<&ModelSpec> {
    spec.model.as_ref().ok_or_else(|| {
        invalid(
            "model",
            format!(
                "task.prop = {:?} needs the model block: the lattice and its t, or a \
                 tight-binding model, and U; nothing is assumed",
                kind.label()
            ),
        )
    })
}

fn misplaced(member: &str, kind: Kind) -> QError {
    invalid(
        &format!("model.{member}"),
        format!(
            "not read by task.prop = {:?}, which would accept and discard it",
            kind.label()
        ),
    )
}

/// The block resolved to the solvers' settings.
///
/// # Errors
/// As [`validate_request`].
pub(crate) fn controls(spec: &JobSpec, kind: Kind) -> Result<Controls> {
    let model = block(spec, kind)?;
    if !model.u.is_finite() {
        return Err(invalid("model.u", "U must be finite"));
    }
    match kind {
        Kind::Crossover => {
            crossover_controls(model, spec.rng_seed).map(|c| Controls::Crossover(Box::new(c)))
        }
        Kind::Dmft => dmft_controls(model).map(|c| Controls::Dmft(Box::new(c))),
    }
}

fn boundary(name: &str, field: &str) -> Result<Boundary> {
    match name {
        "open" => Ok(Boundary::Open),
        "periodic" => Ok(Boundary::Periodic),
        other => Err(invalid(
            field,
            format!("{other:?} is not a boundary; give \"open\" or \"periodic\""),
        )),
    }
}

fn positive(value: Option<u32>, field: &str) -> Result<usize> {
    match value {
        Some(n) if n > 0 => Ok(n as usize),
        Some(_) => Err(invalid(field, "must be at least one")),
        None => Err(invalid(field, "is required")),
    }
}

fn hopping(model: &ModelSpec) -> Result<f64> {
    match model.t {
        Some(t) if t.is_finite() => Ok(t),
        Some(_) => Err(invalid("model.t", "t must be finite")),
        None => Err(invalid(
            "model.t",
            "the lattice needs its hopping amplitude t; none is assumed",
        )),
    }
}

fn cluster_of(model: &ModelSpec) -> Result<Cluster> {
    let t = hopping(model)?;
    let lattice = model.lattice.as_deref().ok_or_else(|| {
        invalid(
            "model.lattice",
            "a crossover needs the cluster: \"chain\" or \"rectangle\"",
        )
    })?;
    let lx = positive(model.lx, "model.lx")?;
    match lattice {
        "chain" => {
            if model.ly.is_some() {
                return Err(invalid(
                    "model.ly",
                    "a chain has one direction; ly would be accepted and discarded",
                ));
            }
            let edge = match &model.boundary {
                None => Boundary::Open,
                Some(ModelBoundarySpec::Uniform(name)) => boundary(name, "model.boundary")?,
                Some(ModelBoundarySpec::PerDirection(_)) => {
                    return Err(invalid(
                        "model.boundary",
                        "a chain has one direction: give one boundary",
                    ));
                }
            };
            Cluster::chain(lx, t, model.u, edge)
        }
        "rectangle" => {
            let ly = positive(model.ly, "model.ly")?;
            let edges = match &model.boundary {
                None => [Boundary::Open; 2],
                Some(ModelBoundarySpec::Uniform(name)) => {
                    let edge = boundary(name, "model.boundary")?;
                    [edge, edge]
                }
                Some(ModelBoundarySpec::PerDirection([x, y])) => [
                    boundary(x, "model.boundary[0]")?,
                    boundary(y, "model.boundary[1]")?,
                ],
            };
            Cluster::rectangle(lx, ly, t, model.u, edges)
        }
        other => Err(invalid(
            "model.lattice",
            format!("{other:?} is not a lattice; give \"chain\" or \"rectangle\""),
        )),
    }
}

fn afqmc_settings(given: Option<&ModelAfqmcSpec>, seed: u64) -> Result<afqmc::Settings> {
    let defaults = afqmc::Settings::default();
    let block = given.cloned().unwrap_or_default();
    let count = |value: Option<u32>, default: usize| value.map_or(default, |v| v as usize);
    let trial = match block.trial.as_deref() {
        None => defaults.trial,
        Some("free") => afqmc::Trial::Free,
        Some("uhf") => afqmc::Trial::Uhf,
        Some(other) => {
            return Err(invalid(
                "model.afqmc.trial",
                format!("{other:?} is not a trial; give \"free\" or \"uhf\""),
            ));
        }
    };
    let settings = afqmc::Settings {
        time_step: block.time_step.unwrap_or(defaults.time_step),
        walkers: count(block.walkers, defaults.walkers),
        equilibration_steps: count(block.equilibration_steps, defaults.equilibration_steps),
        measurement_steps: count(block.measurement_steps, defaults.measurement_steps),
        population_interval: count(block.population_interval, defaults.population_interval),
        population_window: count(block.population_window, defaults.population_window),
        orthonormalisation_interval: count(
            block.orthonormalisation_interval,
            defaults.orthonormalisation_interval,
        ),
        trial,
        regularisation: block.regularisation.unwrap_or(defaults.regularisation),
        seed,
    };
    if !(settings.time_step.is_finite() && settings.time_step > 0.0) {
        return Err(invalid(
            "model.afqmc.time_step",
            "Δτ must be positive and finite",
        ));
    }
    if settings.walkers == 0 || settings.walkers > afqmc::MAX_WALKERS {
        return Err(invalid(
            "model.afqmc.walkers",
            format!("between 1 and {}", afqmc::MAX_WALKERS),
        ));
    }
    if settings.measurement_steps < qemicore_wannier::reblock::MIN_BLOCKS {
        return Err(invalid(
            "model.afqmc.measurement_steps",
            format!(
                "at least {} measured steps are needed to reblock",
                qemicore_wannier::reblock::MIN_BLOCKS
            ),
        ));
    }
    if settings
        .equilibration_steps
        .saturating_add(settings.measurement_steps)
        > afqmc::MAX_STEPS
    {
        return Err(invalid(
            "model.afqmc",
            format!(
                "equilibration and measurement steps together at most {}",
                afqmc::MAX_STEPS
            ),
        ));
    }
    if settings.population_interval == 0 || settings.orthonormalisation_interval == 0 {
        return Err(invalid(
            "model.afqmc",
            "population_interval and orthonormalisation_interval must be at least one",
        ));
    }
    if !(settings.regularisation.is_finite() && settings.regularisation >= 0.0) {
        return Err(invalid(
            "model.afqmc.regularisation",
            "ε must be finite and nonnegative",
        ));
    }
    Ok(settings)
}

fn dmft_settings(given: Option<&ModelDmftSpec>, u: f64, reported: bool) -> Result<dmft::Settings> {
    let defaults = dmft::Settings::new(u, 0.0);
    let block = given.cloned().unwrap_or_default();
    let count = |value: Option<u32>, default: usize| value.map_or(default, |v| v as usize);
    let settings = dmft::Settings {
        u,
        mu: 0.0,
        beta: block.beta.unwrap_or(defaults.beta),
        frequencies: count(block.frequencies, defaults.frequencies),
        fit_frequencies: count(block.fit_frequencies, defaults.fit_frequencies),
        bath_sites: count(block.bath_sites, defaults.bath_sites),
        mixing: block.mixing.unwrap_or(defaults.mixing),
        tolerance: block.tolerance.unwrap_or(defaults.tolerance),
        max_iterations: count(block.max_iterations, defaults.max_iterations),
        initial_bath: None,
    };
    if !(settings.beta.is_finite() && settings.beta > 0.0) {
        return Err(invalid("model.dmft.beta", "β must be positive and finite"));
    }
    let ceiling = if reported {
        MAX_REPORTED_FREQUENCIES
    } else {
        dmft::MAX_FREQUENCIES
    };
    if settings.frequencies == 0 || settings.frequencies > ceiling {
        return Err(invalid(
            "model.dmft.frequencies",
            if reported {
                format!(
                    "between 1 and {ceiling}: every frequency is reported, so the count is bounded rather than truncated"
                )
            } else {
                format!("between 1 and {ceiling}, the impurity solver's ceiling")
            },
        ));
    }
    if settings.bath_sites == 0 || settings.bath_sites > dmft::MAX_BATH_SITES {
        return Err(QError::Unsupported {
            what: format!("{} bath sites (model.dmft.bath_sites)", settings.bath_sites),
            hint: Some(format!(
                "the exact-diagonalisation impurity solver takes 1 to {} bath sites",
                dmft::MAX_BATH_SITES
            )),
        });
    }
    if settings.fit_frequencies < settings.bath_sites
        || settings.fit_frequencies > settings.frequencies
    {
        return Err(invalid(
            "model.dmft.fit_frequencies",
            "at least the number of bath sites and at most the number of frequencies",
        ));
    }
    if !(settings.mixing > 0.0 && settings.mixing <= 1.0) {
        return Err(invalid(
            "model.dmft.mixing",
            "the weight must lie in (0, 1]",
        ));
    }
    if !(settings.tolerance.is_finite() && settings.tolerance > 0.0) {
        return Err(invalid(
            "model.dmft.tolerance",
            "must be positive and finite",
        ));
    }
    if settings.max_iterations == 0 {
        return Err(invalid("model.dmft.max_iterations", "at least one"));
    }
    Ok(settings)
}

fn dmrg_options(given: Option<&ModelDmrgSpec>, seed: u64) -> Result<dmrg::Options> {
    let block = given.cloned().unwrap_or_default();
    let options = dmrg::Options {
        max_bond: block
            .max_bond
            .map_or(dmrg::DEFAULT_MAX_BOND, |b| b as usize),
        cutoff: block.cutoff.unwrap_or(0.0),
        max_sweeps: block
            .max_sweeps
            .map_or(dmrg::DEFAULT_MAX_SWEEPS, |s| s as usize),
        energy_tolerance: block
            .energy_tolerance
            .unwrap_or(dmrg::DEFAULT_ENERGY_TOLERANCE),
        ordering: None,
        seed: Some(seed),
    };
    if options.max_bond == 0 || options.max_bond > dmrg::MAX_BOND {
        return Err(invalid(
            "model.dmrg.max_bond",
            format!("between 1 and {}", dmrg::MAX_BOND),
        ));
    }
    if !(0.0..1.0).contains(&options.cutoff) {
        return Err(invalid("model.dmrg.cutoff", "a fraction in [0, 1)"));
    }
    if options.max_sweeps == 0 {
        return Err(invalid("model.dmrg.max_sweeps", "at least one sweep"));
    }
    if !(options.energy_tolerance.is_finite() && options.energy_tolerance > 0.0) {
        return Err(invalid(
            "model.dmrg.energy_tolerance",
            "a positive finite tolerance",
        ));
    }
    Ok(options)
}

fn crossover_controls(model: &ModelSpec, seed: u64) -> Result<CrossoverControls> {
    let kind = Kind::Crossover;
    for (member, present) in [
        ("tight_binding", model.tight_binding.is_some()),
        ("tight_binding_file", model.tight_binding_file.is_some()),
        ("mesh", model.mesh.is_some()),
    ] {
        if present {
            return Err(misplaced(member, kind));
        }
    }
    for (member, present) in [
        (
            "temperature",
            model.dmft.as_ref().is_some_and(|d| d.temperature.is_some()),
        ),
        (
            "solver",
            model.dmft.as_ref().is_some_and(|d| d.solver.is_some()),
        ),
    ] {
        if present {
            return Err(invalid(
                &format!("model.dmft.{member}"),
                "a crossover's DMFT row is the zero-temperature loop of qemicore_wannier::crossover with its classical impurity solver; the member would be accepted and discarded. Use task.prop = \"dmft\" for a finite temperature or the quantum impurity solver",
            ));
        }
    }
    if model.dmft.as_ref().is_some_and(|d| d.mu.is_some()) {
        return Err(invalid(
            "model.dmft.mu",
            "a crossover runs its DMFT row at μ = U/2, half filling of the cluster's particle–hole symmetric density of states; a μ would be accepted and discarded",
        ));
    }
    match model.filling.as_deref() {
        None | Some("half") => {}
        Some(other) => {
            return Err(QError::Unsupported {
                what: format!("a crossover at filling {other:?} (model.filling)"),
                hint: Some(
                    "the comparison is made at half filling, where μ = U/2 and AFQMC is free of a sign problem on a bipartite cluster; give \"half\"".into(),
                ),
            });
        }
    }
    if model.u < 0.0 {
        return Err(invalid(
            "model.u",
            "a crossover needs U ≥ 0: the AFQMC spin decomposition is for a repulsive interaction",
        ));
    }
    let cluster = cluster_of(model)?;
    Filling::half(cluster.sites).map_err(|_| {
        invalid(
            "model.lx",
            format!(
                "half filling with N↑ = N↓ needs an even number of sites; the cluster has {}",
                cluster.sites
            ),
        )
    })?;
    if cluster.sublattice().is_none() {
        return Err(QError::Unsupported {
            what: "a crossover on a cluster that is not bipartite (an odd periodic direction)"
                .into(),
            hint: Some(
                "half filling is fixed at μ = U/2 and the sign-free AFQMC argument needs a bipartite cluster; use an even periodic length or an open boundary".into(),
            ),
        });
    }
    let mut dmft = dmft_settings(model.dmft.as_ref(), model.u, false)?;
    // Replaced by `crossover::run` with the cluster's `U` and `U/2`.
    dmft.mu = 0.0;
    Ok(CrossoverControls {
        cluster,
        settings: crossover::Settings {
            afqmc: afqmc_settings(model.afqmc.as_ref(), seed)?,
            dmft,
        },
        dmrg: dmrg_options(model.dmrg.as_ref(), seed)?,
    })
}

/// The nearest-neighbour band of the infinite chain (`dimensions = 1`) or
/// square lattice (`2`) as a one-orbital tight-binding model: unit lattice
/// vectors, `H(±a_i) = −t`, no on-site term.
pub(crate) fn nearest_neighbour(t: f64, dimensions: usize) -> TightBinding {
    let mut vectors = vec![[0, 0, 0]];
    for axis in 0..dimensions {
        for sign in [1, -1] {
            let mut r = [0; 3];
            r[axis] = sign;
            vectors.push(r);
        }
    }
    let hoppings = vectors
        .iter()
        .map(|r| {
            if *r == [0, 0, 0] {
                vec![[0.0, 0.0]]
            } else {
                vec![[-t, 0.0]]
            }
        })
        .collect();
    TightBinding {
        schema: interpolate::SCHEMA.into(),
        lattice: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        mesh: [1, 1, 1],
        wannier: 1,
        degeneracy: vec![1; vectors.len()],
        vectors,
        hoppings,
        centres: vec![[0.0; 3]],
        spreads: vec![0.0],
        decay: Vec::new(),
        hermiticity: 0.0,
    }
}

#[allow(clippy::too_many_lines)] // The door in order: misplaced members, the band's two sources, the mesh.
fn dmft_controls(model: &ModelSpec) -> Result<DmftControls> {
    let kind = Kind::Dmft;
    for (member, present) in [
        ("lx", model.lx.is_some()),
        ("ly", model.ly.is_some()),
        ("boundary", model.boundary.is_some()),
        ("filling", model.filling.is_some()),
        ("afqmc", model.afqmc.is_some()),
        ("dmrg", model.dmrg.is_some()),
    ] {
        if present {
            return Err(misplaced(member, kind));
        }
    }
    if model.tight_binding_file.is_some() {
        return Err(invalid(
            "model.tight_binding_file",
            "the path was not read: the job file's reader replaces it by model.tight_binding, and a document that reaches the engine with the path still in it is refused rather than read from wherever the engine runs",
        ));
    }
    let (source, tight, mesh) = match (&model.tight_binding, model.lattice.as_deref()) {
        (Some(_), Some(_)) => {
            return Err(invalid(
                "model.lattice",
                "a DMFT job takes its band from a tight-binding model or from a lattice and t, not both",
            ));
        }
        (None, None) => {
            return Err(invalid(
                "model",
                "task.prop = \"dmft\" needs a band: model.tight_binding (or tight_binding_file), or model.lattice with t and mesh",
            ));
        }
        (Some(document), None) => {
            if model.t.is_some() {
                return Err(misplaced("t", kind));
            }
            let tight: TightBinding = serde_json::from_value(document.clone()).map_err(|e| {
                invalid(
                    "model.tight_binding",
                    format!("not a qemicore.tight-binding/1 document: {e}"),
                )
            })?;
            tight
                .validate()
                .map_err(|e| invalid("model.tight_binding", e.to_string()))?;
            if tight.wannier != 1 {
                return Err(QError::Unsupported {
                    what: format!(
                        "DMFT on a {}-orbital tight-binding model (model.tight_binding)",
                        tight.wannier
                    ),
                    hint: Some(
                        "only single-site, single-orbital DMFT is implemented; downfold one band"
                            .into(),
                    ),
                });
            }
            let own = tight.mesh.map(|m| u32::try_from(m).unwrap_or(u32::MAX));
            let mesh = model.mesh.unwrap_or(own);
            ("tight_binding", tight, mesh)
        }
        (None, Some(lattice)) => {
            let t = hopping(model)?;
            let mesh = model.mesh.ok_or_else(|| {
                invalid(
                    "model.mesh",
                    "a band from a lattice is sampled on a k mesh, which has no default",
                )
            })?;
            let (source, dimensions) = match lattice {
                "chain" => ("chain", 1),
                "rectangle" => ("rectangle", 2),
                other => {
                    return Err(invalid(
                        "model.lattice",
                        format!("{other:?} is not a lattice; give \"chain\" or \"rectangle\""),
                    ));
                }
            };
            if mesh[dimensions..].iter().any(|&m| m != 1) {
                return Err(invalid(
                    "model.mesh",
                    format!(
                        "the {source} band varies along {dimensions} direction(s); a mesh with more than one point along another repeats every level and would be accepted for nothing"
                    ),
                ));
            }
            (source, nearest_neighbour(t, dimensions), mesh)
        }
    };
    let points = mesh
        .iter()
        .try_fold(1_usize, |p, &m| p.checked_mul(m as usize))
        .unwrap_or(usize::MAX);
    if points == 0 {
        return Err(invalid(
            "model.mesh",
            "every mesh dimension must be positive",
        ));
    }
    if points > dmft::MAX_LEVELS {
        return Err(QError::Unsupported {
            what: format!("a DMFT band sampled on {points} k points (model.mesh)"),
            hint: Some(format!("at most {} points", dmft::MAX_LEVELS)),
        });
    }
    let mu = model.dmft.as_ref().and_then(|d| d.mu);
    if mu.is_some_and(|m| !m.is_finite()) {
        return Err(invalid("model.dmft.mu", "μ must be finite"));
    }
    let temperature = thermal(model, source)?;
    let mut settings = dmft_settings(model.dmft.as_ref(), model.u, true)?;
    if let Some(t) = temperature {
        settings.beta = t.beta;
    }
    let verdict = crate::solver_choice::verdict(
        model.dmft.as_ref().and_then(|d| d.solver.as_deref()),
        "model.dmft.solver",
    )?;
    Ok(DmftControls {
        source,
        model: tight,
        mesh,
        u: model.u,
        mu,
        settings,
        temperature,
        verdict,
    })
}

/// The physical temperature of a DMFT job, checked: one of kelvin and
/// `β`, kelvin only for a model in Hartree, and never beside the fictitious
/// `model.dmft.beta`.
fn thermal(model: &ModelSpec, source: &str) -> Result<Option<Thermal>> {
    let Some(block) = model.dmft.as_ref() else {
        return Ok(None);
    };
    let Some(given) = block.temperature else {
        return Ok(None);
    };
    if block.beta.is_some() {
        return Err(invalid(
            "model.dmft.beta",
            "a finite-temperature loop's grid is that of the physical temperature model.dmft.temperature; a fictitious β beside it would be accepted and discarded. Drop model.dmft.beta, or give the temperature as temperature.beta",
        ));
    }
    let positive = |x: f64| x.is_finite() && x > 0.0;
    match (given.kelvin, given.beta) {
        (Some(_), Some(_)) | (None, None) => Err(invalid(
            "model.dmft.temperature",
            "give exactly one of kelvin (a model in Hartree) and beta (inverse model units)",
        )),
        (Some(kelvin), None) => {
            if source != "tight_binding" {
                return Err(invalid(
                    "model.dmft.temperature.kelvin",
                    format!(
                        "the {source} band's energies are in the unit of t, which has no temperature in kelvin; give temperature.beta in 1/t"
                    ),
                ));
            }
            if !positive(kelvin) {
                return Err(invalid(
                    "model.dmft.temperature.kelvin",
                    "the temperature must be positive and finite",
                ));
            }
            Ok(Some(Thermal {
                beta: 1.0 / (BOLTZMANN_HARTREE_PER_KELVIN * kelvin),
                kelvin: Some(kelvin),
            }))
        }
        (None, Some(beta)) => {
            if !positive(beta) {
                return Err(invalid(
                    "model.dmft.temperature.beta",
                    "β must be positive and finite",
                ));
            }
            Ok(Some(Thermal { beta, kelvin: None }))
        }
    }
}

/// The canonical document: the job as given, provenance cleared.
///
/// # Errors
/// As [`validate_request`].
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    if requested(spec).is_none() {
        return Err(QError::Internal {
            location: "lattice_model::canonical".into(),
            message: "a job that names no model property was routed to the model path".into(),
        });
    }
    validate_request(spec)?;
    let mut canonical = spec.clone();
    canonical.task.intent = None;
    canonical.task.experiment = None;
    Ok(canonical)
}

fn unit(controls: &Controls) -> &'static str {
    match controls {
        Controls::Dmft(c) if c.source == "tight_binding" => "hartree",
        _ => "t",
    }
}

/// Krylov storage of one Lanczos run in a space of `dimension` states, with
/// `held` eigenvectors besides, as `qemicore_wannier` admits it.
fn krylov_bytes(dimension: u128, held: u128) -> u64 {
    let steps = dimension.min(600);
    u64::try_from(
        (steps + 3 + held)
            .saturating_mul(dimension)
            .saturating_mul(8),
    )
    .unwrap_or(u64::MAX)
}

/// Bytes a model job is admitted for: the largest of its solvers' admitted
/// workspaces, which run one after another.
fn required_bytes(controls: &Controls) -> Result<u64> {
    match controls {
        Controls::Crossover(c) => {
            let n = c.cluster.sites;
            let filling = Filling::half(n)?;
            let dimension = ed::dimension(n, filling);
            let exact = if dimension <= ed::MAX_DIMENSION as u128 {
                krylov_bytes(dimension, ed::MAX_DEGENERACY as u128)
            } else {
                0
            };
            let per_walker = 2
                * (n * (filling.up + filling.down)
                    + filling.up * filling.up
                    + filling.down * filling.down);
            let walkers = (c.settings.afqmc.walkers as u64)
                .saturating_mul(per_walker as u64)
                .saturating_mul(16);
            let lattice = (n as u64).saturating_mul(n as u64).saturating_mul(16);
            let mean =
                qemicore_wannier::active_ed::workspace_bytes(c.settings.dmft.bath_sites + 1, None)?
                    .saturating_add(lattice);
            let renormalised = if (2..=dmrg::MAX_ORBITALS).contains(&n) {
                // An operator bond of at most 4n + 2: a hopping string crossing
                // a cut has its left half among the 4k operators c†, c of the
                // k sites to the left, plus the two identity channels.
                dmrg::workspace_bytes(n, c.dmrg.max_bond, 4 * n + 2)?
                    .saturating_add((n as u64).pow(4).saturating_mul(8))
            } else {
                0
            };
            Ok(exact.max(walkers).max(mean).max(renormalised))
        }
        Controls::Dmft(c) => {
            let points: u64 = c.mesh.iter().map(|&m| u64::from(m)).product();
            let grids = (c.settings.frequencies as u64).saturating_mul(16 * 6);
            Ok(points
                .saturating_mul(16)
                .saturating_add(grids)
                .saturating_add(qemicore_wannier::active_ed::workspace_bytes(
                    c.settings.bath_sites + 1,
                    None,
                )?))
        }
    }
}

fn info(controls: &Controls) -> PlanInfo {
    match controls {
        Controls::Crossover(c) => PlanInfo {
            level: format!(
                "crossover/{}-site Hubbard cluster: ED, AFQMC, DMFT, DMRG",
                c.cluster.sites
            ),
            rationale: "pinned: every classical solver run on one half-filled cluster and reported side by side with the error each states; no accuracy contract chooses among them".into(),
            contract: None,
        },
        Controls::Dmft(c) if c.temperature.is_some() => PlanInfo {
            level: format!(
                "finite-temperature DMFT (β = {}) with {} bath sites on the {} band",
                c.settings.beta,
                c.settings.bath_sites,
                c.source.replace('_', "-")
            ),
            rationale: "pinned: single-site DMFT at the stated μ, physical β, bath and mesh through qemicore_embed::dmft::run_thermal, the impurity solved by a thermal Lehmann sum; the local self-energy is an approximation whose error is not estimated, and the loop's own terms are in model.dmft.errors".into(),
            contract: None,
        },
        Controls::Dmft(c) => PlanInfo {
            level: format!(
                "DMFT/ED impurity with {} bath sites on the {} band",
                c.settings.bath_sites,
                c.source.replace('_', "-")
            ),
            rationale: "pinned: single-site DMFT at the stated μ, β, bath and mesh; the local self-energy is an approximation whose error is not estimated; the discretised bath's is in the energy uncertainty the loop reports (model.dmft.energy_uncertainty)".into(),
            contract: None,
        },
    }
}

const COST: &str = "no timing model covers a model job. A crossover runs exact diagonalisation (Lanczos in a sector of C(N, N/2)² states), AFQMC (walkers × steps propagations of N × N/2 determinants), single-site DMFT (iterations × an impurity of bath + 1 orbitals) and DMRG (sweeps × N two-site updates at the bond dimension) one after another; a DMFT job samples the band on the mesh once and solves the impurity once per iteration. The memory above is the largest admitted workspace";

/// Plan a model job: the canonical document, the solvers it would run, and
/// the largest workspace they admit.
///
/// # Errors
/// As [`validate_request`], plus cancellation.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    ctx.check_cancelled()?;
    let canonical = canonical(spec)?;
    let kind = requested(&canonical).ok_or_else(|| QError::Internal {
        location: "lattice_model::plan".into(),
        message: "the canonical document names no model property".into(),
    })?;
    let controls = controls(&canonical, kind)?;
    let required = required_bytes(&controls)?;
    let ceiling = ctx.memory().limit();
    Ok(PlanDocument {
        ecp: None,
        x2c: None,
        schema: PLAN_SCHEMA.into(),
        run_id: canonical.content_hash()?.short(),
        formula: String::new(),
        plan: info(&controls),
        basis: BasisNeed {
            name: "none".into(),
            functions: 0,
            auxiliary_functions: None,
        },
        memory: MemoryNeed {
            fock: "not_applicable/model".into(),
            dense_bytes: 0,
            fitted_bytes: None,
            required_bytes: required,
            ceiling_bytes: ceiling,
            fits: required <= ceiling,
            dense_fits: true,
        },
        cost: CostEstimate::NotYet {
            not_yet: COST.into(),
        },
        spec: canonical,
        calibration: Vec::new(),
    })
}

fn counter(name: &str, value: u64) -> ModelCounter {
    ModelCounter {
        name: name.into(),
        value,
    }
}

fn method_name(method: Method) -> &'static str {
    match method {
        Method::ExactDiagonalisation => "exact_diagonalisation",
        Method::Afqmc => "afqmc",
        Method::Dmft => "dmft",
        Method::Dmrg => "dmrg",
    }
}

fn error_kind(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::Residual => "residual",
        ErrorKind::Statistical => "statistical",
        ErrorKind::None => "none",
    }
}

fn double_kind(kind: DoubleKind) -> &'static str {
    match kind {
        DoubleKind::Exact => "exact",
        DoubleKind::Mixed => "mixed",
        DoubleKind::Local => "local",
    }
}

fn warning(code: &str, message: String) -> Warning {
    Warning {
        code: code.into(),
        severity: Severity::Warning,
        stage: "lattice_model".into(),
        message,
    }
}

/// The cluster as an active-space system for the DMRG: `h = K`, `(ii|ii) = U`.
///
/// # Errors
/// [`QError::InvalidInput`] for an odd number of sites.
pub(crate) fn hubbard_system(cluster: &Cluster) -> Result<System> {
    let n = cluster.sites;
    let filling = Filling::half(n)?;
    let one_body = Matrix::from_col_major(n, n, cluster.hopping_matrix())?;
    let mut two_body = vec![0.0; n * n * n * n];
    for i in 0..n {
        two_body[((i * n + i) * n + i) * n + i] = cluster.u;
    }
    Ok(System {
        one_body,
        two_body,
        core_energy: 0.0,
        alpha: filling.up,
        beta: filling.down,
    })
}

#[allow(clippy::cast_precision_loss)] // A site count.
fn dmrg_row(ctx: &Ctx, cluster: &Cluster, options: &dmrg::Options) -> Result<(ModelRow, bool)> {
    let system = hubbard_system(cluster)?;
    let outcome = dmrg::run(ctx, &system, options)?;
    let entropies = entropy::run(ctx, &outcome.mps)?;
    let sites = cluster.sites as f64;
    let double = entropies.occupations.iter().fold(0.0, |sum, w| sum + w[3]) / sites;
    let last = outcome.sweeps.last().copied();
    let mut notes = vec![
        "⟨ψ|H|ψ⟩ of the returned matrix-product state: an upper bound on the sector's ground energy to rounding, whatever was truncated; its distance from it is not estimated".to_string(),
        format!(
            "{} sweeps at most bond {} (largest kept {}), largest discarded weight of the last sweep {:.1e}",
            outcome.sweeps.len(),
            options.max_bond,
            outcome.mps.max_bond(),
            last.map_or(0.0, |s| s.discarded_weight)
        ),
    ];
    if !outcome.converged {
        notes.push(format!(
            "NOT CONVERGED: the sweep energy did not settle to {:.1e} within {} sweeps",
            options.energy_tolerance, options.max_sweeps
        ));
    }
    let row = ModelRow {
        method: method_name(Method::Dmrg).into(),
        energy_per_site: outcome.energy / sites,
        energy_error: None,
        energy_error_kind: "variational_upper_bound".into(),
        double_occupancy: double,
        double_occupancy_error: None,
        double_occupancy_kind: "variational_state".into(),
        cost: vec![
            counter("sweeps", outcome.sweeps.len() as u64),
            counter("max_bond", outcome.mps.max_bond() as u64),
            counter("operator_bond", outcome.operator_bond as u64),
        ],
        notes,
    };
    Ok((row, outcome.converged))
}

/// The rows as a plain-text table, in the layout of
/// `qemicore_wannier::crossover::Crossover::table`.
fn table(block: &ModelCrossover) -> String {
    use std::fmt::Write as _;
    let mut out = format!(
        "{} sites, U = {}, ({}, {}) electrons\n{:<22} {:>12} {:>11} {:<23} {:>9} {:>9} {:<17}\n",
        block.sites,
        block.u,
        block.up,
        block.down,
        "method",
        "E/site",
        "± error",
        "kind",
        "D",
        "± error",
        "D kind"
    );
    let err = |e: Option<f64>| e.map_or_else(|| "—".to_string(), |v| format!("{v:.2e}"));
    for row in &block.rows {
        let _ = writeln!(
            out,
            "{:<22} {:>12.6} {:>11} {:<23} {:>9.5} {:>9} {:<17}",
            row.method,
            row.energy_per_site,
            err(row.energy_error),
            row.energy_error_kind,
            row.double_occupancy,
            err(row.double_occupancy_error),
            row.double_occupancy_kind,
        );
        let costs: Vec<String> = row
            .cost
            .iter()
            .map(|c| format!("{}={}", c.name, c.value))
            .collect();
        let _ = writeln!(out, "    cost: {}", costs.join(", "));
        for note in &row.notes {
            let _ = writeln!(out, "    note: {note}");
        }
    }
    for o in &block.omitted {
        let _ = writeln!(out, "{} omitted: {}", o.method, o.reason);
    }
    out
}

fn crossover_block(ctx: &Ctx, c: &CrossoverControls) -> Result<(ModelCrossover, Vec<Warning>)> {
    let comparison = crossover::run(ctx, &c.cluster, &c.settings)?;
    let mut warnings = Vec::new();
    let mut rows: Vec<ModelRow> = Vec::with_capacity(comparison.rows.len() + 1);
    for row in &comparison.rows {
        match row.method {
            Method::Afqmc => {
                if row
                    .cost
                    .iter()
                    .any(|k| k.name == "constraint_events" && k.value > 0)
                {
                    warnings.push(warning(
                        AFQMC_CONSTRAINED_WARNING,
                        "the AFQMC constraint acted: the energy carries a constrained-path bias that is not estimated".into(),
                    ));
                }
                if row
                    .notes
                    .iter()
                    .any(|n| n.starts_with("no reblocking plateau"))
                {
                    warnings.push(warning(
                        AFQMC_PLATEAU_WARNING,
                        "the AFQMC reblocking found no plateau: the statistical error bar may be underestimated; lengthen model.afqmc.measurement_steps".into(),
                    ));
                }
            }
            Method::Dmft if row.notes.iter().any(|n| n.starts_with("NOT CONVERGED")) => {
                warnings.push(warning(
                    DMFT_WARNING,
                    "the DMFT row reached model.dmft.max_iterations without meeting its tolerance; it is the last iteration's".into(),
                ));
            }
            _ => {}
        }
        rows.push(ModelRow {
            method: method_name(row.method).into(),
            energy_per_site: row.energy_per_site,
            energy_error: row.energy_error,
            energy_error_kind: error_kind(row.energy_error_kind).into(),
            double_occupancy: row.double_occupancy,
            double_occupancy_error: row.double_occupancy_error,
            double_occupancy_kind: double_kind(row.double_occupancy_kind).into(),
            cost: row.cost.iter().map(|k| counter(&k.name, k.value)).collect(),
            notes: row.notes.clone(),
        });
    }
    // The crossover lists DMRG as omitted for a caller above both crates:
    // that is this module, which runs it or says why not.
    let mut omitted: Vec<ModelOmission> = comparison
        .omitted
        .iter()
        .filter(|o| o.method != Method::Dmrg)
        .map(|o| ModelOmission {
            method: method_name(o.method).into(),
            reason: o.reason.clone(),
        })
        .collect();
    let n = c.cluster.sites;
    if n <= dmrg::MAX_ORBITALS {
        let (row, converged) = dmrg_row(&ctx.child("dmrg"), &c.cluster, &c.dmrg)?;
        if !converged {
            warnings.push(warning(
                DMRG_WARNING,
                format!(
                    "the DMRG sweep energy did not settle within {} sweeps; the row is still a variational upper bound, of a state that may be far from the ground state — compare bond dimensions",
                    c.dmrg.max_sweeps
                ),
            ));
        }
        rows.push(row);
    } else {
        omitted.push(ModelOmission {
            method: method_name(Method::Dmrg).into(),
            reason: format!(
                "the cluster has {n} sites, above the native DMRG's ceiling of {} orbitals",
                dmrg::MAX_ORBITALS
            ),
        });
    }
    let mut block = ModelCrossover {
        sites: n,
        bonds: c.cluster.bonds.len(),
        u: c.cluster.u,
        up: comparison.filling.up,
        down: comparison.filling.down,
        rows,
        omitted,
        table: String::new(),
    };
    block.table = table(&block);
    Ok((block, warnings))
}

fn dmft_block(ctx: &Ctx, c: &DmftControls) -> Result<(ModelDmft, Vec<Warning>)> {
    let mesh = c.mesh.map(|m| m as usize);
    let lattice = dmft::Lattice::from_tight_binding(ctx, &c.model, mesh)?;
    if let Some(temperature) = c.temperature {
        return thermal_block(ctx, c, &lattice, temperature);
    }
    let (mean, variance) = lattice.moments();
    let levels = match &lattice {
        dmft::Lattice::Discrete { energies, .. } => energies.len(),
        dmft::Lattice::Bethe { .. } => 0,
    };
    let settings = dmft::Settings {
        mu: c.mu.unwrap_or(mean + 0.5 * c.u),
        ..c.settings.clone()
    };
    // The impurity through the solver registry, selected once on the loop's
    // first impurity; the classical default changes no bit of `dmft::run`.
    let classical = qemicore_wannier::active_ed::ExactDiagonalisation::default();
    let selected = crate::solver_choice::Selected::with_verdict(&classical, c.verdict.clone())?;
    let solution = dmft::run_with(&ctx.child("dmft"), &lattice, &settings, &selected)?;
    let mut warnings = Vec::new();
    if !solution.converged {
        warnings.push(warning(
            DMFT_WARNING,
            format!(
                "the DMFT loop reached model.dmft.max_iterations ({}) without meeting its tolerance {:.1e}; the reported functions are the last iteration's",
                settings.max_iterations, settings.tolerance
            ),
        ));
    }
    let block = ModelDmft {
        lattice: c.source.into(),
        mesh: c.mesh,
        levels,
        mean_level: mean,
        variance,
        u: settings.u,
        mu: settings.mu,
        beta: settings.beta,
        bath_sites: settings.bath_sites,
        fit_frequencies: settings.fit_frequencies,
        mixing: settings.mixing,
        tolerance: settings.tolerance,
        max_iterations: settings.max_iterations,
        converged: solution.converged,
        changes: solution.history.iter().skip(1).copied().collect(),
        matsubara: solution.frequencies.clone(),
        impurity_green: solution.impurity_green.clone(),
        local_green: solution.local_green.clone(),
        self_energy: solution.self_energy.clone(),
        quasiparticle_weight: solution.quasiparticle_weight,
        double_occupancy: solution.double_occupancy,
        occupation: solution.occupation,
        kinetic_energy: solution.kinetic_energy,
        energy_per_site: solution.energy_per_site,
        bath_mismatch: solution.bath_mismatch,
        fit_residual: solution.fit_residual,
        bath_energies: solution.bath.energies.clone(),
        bath_couplings: solution.bath.couplings.clone(),
        degeneracy: solution.degeneracy,
        cost: vec![
            counter("iterations", solution.cost.iterations),
            counter("impurity_solves", solution.cost.impurity_solves),
            counter("largest_dimension", solution.cost.largest_dimension),
            counter("matvecs", solution.cost.matvecs),
            counter("lanczos_runs", solution.cost.lanczos_runs),
            counter("fit_iterations", solution.cost.fit_iterations),
        ],
        bath_changes: solution.bath_history.iter().skip(1).copied().collect(),
        energy_changes: solution.energy_history.iter().skip(1).copied().collect(),
        lattice_kinetic_energy: Some(solution.lattice_kinetic_energy),
        energy_uncertainty: Some(solution.energy_uncertainty),
        solver: selected.summary(),
        temperature: None,
        errors: Vec::new(),
    };
    Ok((block, warnings))
}

/// One error term of the embed crate as the result writes it.
pub(crate) fn solver_term(term: &qemicore_embed::lattice::ErrorTerm) -> SolverErrorTerm {
    SolverErrorTerm {
        name: term.name.into(),
        value: term.value,
        unit: term.unit.into(),
        basis: match term.basis {
            qemicore_embed::lattice::Basis::Measured => "measured",
            qemicore_embed::lattice::Basis::Bound => "bound",
            qemicore_embed::lattice::Basis::Heuristic => "heuristic",
        }
        .into(),
        detail: term.detail.clone(),
    }
}

fn pair(z: &qemicore_ops::Complex) -> [f64; 2] {
    [z.re, z.im]
}

/// The finite-temperature loop: the same sampled band as a level list of
/// `qemicore_embed::dmft`, run by `run_thermal` at the physical `β`, the
/// impurity selected from the registry on the first (heated) problem.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "counts of iterations and fit steps are far below 2^53; one line per member of the block"
)]
fn thermal_block(
    ctx: &Ctx,
    c: &DmftControls,
    lattice: &dmft::Lattice,
    temperature: Thermal,
) -> Result<(ModelDmft, Vec<Warning>)> {
    let (mean, variance) = lattice.moments();
    let energies = match lattice {
        dmft::Lattice::Discrete { energies, .. } => energies.clone(),
        dmft::Lattice::Bethe { .. } => {
            return Err(QError::Internal {
                location: "lattice_model::thermal_block".into(),
                message: "a model job's band is always a sampled level list".into(),
            });
        }
    };
    let mu = c.mu.unwrap_or(mean + 0.5 * c.u);
    let problem = qemicore_embed::dmft::Problem {
        lattice: qemicore_embed::dmft::LatticeGreen::Levels {
            energies: energies.clone(),
        },
        local_level: mean,
        interaction: c.u,
        chemical_potential: mu,
        inherited: Vec::new(),
    };
    let defaults = qemicore_embed::dmft::Settings::default();
    let settings = qemicore_embed::dmft::Settings {
        bath_orbitals: c.settings.bath_sites,
        grid: qemicore_wannier::solver::Matsubara {
            beta: temperature.beta,
            count: c.settings.frequencies,
        },
        fit_frequencies: c.settings.fit_frequencies,
        mixing: c.settings.mixing,
        convergence: c.settings.tolerance,
        max_iterations: u32::try_from(c.settings.max_iterations).unwrap_or(u32::MAX),
        ..defaults
    };
    let classical = qemicore_wannier::active_ed::ExactDiagonalisation::default();
    let selected = crate::solver_choice::Selected::with_verdict(&classical, c.verdict.clone())?;
    let solution =
        qemicore_embed::dmft::run_thermal(&ctx.child("dmft"), &problem, settings, &selected)?;
    let mut warnings = Vec::new();
    if !solution.converged {
        warnings.push(warning(
            DMFT_WARNING,
            format!(
                "the finite-temperature DMFT loop reached model.dmft.max_iterations ({}) without the self-energy settling to {:.1e}; the reported functions are the last iteration's",
                settings.max_iterations, settings.convergence
            ),
        ));
    }
    let impurity_green: Vec<[f64; 2]> = solution.green_impurity.iter().map(pair).collect();
    let local_green: Vec<[f64; 2]> = solution.green_local.iter().map(pair).collect();
    let bath_mismatch = solution
        .green_impurity
        .iter()
        .zip(&solution.green_local)
        .fold(0.0_f64, |m, (a, b)| m.max((*a - *b).abs()));
    let iterations = solution.history.len() as u64;
    let block = ModelDmft {
        lattice: c.source.into(),
        mesh: c.mesh,
        levels: energies.len(),
        mean_level: mean,
        variance,
        u: c.u,
        mu,
        beta: temperature.beta,
        bath_sites: settings.bath_orbitals,
        fit_frequencies: settings.fit_frequencies,
        mixing: settings.mixing,
        tolerance: settings.convergence,
        max_iterations: settings.max_iterations as usize,
        converged: solution.converged,
        changes: solution.history.iter().skip(1).map(|i| i.change).collect(),
        matsubara: solution.frequencies.clone(),
        impurity_green,
        local_green,
        self_energy: solution.self_energy.iter().map(pair).collect(),
        quasiparticle_weight: solution.quasiparticle_weight,
        double_occupancy: solution.double_occupancy,
        occupation: solution.filling,
        kinetic_energy: solution.kinetic_energy,
        // With the on-site level's term `mean · filling`, as the
        // zero-temperature block has it.
        energy_per_site: solution.energy_per_site,
        bath_mismatch,
        fit_residual: solution.bath.residual,
        bath_energies: solution.bath.levels.clone(),
        bath_couplings: solution.bath.couplings.clone(),
        degeneracy: solution.solution.degeneracy,
        cost: vec![
            counter("iterations", iterations),
            counter("impurity_solves", iterations),
            counter("fit_iterations", u64::from(solution.bath.steps)),
        ],
        bath_changes: Vec::new(),
        energy_changes: Vec::new(),
        lattice_kinetic_energy: None,
        energy_uncertainty: None,
        solver: selected.summary(),
        temperature: Some(ModelDmftTemperature {
            beta: temperature.beta,
            temperature: 1.0 / temperature.beta,
            kelvin: temperature.kelvin,
            library: "qemicore_embed::dmft::run_thermal".into(),
        }),
        errors: solution
            .errors
            .iter()
            .chain(&solution.inherited)
            .map(solver_term)
            .collect(),
    };
    Ok((block, warnings))
}

/// Run a model job.
///
/// # Errors
/// As [`validate_request`]; cancellation and a memory refusal. A solver's
/// own failure is a failed result carrying it.
pub(crate) fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<CalcResult> {
    ctx.check_cancelled()?;
    let canonical = canonical(spec)?;
    let kind = requested(&canonical).ok_or_else(|| QError::Internal {
        location: "lattice_model::execute".into(),
        message: "the canonical document names no model property".into(),
    })?;
    let controls = controls(&canonical, kind)?;
    ctx.memory().check(required_bytes(&controls)?)?;
    let id = canonical.content_hash()?.short();
    let started = Instant::now();
    let mut result = CalcResult::failed(
        crate::run_info(ctx, &id, 0.0),
        String::new(),
        QError::Internal {
            location: "lattice_model::execute".into(),
            message: "the model was not solved".into(),
        },
    );
    result.run.engine = ENGINE.into();
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    result.plan = info(&controls);
    let solved = match &controls {
        Controls::Crossover(c) => crossover_block(ctx, c).map(|(block, warnings)| {
            (
                ModelResult {
                    property: kind.label().into(),
                    unit: unit(&controls).into(),
                    crossover: Some(block),
                    dmft: None,
                },
                warnings,
            )
        }),
        Controls::Dmft(c) => dmft_block(ctx, c).map(|(block, warnings)| {
            (
                ModelResult {
                    property: kind.label().into(),
                    unit: unit(&controls).into(),
                    crossover: None,
                    dmft: Some(block),
                },
                warnings,
            )
        }),
    };
    match solved {
        Ok((block, warnings)) => {
            result.model = Some(block);
            result.unc.omitted = vec![ENERGY_OMISSION.into()];
            result.warnings = warnings;
            result.status = if result.warnings.is_empty() {
                Status::Ok
            } else {
                Status::Warn
            };
            result.error = None;
        }
        Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
            return Err(error);
        }
        Err(error) => result.error = Some(error),
    }
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    result.remediation = crate::remediation::suggest(&result, spec);
    Ok(result)
}

/// Whether a stored result is one this build's model path produced for the
/// property the job asks for.
pub(crate) fn cache_is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    match (requested(spec), result.model.as_ref()) {
        (Some(kind), Some(block)) => block.property == kind.label(),
        _ => false,
    }
}

/// What the capability document says of model jobs: every list and ceiling
/// read from the constants the door and the solvers enforce.
pub(crate) fn capabilities() -> Value {
    let afqmc = afqmc::Settings::default();
    let dmft = dmft::Settings::new(0.0, 0.0);
    json!({
        "properties": PROPERTIES,
        "engine": ENGINE,
        "request": "task.prop = \"crossover\" or \"dmft\" with the top-level model block; mol.geom empty, no method, engine or cell",
        "reads": READS,
        "units": "energies in the unit of t for a lattice given by its parameters, in Hartree for a tight-binding document",
        "crossover": {
            "lattices": LATTICES,
            "boundaries": BOUNDARIES,
            "filling": "half (the only sector offered); an odd site count and a non-bipartite cluster are refused",
            "max_sites": qemicore_wannier::hubbard::MAX_SITES,
            "rows": ["exact_diagonalisation", "afqmc", "dmft", "dmrg"],
            "library": "qemicore_wannier::crossover::run (ED, AFQMC, DMFT), qemicore_stateprep::dmrg::run (DMRG, added by the job layer)",
            "ed_max_dimension": ed::MAX_DIMENSION,
            "dmrg_max_sites": dmrg::MAX_ORBITALS,
            "dmrg_system": "h = the hopping matrix (−t on each bond), (ii|ii) = U, sector (N/2, N/2)",
            "error_kinds": {
                "exact_diagonalisation": "residual",
                "afqmc": "statistical (Trotter error and constrained-path bias not included)",
                "dmft": "none (an infinite-lattice approximation on the cluster's density of states)",
                "dmrg": "variational_upper_bound (no number)"
            },
            "seeds": "AFQMC and the DMRG starting state take rng_seed",
            "afqmc_defaults": {
                "time_step": afqmc.time_step,
                "walkers": afqmc.walkers,
                "equilibration_steps": afqmc.equilibration_steps,
                "measurement_steps": afqmc.measurement_steps,
                "population_interval": afqmc.population_interval,
                "population_window": afqmc.population_window,
                "orthonormalisation_interval": afqmc.orthonormalisation_interval,
                "trial": "free",
                "regularisation": afqmc.regularisation
            },
            "afqmc_trials": TRIALS,
            "dmrg_defaults": {
                "max_bond": dmrg::DEFAULT_MAX_BOND,
                "max_sweeps": dmrg::DEFAULT_MAX_SWEEPS,
                "energy_tolerance": dmrg::DEFAULT_ENERGY_TOLERANCE,
                "cutoff": 0.0
            },
            "dmrg_max_bond": dmrg::MAX_BOND,
            "dmft_mu": "U/2, fixed"
        },
        "dmft": {
            "bands": ["tight_binding (inline or tight_binding_file: a one-orbital qemicore.tight-binding/1 document, as a downfold job exports)", "chain", "rectangle (the square lattice)"],
            "library": "qemicore_wannier::dmft::Lattice::from_tight_binding, qemicore_wannier::dmft::run_with",
            "impurity_solver": crate::solver_choice::capabilities(),
            "workspace": "qemicore_wannier::active_ed::workspace_bytes over bath_sites + 1 orbitals",
            "default_mu": "ε̄ + U/2, ε̄ the mean of the sampled band",
            "default_mesh": "the tight-binding document's own mesh; required for a lattice",
            "max_levels": dmft::MAX_LEVELS,
            "max_reported_frequencies": MAX_REPORTED_FREQUENCIES,
            "max_bath_sites": dmft::MAX_BATH_SITES,
            "defaults": {
                "beta": dmft.beta,
                "frequencies": dmft.frequencies,
                "fit_frequencies": dmft.fit_frequencies,
                "bath_sites": dmft.bath_sites,
                "mixing": dmft.mixing,
                "tolerance": dmft.tolerance,
                "max_iterations": dmft.max_iterations
            },
            "reported": "the impurity solver's selection record (model.dmft.solver), G_imp, G_loc and Σ at every Matsubara frequency, Z, the double occupancy, the occupation, the kinetic and total energy per site, the bath, its fit residual and mismatch, the convergence histories (G_loc, bath, energy), the lattice kinetic energy and the energy uncertainty",
            "convergence": "max |ΔG_loc|, the bath's change max |ΔΔ_bath| and |ΔE| all below the tolerance: G_loc alone is exact at U = 0 whatever the bath",
            "energy_uncertainty": "measured, not a bound: |ΔE|(1 − α)/α + |E_kin − E_kin(lattice)| + the truncation of the lattice's Matsubara sum (its change on half the frequencies) + |mean level| |n_imp − n(lattice)|, the last zero for a band whose mean level is zero",
            "refused": "a multi-orbital model, a mesh above the level ceiling, more frequencies than are reported, more bath sites than the solver takes",
            "other_route": "the embed verb runs qemicore_embed::dmft on Hubbard lattices built from cells and refuses downfolded models; unchanged",
            "temperature": {
                "request": "model.dmft.temperature = {kelvin} (a tight-binding document, in Hartree) or {beta} (inverse model units); model.dmft.beta is refused beside it",
                "library": "qemicore_embed::dmft::run_thermal on the same sampled band as a level list, the impurity solved at the physical β by qemicore_wannier::active_ed's thermal Lehmann sum",
                "max_orbitals": qemicore_wannier::active_ed::THERMAL_MAX_ORBITALS,
                "semantics": "mixing weighs the new self-energy and tolerance bounds its largest change (qemicore_embed::dmft's criterion); energy_per_site is the internal energy E_kin + U⟨n↑n↓⟩, not the free energy",
                "reported": "model.dmft.temperature (β, T, kelvin) and model.dmft.errors: matsubara.temperature, the loop's and the thermal solver's terms of the last iteration",
                "zero_temperature": "absent, the loop is qemicore_wannier::dmft's, unchanged to the bit"
            },
            "solver": {
                "request": "model.dmft.solver = \"auto\" | \"classical\" | \"quantum\"",
                "quantum": "the quantum Krylov solver (qemicore_estim::krylov_solver, research) at zero temperature within its qubit budget; a finite temperature and a larger impurity fall back to exact diagonalisation, recorded in model.dmft.solver"
            }
        },
        "warnings": [DMFT_WARNING, AFQMC_CONSTRAINED_WARNING, AFQMC_PLATEAU_WARNING, DMRG_WARNING],
        "uncertainty_omission": ENERGY_OMISSION
    })
}
