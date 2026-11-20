//! A minimal native density-matrix renormalisation group for an active space.
//!
//! Two-site DMRG on the electronic Hamiltonian of a [`System`], one spatial
//! orbital per site with the four local states empty, α, β and doubly
//! occupied. It exists to make matrix-product states for preparation
//! circuits and for the entropy-based active-space diagnostics of
//! [`crate::entropy`], not to compete with a production code: it is written
//! to be exactly right and clear, and its ceilings are stated.
//!
//! # What it does
//!
//! - **Symmetry.** Both particle numbers are conserved by construction. The
//!   tensors are block-sparse in `(N_α, N_β)` (`block.rs`), the right
//!   boundary holds the one sector of the target, and a state outside that
//!   sector cannot be represented. There is no projection and no penalty.
//!   Total spin is not imposed: the target is a sector of `S_z`, as in the
//!   determinant-space reference.
//! - **Hamiltonian.** A matrix-product operator built from the list of
//!   operator strings by the bipartite minimum-vertex-cover construction
//!   (`mpo.rs`). Fermionic signs are Jordan–Wigner strings inside those
//!   operator strings and nowhere else. Its bond dimension grows as `n²`.
//! - **Sweeps.** Left to right and back is one sweep. At each pair of sites
//!   the lowest state of the effective Hamiltonian is found by Davidson's
//!   method from the current wave function, then split by a singular value
//!   decomposition of every charge block. At most [`Options::max_bond`]
//!   states are kept across the blocks, singular values at or below
//!   [`crate::RANK_TOLERANCE`] of the largest are always dropped, and the
//!   fraction of the squared norm discarded is recorded for every sweep.
//!   A cut is never made inside a group of singular values equal to a
//!   relative `1e-8`: without total spin imposed, the members of a spin
//!   multiplet are equal singular values in different charge blocks, and the
//!   whole group is dropped, so a bond can end below `max_bond`. The kept
//!   singular values are rescaled so the state stays normalised.
//! - **Energy.** [`Outcome::energy`] is `⟨ψ|H|ψ⟩` of the state that is
//!   returned, evaluated by contracting the operator with it after the last
//!   sweep. It is therefore variational — an upper bound on the sector's
//!   ground energy to rounding — whatever was truncated and whether or not
//!   the sweeps converged. The energies in [`Outcome::sweeps`] are the local
//!   eigenvalues *before* truncation and carry no such guarantee.
//!
//! # What it does not do
//!
//! No excited states, no spin adaptation, no orbital-ordering optimisation
//! (the caller chooses [`Options::ordering`]), no complementary-operator
//! environments. The starting state is random, drawn from the seed, so a run
//! is a deterministic function of its inputs.
//!
//! There is no noise term and no subspace expansion, and that has a
//! consequence worth stating plainly. A two-site sweep can only keep the
//! charge sectors the truncation leaves it, and when `max_bond` is smaller
//! than the number of sectors a bond needs, the sweeps can settle on a state
//! with no overlap with the ground state at all — a three-state bond on the
//! half-filled four-site Hubbard chain in its Hartree–Fock orbitals does
//! exactly that. Such a run still reports the true energy of the state it
//! returns, which is then visibly poor, and it still reports
//! [`Outcome::converged`], which means only that the sweep energy stopped
//! changing. Convergence is not a certificate of the ground state; compare
//! bond dimensions.
//!
//! The site contractions that are independent of one another run in
//! parallel; each writes its own indexed result and the results are added
//! in index order, so every number is bitwise the same at any thread count.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_sim::rng::SplitMix64;
use qemicore_tensor::workspace::Reservation;

use crate::mps::Mps;
use crate::numeric::{DavidsonOptions, davidson};
use crate::site::SiteTable;
use crate::system::{System, check_permutation, invalid};

mod block;
mod mpo;

use block::{Bond, Environment, Local, SiteBlocks};
use mpo::Mpo;

/// Most orbitals a run accepts.
pub const MAX_ORBITALS: usize = 12;

/// Largest bond dimension a run accepts.
pub const MAX_BOND: usize = 256;

/// Bond dimension kept when the caller does not choose one.
pub const DEFAULT_MAX_BOND: usize = 64;

/// Sweeps after which a run stops, converged or not.
pub const DEFAULT_MAX_SWEEPS: usize = 24;

/// Change in the sweep energy below which a run is converged.
pub const DEFAULT_ENERGY_TOLERANCE: f64 = 1e-9;

/// Residual norm, relative to `max(1, |E|)`, of a local eigenproblem.
pub const LOCAL_TOLERANCE: f64 = 1e-9;

/// Operator applications a local eigenproblem may use per visit.
pub const LOCAL_MAX_APPLICATIONS: usize = 200;

/// Size at which the Davidson subspace of a local problem is collapsed.
const LOCAL_SUBSPACE: usize = 16;

/// How a run is carried out.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// Most states kept on a bond, summed over its charge sectors.
    pub max_bond: usize,
    /// Singular values whose squared weight is below this fraction of the
    /// total are discarded as well. Zero keeps everything `max_bond` allows.
    pub cutoff: f64,
    /// Sweeps after which the run stops.
    pub max_sweeps: usize,
    /// Change in the sweep energy below which the run is converged.
    pub energy_tolerance: f64,
    /// Orbital held by each site; the identity when `None`.
    pub ordering: Option<Vec<usize>>,
    /// Seed of the random starting state; `None` takes `Ctx::seed`.
    pub seed: Option<u64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_bond: DEFAULT_MAX_BOND,
            cutoff: 0.0,
            max_sweeps: DEFAULT_MAX_SWEEPS,
            energy_tolerance: DEFAULT_ENERGY_TOLERANCE,
            ordering: None,
            seed: None,
        }
    }
}

/// What one sweep did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sweep {
    /// Local eigenvalue at the last pair of sites of the sweep, core energy
    /// included. Taken before that pair was truncated.
    pub energy: f64,
    /// Largest fraction of the squared norm discarded at any one bond.
    pub discarded_weight: f64,
    /// Sum of the discarded fractions over every split of the sweep.
    pub total_discarded_weight: f64,
    /// Largest bond dimension after the sweep.
    pub max_bond: usize,
    /// Largest residual norm any local eigenproblem was left with.
    pub worst_residual: f64,
    /// Whether every local eigenproblem met [`LOCAL_TOLERANCE`].
    pub local_converged: bool,
}

/// The result of a run.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// `⟨ψ|H|ψ⟩` of the returned state, core energy included. Variational.
    pub energy: f64,
    /// The same without the core energy.
    pub active_energy: f64,
    /// The state: right-canonical, normalised, site `k` holding orbital
    /// `ordering[k]`.
    pub mps: Mps,
    /// One record per sweep, in order.
    pub sweeps: Vec<Sweep>,
    /// Whether the sweep energy settled to [`Options::energy_tolerance`] with
    /// every local eigenproblem of the last sweep converged.
    pub converged: bool,
    /// Largest bond dimension of the Hamiltonian's matrix-product operator.
    pub operator_bond: usize,
}

struct State {
    sites: Vec<SiteBlocks>,
    bonds: Vec<Bond>,
}

struct Step {
    energy: f64,
    discarded: f64,
    residual: f64,
    converged: bool,
}

fn check(system: &System, options: &Options) -> Result<()> {
    let n = system.orbitals();
    if n > MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("a native DMRG run on {n} orbitals"),
            hint: Some(format!(
                "the minimal implementation stops at {MAX_ORBITALS} orbitals"
            )),
        });
    }
    if n < 2 {
        return Err(QError::Unsupported {
            what: "a DMRG run on one orbital".into(),
            hint: Some("a sector of one orbital is a single determinant".into()),
        });
    }
    if options.max_bond == 0 || options.max_bond > MAX_BOND {
        return Err(invalid(
            "dmrg.max_bond",
            format!("{} is not between 1 and {MAX_BOND}", options.max_bond),
        ));
    }
    if !(0.0..1.0).contains(&options.cutoff) {
        return Err(invalid(
            "dmrg.cutoff",
            format!("{} is not a fraction in [0, 1)", options.cutoff),
        ));
    }
    if options.max_sweeps == 0 {
        return Err(invalid(
            "dmrg.max_sweeps",
            "at least one sweep must be allowed",
        ));
    }
    if !(options.energy_tolerance > 0.0 && options.energy_tolerance.is_finite()) {
        return Err(invalid(
            "dmrg.energy_tolerance",
            format!("{} is not a positive tolerance", options.energy_tolerance),
        ));
    }
    if let Some(order) = &options.ordering {
        check_permutation(order, n)?;
    }
    Ok(())
}

/// Bytes admitted for a run: a dense upper bound on the environments, the
/// intermediates of one operator application and the Davidson vectors. The
/// block structure uses less; the bound is what is checked.
///
/// # Errors
/// [`QError::InvalidInput`] when the count overflows.
pub fn workspace_bytes(orbitals: usize, max_bond: usize, operator_bond: usize) -> Result<u64> {
    let square = (max_bond as u128).pow(2);
    let environments = 2 * (orbitals as u128 + 1) * operator_bond as u128 * square;
    let application = 3 * 16 * operator_bond as u128 * square;
    let vectors = (2 * LOCAL_SUBSPACE as u128 + 8) * 16 * square;
    u64::try_from(8 * (environments + application + vectors))
        .map_err(|_| invalid("dmrg.max_bond", "the workspace size overflows"))
}

fn solve(
    ctx: &Ctx,
    table: &SiteTable,
    mpo: &Mpo,
    state: &mut State,
    lefts: &[Environment],
    rights: &[Environment],
    k: usize,
    rightward: bool,
    options: &Options,
) -> Result<Step> {
    let (found, theta) = {
        let local = Local::new(
            table,
            &lefts[k],
            &rights[k + 2],
            &mpo.sites[k],
            &mpo.sites[k + 1],
            &state.bonds[k],
            &state.bonds[k + 2],
        );
        let guess = local.pack(&block::contract(&state.sites[k], &state.sites[k + 1]))?;
        let diagonal = local.diagonal();
        let settings = DavidsonOptions {
            roots: 1,
            tolerance: LOCAL_TOLERANCE,
            max_applications: LOCAL_MAX_APPLICATIONS,
            max_subspace: LOCAL_SUBSPACE,
        };
        let mut apply = |x: &[f64]| local.apply(x);
        let found = davidson(ctx, &diagonal, vec![guess], &settings, &mut apply)?;
        let theta = local.unpack(&found.vectors[0]);
        (found, theta)
    };
    let norm = block::norm_squared(&theta);
    if !found.values[0].is_finite() || norm.is_nan() || norm <= 0.0 {
        return Err(QError::Numeric {
            operation: "qemicore_stateprep::dmrg".into(),
            message: format!(
                "a local eigenproblem at sites {k}, {} did not give a state",
                k + 1
            ),
        });
    }
    let split = block::split(
        ctx,
        &theta,
        &state.bonds[k],
        &state.bonds[k + 2],
        options.max_bond,
        options.cutoff,
        rightward,
    )?;
    state.sites[k] = split.first;
    state.sites[k + 1] = split.second;
    state.bonds[k + 1] = split.bond;
    Ok(Step {
        energy: found.values[0],
        discarded: split.discarded,
        residual: found.residuals[0],
        converged: found.converged,
    })
}

fn record(sweep: &mut Sweep, step: &Step, core: f64) {
    sweep.energy = step.energy + core;
    sweep.discarded_weight = sweep.discarded_weight.max(step.discarded);
    sweep.total_discarded_weight += step.discarded;
    sweep.worst_residual = sweep.worst_residual.max(step.residual);
    sweep.local_converged &= step.converged;
}

/// One sweep, left to right and back.
fn sweep(
    ctx: &Ctx,
    table: &SiteTable,
    mpo: &Mpo,
    state: &mut State,
    lefts: &mut [Environment],
    rights: &mut [Environment],
    options: &Options,
    core: f64,
) -> Result<Sweep> {
    let n = state.sites.len();
    let mut report = Sweep {
        energy: 0.0,
        discarded_weight: 0.0,
        total_discarded_weight: 0.0,
        max_bond: 1,
        worst_residual: 0.0,
        local_converged: true,
    };
    for k in 0..n - 1 {
        ctx.check_cancelled()?;
        let step = solve(ctx, table, mpo, state, lefts, rights, k, true, options)?;
        record(&mut report, &step, core);
        lefts[k + 1] = block::extend_left(
            table,
            &lefts[k],
            &state.sites[k],
            &mpo.sites[k],
            state.bonds[k + 1].sectors.len(),
        )?;
    }
    for k in (0..n - 1).rev() {
        ctx.check_cancelled()?;
        let step = solve(ctx, table, mpo, state, lefts, rights, k, false, options)?;
        record(&mut report, &step, core);
        rights[k + 1] = block::extend_right(
            table,
            &rights[k + 2],
            &state.sites[k + 1],
            &mpo.sites[k + 1],
            state.bonds[k + 1].sectors.len(),
            state.bonds[k + 2].sectors.len(),
        )?;
    }
    report.max_bond = state.bonds.iter().map(Bond::total).max().unwrap_or(1);
    Ok(report)
}

/// `⟨ψ|H|ψ⟩` without the core energy, by contracting the whole chain.
fn expectation(table: &SiteTable, mpo: &Mpo, state: &State) -> Result<f64> {
    let mut environment = block::boundary();
    for (k, site) in state.sites.iter().enumerate() {
        environment = block::extend_left(
            table,
            &environment,
            site,
            &mpo.sites[k],
            state.bonds[k + 1].sectors.len(),
        )?;
    }
    Ok(environment
        .first()
        .and_then(|m| m.rows.first())
        .and_then(Option::as_ref)
        .map_or(0.0, |(_, block)| block.data[0]))
}

/// Find the ground state of `system` in its `(N_α, N_β)` sector as a
/// matrix-product state.
///
/// The run stops when the sweep energy changes by less than
/// [`Options::energy_tolerance`] with every local eigenproblem converged, or
/// after [`Options::max_sweeps`]; [`Outcome::converged`] says which. Either
/// way the returned energy is the expectation value of the returned state.
///
/// # Errors
/// As [`System::validate`]; [`QError::Unsupported`] above [`MAX_ORBITALS`] or
/// for a single orbital; [`QError::InvalidInput`] for options out of range or
/// a Hamiltonian with no term; [`QError::Numeric`] if a decomposition or a
/// local eigenproblem fails outright; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
pub fn run(ctx: &Ctx, system: &System, options: &Options) -> Result<Outcome> {
    ctx.check_cancelled()?;
    system.validate(ctx)?;
    check(system, options)?;
    let n = system.orbitals();
    let ordering: Vec<usize> = options.ordering.clone().unwrap_or_else(|| (0..n).collect());
    let ordered = system.reordered(&ordering)?;
    let table = SiteTable::new();
    let mpo = mpo::build(ctx, &ordered)?;
    let _memory = Reservation::new(ctx, workspace_bytes(n, options.max_bond, mpo.max_bond())?)?;

    let bonds = block::starting_bonds(n, system.alpha, system.beta, options.max_bond);
    let mut rng = SplitMix64::new(options.seed.unwrap_or_else(|| ctx.seed()));
    let sites = block::random_state(&bonds, &mut || rng.next_f64())?;
    let mut state = State { sites, bonds };

    let mut lefts: Vec<Environment> = vec![Vec::new(); n + 1];
    let mut rights: Vec<Environment> = vec![Vec::new(); n + 1];
    lefts[0] = block::boundary();
    rights[n] = block::boundary();
    for k in (2..n).rev() {
        ctx.check_cancelled()?;
        rights[k] = block::extend_right(
            &table,
            &rights[k + 1],
            &state.sites[k],
            &mpo.sites[k],
            state.bonds[k].sectors.len(),
            state.bonds[k + 1].sectors.len(),
        )?;
    }

    let mut sweeps: Vec<Sweep> = Vec::new();
    let mut converged = false;
    for index in 0..options.max_sweeps {
        let report = sweep(
            ctx,
            &table,
            &mpo,
            &mut state,
            &mut lefts,
            &mut rights,
            options,
            system.core_energy,
        )?;
        ctx.progress(Some(index as u64), Some(report.energy), None);
        let settled = sweeps
            .last()
            .is_some_and(|last| (last.energy - report.energy).abs() < options.energy_tolerance);
        sweeps.push(report);
        if settled && report.local_converged {
            converged = true;
            break;
        }
    }

    let active_energy = expectation(&table, &mpo, &state)?;
    let tensors = state
        .sites
        .iter()
        .enumerate()
        .map(|(k, site)| block::dense_site(site, &state.bonds[k], &state.bonds[k + 1]))
        .collect::<Result<Vec<_>>>()?;
    let mps = Mps::new(tensors, Some(ordering))?;
    let norm = mps.norm_squared();
    if !active_energy.is_finite() || (norm - 1.0).abs() > 1e-9 {
        return Err(QError::Numeric {
            operation: "qemicore_stateprep::dmrg".into(),
            message: format!("the final state has squared norm {norm} and energy {active_energy}"),
        });
    }
    Ok(Outcome {
        energy: active_energy / norm + system.core_energy,
        active_energy: active_energy / norm,
        mps,
        sweeps,
        converged,
        operator_bond: mpo.max_bond(),
    })
}
