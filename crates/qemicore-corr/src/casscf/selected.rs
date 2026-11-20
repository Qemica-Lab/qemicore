//! CASSCF on a selected wavefunction: the orbitals optimised for the
//! variational state of a selected configuration interaction
//! ([`crate::sci`]) instead of the complete active space's.
//!
//! The energy minimised is `E_var`, the lowest eigenvalue of the active
//! Hamiltonian projected on the selected determinants. The one- and
//! two-particle densities of that state reproduce `E_var` and nothing else,
//! so `E_var` is what has a gradient here; the second-order correction is
//! evaluated once, on the converged orbitals, and reported beside it
//! ([`PerturbativeCorrection`]). It is not part of the function optimised
//! and the orbitals are not stationary for `E_var + E_PT2`.
//!
//! # Two levels
//!
//! Which determinants are selected changes discontinuously with the
//! orbitals, and an optimiser that re-selected at every evaluation would see
//! an energy with steps in it. So the space is held fixed while the orbitals
//! move:
//!
//! 1. at the current orbitals, select ([`crate::sci`]'s variational stage),
//!    starting from the determinants already held;
//! 2. with that list frozen, run the macro-iterations of [`super::run`] to
//!    convergence: every evaluation diagonalises the Hamiltonian in exactly
//!    the list ([`crate::sci::diagonalise_space`]) and contracts the
//!    densities of that vector. The energy is then a smooth function of the
//!    orbitals, its gradient by the generalised Fock matrix is exact (the
//!    amplitudes are variational in the fixed space), and the trust-region
//!    iteration, its acceptance test and its stopping test apply unchanged;
//! 3. select again at the converged orbitals. If nothing is added the
//!    calculation has converged: the gradient is within tolerance for a
//!    space the criterion would not enlarge. Otherwise repeat from 2 on the
//!    larger list.
//!
//! Each selection starts from the previous list, so the spaces are nested.
//! With the orbital steps accepted only when the energy does not rise, the
//! energy never rises from the first selection to the last, and the cycle
//! cannot revisit a space; it ends when the space stops growing or is
//! refused after [`Selection::max_selections`] spaces. The price is that the
//! final space holds determinants selected at earlier orbitals: it satisfies
//! the criterion at the final orbitals (no determinant outside it passes)
//! and is not the space a selection from one determinant at those orbitals
//! would build.
//!
//! # Active–active rotations
//!
//! A complete active space is invariant to rotations among its orbitals; a
//! selected one is not. While the list is not the whole sector the rotations
//! between pairs of active orbitals are parameters, appended to the
//! core–active, core–virtual and active–virtual ones, with the same gradient
//! `2 (F_pa − F_ap)` and the same fixed-density Hessian — the formulas of
//! the `orbital` submodule hold for any pair of orbitals and any densities.
//! When the list is the whole sector they are left out, as redundant as they
//! are for [`super::run`].
//!
//! The fixed-density Hessian is a poor model along them: the energy of a
//! nearly complete space barely changes under an active–active rotation
//! once the amplitudes relax, while at fixed amplitudes it changes at order
//! one. The default optimiser therefore converges those rotations linearly;
//! [`Optimizer::QuasiNewton`] learns the missing coupling from the exact
//! gradients and runs unchanged on a frozen list (water, four electrons in
//! four orbitals, twelve of 36 determinants: 22 macro-iterations against
//! 18 — the only size measured). [`Optimizer::SecondOrder`] is refused:
//! its response equations are solved over the complete sector.
//!
//! # What is not here
//!
//! One state only — selected CI finds one — so a state average is refused.
//! The sampled tail of the second-order energy is refused: the correction
//! reported is deterministic. Dense integrals only; the factorised form of
//! the iteration has no selected route. Local minima are not searched for:
//! the result is a stationary point of `E_var` for the space reached from
//! the starting orbitals and the starting determinants.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use super::orbital::Layout;
use super::{
    CasscfResult, Form, Iteration, LeadingDeterminant, Optimizer, OrbitalGradient, Problem,
    Reference, Settings, Solved, StateAverage, assemble, binomial, check_reference, check_settings,
    check_stored_rotations, finish, invalid, iterate, numeric, optimizer_bytes, partition,
    retained_bytes, starting_orbitals, stores, transform, transform_bytes,
};
use crate::active::{ActiveHamiltonian, ActiveSpace};
use crate::ao2mo::symmetry::IntegralSymmetry;
use crate::casci::{self, OneParticleDensity, Sector};
use crate::sci;

/// How the determinant space of a [`run_selected`] is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Selection {
    /// The selected-CI settings: the criterion, `ε₁`, the ceilings and the
    /// eigensolver's tolerances. `ε₂` and `max_external` are read by the
    /// second-order correction on the converged orbitals only.
    pub sci: sci::Settings,
    /// The selected-CI options. The default here closes the space under
    /// spin flips ([`sci::Options::spin_closure`]), which [`sci::run`] does
    /// not: the state the orbitals are optimised for is then a spin
    /// eigenfunction. The optimiser does not need that — the densities are
    /// spin-summed — and the option may be turned off.
    /// [`sci::Options::pt2_tail`] is refused.
    pub options: sci::Options,
    /// Determinant spaces allowed, the first included, before the space is
    /// declared not to have settled.
    pub max_selections: u32,
    /// Whether the second-order correction is evaluated on the converged
    /// orbitals.
    pub perturbative: bool,
}

impl Default for Selection {
    fn default() -> Self {
        Self {
            sci: sci::Settings::default(),
            options: sci::Options {
                spin_closure: true, // a spin-pure state for the orbitals
                ..sci::Options::default()
            },
            max_selections: 20,
            perturbative: true,
        }
    }
}

/// A wavefunction over a list of determinants that need not be a sector.
///
/// Not a [`casci::Reference`], on purpose: everything that takes one
/// assumes the complete ascending sector, and a determinant missing here
/// has amplitude zero, not a missing entry of a dense vector.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseWavefunction {
    /// Active orbitals the determinants are written over.
    pub orbitals: usize,
    /// The sector every determinant belongs to.
    pub sector: Sector,
    /// The determinants, ascending, in the bit convention of
    /// [`crate::casci`]: bit `2t` is active orbital `t` with α spin, bit
    /// `2t + 1` with β.
    pub determinants: Vec<u64>,
    /// Their amplitudes in the normalised state.
    pub coefficients: Vec<f64>,
    /// Determinants in the whole sector.
    pub sector_dimension: u128,
    /// Residual norm `‖HΨ − EΨ‖` of the state in the space, in Hartree.
    pub residual_norm: f64,
}

impl SparseWavefunction {
    /// Determinants held.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.determinants.len()
    }

    /// Whether the list is the whole sector.
    #[must_use]
    pub fn complete(&self) -> bool {
        self.determinants.len() as u128 == self.sector_dimension
    }
}

/// One determinant space of a [`run_selected`] and the optimisation on it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectionCycle {
    /// `1` for the first space, then one per enlargement.
    pub cycle: u32,
    /// Determinants in the space.
    pub dimension: usize,
    /// Determinants it holds that the space before it did not; for the
    /// first, those beyond the starting determinants as listed.
    pub added: usize,
    /// Orbital rotations optimised on it: the active–active ones are among
    /// them unless the space is the whole sector.
    pub rotations: usize,
    /// Total energy at the orbitals the space was selected at.
    pub energy_selected: f64,
    /// Total energy at the orbitals converged for it.
    pub energy_converged: f64,
    /// Macro-iterations spent on it, its first evaluation included.
    pub iterations: u32,
}

/// The second-order correction on the converged orbitals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerturbativeCorrection {
    /// Epstein–Nesbet `E_PT2` of the final state; zero when the space is
    /// the whole sector.
    pub energy_pt2: f64,
    /// `E_var + E_PT2`, nuclear repulsion included. The orbitals are
    /// stationary for `E_var`, not for this.
    pub energy_total: f64,
    /// Distinct external determinants the sum ran over.
    pub external_determinants: usize,
    /// Smallest `|E_var − H_aa|` among them, or `None` when there were none.
    pub smallest_denominator: Option<f64>,
}

/// What a CASSCF on a selected wavefunction produced.
#[derive(Debug, Clone)]
pub struct SelectedCasscf {
    /// Total variational energy — the quantity minimised: electronic
    /// `E_var` plus the caller's nuclear repulsion.
    pub energy_total: f64,
    /// Electronic variational energy, core and active together.
    pub energy_electronic: f64,
    /// Energy of the closed core alone.
    pub energy_core: f64,
    /// Variational energy of the active Hamiltonian, the core's mean field
    /// included in its one-body term.
    pub energy_active: f64,
    /// The nuclear repulsion as supplied.
    pub energy_nuclear: f64,
    /// The second-order correction on these orbitals, when it was asked
    /// for ([`Selection::perturbative`]).
    pub perturbative: Option<PerturbativeCorrection>,
    /// Optimised orbitals, `nbf × nmo`, each column in the position it had
    /// in the input.
    pub coefficients: Matrix<f64>,
    /// The partition, as supplied.
    pub space: ActiveSpace,
    /// The active sector, as supplied.
    pub sector: Sector,
    /// Core orbitals that were not rotated.
    pub frozen_core: usize,
    /// The active Hamiltonian in the optimised orbitals, core folded in.
    pub active_hamiltonian: ActiveHamiltonian,
    /// One- and two-electron integrals over all optimised orbitals, in the
    /// column order of `coefficients`, with a zero constant.
    pub orbital_hamiltonian: ActiveHamiltonian,
    /// The selected wavefunction in the optimised active orbitals.
    pub wavefunction: SparseWavefunction,
    /// Its determinants of largest weight, largest first.
    pub leading_determinants: Vec<LeadingDeterminant>,
    /// `⟨S²⟩` of the selected wavefunction.
    pub spin_squared: f64,
    /// Its active one-particle density by spin.
    pub density: OneParticleDensity,
    /// Its spin-summed active two-particle density, flat `m⁴`, in the
    /// convention of [`super::two_particle_density`].
    pub two_particle_density: Vec<f64>,
    /// Natural orbitals of the active space, `nbf × m`, by descending
    /// occupation.
    pub natural_orbitals: Matrix<f64>,
    /// Their occupations, descending.
    pub natural_occupations: Vec<f64>,
    /// Norm of the orbital gradient at the returned orbitals, over the
    /// rotations of the final space.
    pub gradient_norm: f64,
    /// Smallest eigenvalue of the fixed-density orbital Hessian there, or
    /// `None` when no rotation exists.
    pub lowest_curvature: Option<f64>,
    /// Orbital rotations optimised on the final space.
    pub rotations: usize,
    /// How many of them are between two active orbitals.
    pub active_rotations: usize,
    /// Largest deviation of `CᵀSC` from the identity over the whole run.
    pub orthonormality_error: f64,
    /// Macro-iterations performed, over every space.
    pub iterations: u32,
    /// Every macro-iteration, in order, numbered through the spaces. The
    /// first record of a later space is the same orbitals on the larger
    /// space: its energy change is what the enlargement gained.
    pub history: Vec<Iteration>,
    /// Every determinant space, in order.
    pub selections: Vec<SelectionCycle>,
    /// Times the space was enlarged after the first selection.
    pub reselections: u32,
    /// Permutational symmetry of the integrals of `orbital_hamiltonian`,
    /// as [`CasscfResult::integral_symmetry`].
    pub integral_symmetry: IntegralSymmetry,
    /// As [`CasscfResult::solver_integrals_symmetrised`].
    pub solver_integrals_symmetrised: bool,
    /// Error budget contribution: the orbital convergence
    /// term, and the selection error as the magnitude of the second-order
    /// correction when that was evaluated.
    pub budget: Budget,
}

/// The rotations between pairs of active orbitals, `(a, p)` with `a` the
/// later column.
fn active_rotations(layout: Layout) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for p in layout.core..layout.occupied() {
        for a in p + 1..layout.occupied() {
            pairs.push((a, p));
        }
    }
    pairs
}

/// The rotations optimised on a space: the default set, and the
/// active–active ones after it unless the space is the whole sector.
fn rotations_for(layout: Layout, complete: bool) -> Vec<(usize, usize)> {
    let mut rotations = layout.rotations();
    if !complete {
        rotations.extend(active_rotations(layout));
    }
    rotations
}

fn sector_dimension(active: usize, sector: Sector) -> u128 {
    binomial(active, sector.alpha) * binomial(active, sector.beta)
}

/// What the selected route refuses of the settings and the selection.
fn check_selection(
    settings: Settings,
    selection: &Selection,
    average: Option<&StateAverage>,
) -> Result<()> {
    if average.is_some() {
        return Err(QError::Unsupported {
            what: "state-averaged CASSCF on a selected wavefunction: selected CI finds one \
                   state, the lowest the starting determinants overlap"
                .into(),
            hint: Some(
                "state averaging with the dense or direct configuration solver, or one state \
                 on the selected one"
                    .into(),
            ),
        });
    }
    if settings.optimizer == Optimizer::SecondOrder {
        return Err(QError::Unsupported {
            what: "the second-order CASSCF optimiser on a selected wavefunction: its response \
                   equations are solved over the complete determinant sector"
                .into(),
            hint: Some("the quasi-newton optimiser, or the default".into()),
        });
    }
    if selection.options.pt2_tail.is_some() {
        return Err(QError::Unsupported {
            what: "a sampled second-order tail inside CASSCF on a selected wavefunction: the \
                   correction reported on the converged orbitals is deterministic"
                .into(),
            hint: Some(
                "leave Options::pt2_tail unset here and run sci::run_with on the returned \
                 active Hamiltonian for a semistochastic correction"
                    .into(),
            ),
        });
    }
    if selection.max_selections == 0 {
        return Err(invalid(
            "corr.casscf.max_selections",
            "at least one determinant space is needed".into(),
        ));
    }
    Ok(())
}

/// The problem of the selected route: the partition checked without the
/// dense solver's ceiling, and the rotations of an incomplete space.
fn selected_problem(
    nmo: usize,
    electrons: usize,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
) -> Result<Problem> {
    // The solver named is never read on this route: every state comes from
    // `solve_space`, and `finish` reads ⟨S²⟩ of a listed wavefunction
    // through the dense branch, which takes any list.
    let mut problem = partition(nmo, electrons, space, sector, frozen, casci::Solver::Dense)?;
    let m = problem.layout.active;
    if m > sci::MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!(
                "an active space of {m} orbitals on a selected wavefunction; a determinant is \
                 one 64-bit word and holds at most {}",
                sci::MAX_ORBITALS
            ),
            hint: Some("a smaller active space".into()),
        });
    }
    problem.rotations = rotations_for(problem.layout, sector_dimension(m, sector) <= 1);
    Ok(problem)
}

/// `[reserved, admitted]` bytes of a run: what this module holds reserved,
/// and that plus the transformation's intermediates, the selected-CI
/// workspace, the two-particle density and the determinant lists.
fn selected_bytes(
    basis_functions: usize,
    layout: Layout,
    rotations: usize,
    sector: Sector,
    form: Form,
    optimizer: Optimizer,
    selection: &Selection,
) -> Result<[u64; 2]> {
    let overflow = || invalid("corr.casscf", "workspace byte count overflow".into());
    let m = layout.active;
    let solver = sci::workspace_bytes_with(m, sector, &selection.sci, &selection.options)?;
    let [own, _] = optimizer_bytes(optimizer, layout, rotations, sector, casci::Solver::Dense)?;
    let retained = retained_bytes(basis_functions, layout, rotations, form)
        .and_then(|bytes| bytes.checked_add(own))
        .ok_or_else(overflow)?;
    let transform = transform_bytes(basis_functions, layout.orbitals).ok_or_else(overflow)?;
    // Γ as the selected contraction returns it, m⁴ doubles.
    let gamma = (m as u128)
        .checked_pow(4)
        .and_then(|x| x.checked_mul(8))
        .ok_or_else(overflow)?;
    // The frozen list, and the determinants and amplitudes of the states at
    // the current and the trial point: five lists of at most the ceiling.
    let held = (selection.sci.max_determinants as u128).min(sector_dimension(m, sector));
    let lists = held.checked_mul(5 * 16).ok_or_else(overflow)?;
    let total = u128::from(retained)
        .checked_add(u128::from(transform))
        .and_then(|x| x.checked_add(u128::from(solver)))
        .and_then(|x| x.checked_add(gamma))
        .and_then(|x| x.checked_add(lists))
        .and_then(|x| u64::try_from(x).ok())
        .ok_or_else(overflow)?;
    Ok([retained, total])
}

/// Peak storage a [`run_selected`] with the stored Hessian and `optimizer`
/// is admitted for, in bytes.
///
/// The arrays of [`super::workspace_bytes`] that do not belong to the
/// configuration solver, counted with the active–active rotations in the
/// Hessian; the transformation's intermediates; then, in place of the
/// determinant matrix of the complete sector, [`sci::workspace_bytes_with`]
/// for the selection's ceilings, `m⁴` doubles for the two-particle density
/// and the determinant lists at the ceiling. The sector's dimension enters
/// only as a bound on the ceiling.
///
/// # Errors
/// [`QError::InvalidInput`] for a partition that does not fit, an
/// impossible sector, selected-CI settings out of range or an overflowing
/// count; [`QError::Unsupported`] above [`sci::MAX_ORBITALS`] active
/// orbitals.
#[allow(
    clippy::too_many_arguments,
    reason = "the counts of one calculation, each a plain number"
)]
pub fn selected_workspace_bytes(
    basis_functions: usize,
    orbitals: usize,
    core: usize,
    active: usize,
    frozen_core: usize,
    sector: Sector,
    optimizer: Optimizer,
    selection: &Selection,
) -> Result<u64> {
    if core + active > orbitals || frozen_core > core {
        return Err(invalid(
            "corr.casscf",
            "the partition does not fit the orbital count".into(),
        ));
    }
    let layout = Layout {
        frozen: frozen_core,
        core,
        active,
        orbitals,
    };
    let rotations = layout.rotations().len() + active * active.saturating_sub(1) / 2;
    let [_, total] = selected_bytes(
        basis_functions,
        layout,
        rotations,
        sector,
        Form::Stored,
        optimizer,
        selection,
    )?;
    Ok(total)
}

/// The lowest state of `active` in exactly the determinants of `list`, and
/// its densities: what [`super::solve`] returns for a complete sector.
fn solve_space(
    ctx: &Ctx,
    active: &ActiveHamiltonian,
    sector: Sector,
    list: &[u64],
    settings: &sci::SpaceSettings,
) -> Result<Solved> {
    let m = active.one_body.rows();
    let found = sci::diagonalise_space(ctx, active, sector, list, settings)?;
    let gamma = sci::two_particle_density(ctx, m, &found.determinants, &found.coefficients)?;
    let mut norm = 0.0;
    for value in &found.coefficients {
        norm += value * value;
    }
    Ok(Solved {
        state: casci::Reference {
            active_energy: found.energy - found.core_energy,
            energy: found.energy,
            determinants: found.determinants,
            coefficients: found.coefficients,
            residual_norm: found.residual_norm,
            norm_error: (norm - 1.0).abs(),
        },
        roots: None,
        spin_density: found.density,
        gamma,
        electronic: found.energy,
    })
}

fn space_settings(selection: &Selection) -> sci::SpaceSettings {
    sci::SpaceSettings {
        max_determinants: selection.sci.max_determinants,
        residual_tolerance: selection.sci.residual_tolerance,
        max_solver_iterations: selection.sci.max_solver_iterations,
    }
}

/// The orbital gradient of the energy of a fixed determinant space at the
/// supplied orbitals, without optimising or selecting anything: the
/// counterpart of [`super::orbital_gradient`] for [`run_selected`].
///
/// The energy is the lowest eigenvalue of the active Hamiltonian in
/// exactly `determinants` ([`sci::diagonalise_space`]). The rotations are
/// those of [`super::orbital_gradient`] followed, unless the list is the
/// whole sector, by every pair of active orbitals. The solver settings of
/// `selection` are read; nothing else of it is.
///
/// # Errors
/// The refusals of [`run_selected`] for the reference, the partition and
/// the sector, those of [`sci::diagonalise_space`] for the list, memory
/// admission and cancellation.
pub fn selected_orbital_gradient(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    frozen_core: usize,
    determinants: &[u64],
    selection: &Selection,
) -> Result<OrbitalGradient> {
    let ctx = ctx.child("corr/casscf/selected");
    ctx.check_cancelled()?;
    let nmo = check_reference(reference)?;
    let mut problem = selected_problem(nmo, reference.electrons, space, sector, frozen_core)?;
    let layout = problem.layout;
    let [_, total] = selected_bytes(
        reference.coefficients.rows(),
        layout,
        problem.rotations.len(),
        sector,
        Form::Stored,
        Optimizer::FixedDensity,
        selection,
    )?;
    ctx.memory().check(total)?;
    let start = starting_orbitals(reference.overlap, reference.coefficients, &problem)?;
    let transformed = transform(&ctx, reference, layout, start)?;
    let solved = solve_space(
        &ctx,
        &transformed.active,
        sector,
        determinants,
        &space_settings(selection),
    )?;
    let complete =
        solved.state.determinants.len() as u128 == sector_dimension(layout.active, sector);
    problem.rotations = rotations_for(layout, complete);
    let point = assemble(&ctx, &problem, transformed, solved)?;
    Ok(OrbitalGradient {
        energy: point.electronic + reference.nuclear_repulsion,
        rotations: problem
            .rotations
            .iter()
            .map(|&(a, p)| (problem.order[a], problem.order[p]))
            .collect(),
        values: point.gradient,
    })
}

/// The cycles as they are written into an error message.
fn render(cycles: &[SelectionCycle]) -> String {
    let mut out =
        String::from(" space, determinants, added, energy selected, energy converged, iterations:");
    for cycle in cycles {
        // Writing to a String cannot fail.
        let _ = write!(
            out,
            " [{} {} {} {:.12} {:.12} {}]",
            cycle.cycle,
            cycle.dimension,
            cycle.added,
            cycle.energy_selected,
            cycle.energy_converged,
            cycle.iterations
        );
    }
    out
}

/// CASSCF for the variational state of a selected configuration
/// interaction in the active orbitals of `space`, starting from the
/// orbitals of `reference` (module docs).
///
/// `start` lists the determinants the first selection begins with, in the
/// active orbitals' bit convention and in any order; empty means the one
/// with the lowest-index active orbitals of each spin filled. The state is
/// the lowest that start overlaps ([`crate::sci`]). `settings` are those of
/// [`super::run`]; [`Settings::ci`] is not read, and
/// [`Settings::max_iterations`] bounds the macro-iterations on each
/// determinant space, not their sum. `average` must be `None`: the argument
/// exists so that asking for a state average is refused by name.
///
/// Convergence is that of [`super::run`] on the final space — the energy
/// change, the gradient norm over its rotations, no descending
/// fixed-density curvature — together with a selection at the final
/// orbitals that adds no determinant.
///
/// # Errors
/// Everything [`super::run`] returns for the reference, the partition, the
/// settings and the iteration; [`QError::Unsupported`] for a state average,
/// for [`Optimizer::SecondOrder`], for [`sci::Options::pt2_tail`], above
/// [`sci::MAX_ORBITALS`] active orbitals, and when selection would pass
/// [`sci::Settings::max_determinants`]; [`QError::MemoryExceeded`] when
/// [`selected_workspace_bytes`] (or its applied-Hessian counterpart) does
/// not fit the budget; [`QError::Numeric`] when the space is still growing
/// after [`Selection::max_selections`] spaces — the message carries every
/// space — and whatever [`crate::sci`] returns for a selection, a
/// diagonalisation or the second-order stage; [`QError::Cancelled`] on
/// cancellation.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the arguments of run with the start and the selection; the selection cycle and the \
              optimisation inside it read together"
)]
pub fn run_selected(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    average: Option<&StateAverage>,
    start: &[u64],
    settings: Settings,
    selection: &Selection,
) -> Result<SelectedCasscf> {
    let ctx = ctx.child("corr/casscf/selected");
    ctx.check_cancelled()?;
    check_settings(settings)?;
    check_selection(settings, selection, average)?;
    let nmo = check_reference(reference)?;
    let mut problem = selected_problem(
        nmo,
        reference.electrons,
        space,
        sector,
        settings.frozen_core,
    )?;
    let layout = problem.layout;
    let whole = sector_dimension(layout.active, sector);
    let stored = stores(settings, true)?;
    let form = if stored {
        check_stored_rotations(problem.rotations.len())?;
        Form::Stored
    } else {
        Form::Applied(rayon::current_num_threads())
    };
    let [reserved, total] = selected_bytes(
        reference.coefficients.rows(),
        layout,
        problem.rotations.len(),
        sector,
        form,
        settings.optimizer,
        selection,
    )?;
    ctx.memory().check(total)?;
    let _workspace = Reservation::new(&ctx, reserved)?;

    let orbitals = starting_orbitals(reference.overlap, reference.coefficients, &problem)?;
    let transformed = transform(&ctx, reference, layout, orbitals)?;
    let solver = space_settings(selection);
    let select = |active: &ActiveHamiltonian, from: &[u64]| -> Result<Vec<u64>> {
        Ok(sci::select(
            &ctx,
            active,
            sector,
            from,
            &selection.sci,
            &selection.options,
        )?
        .determinants)
    };
    let mut list = select(&transformed.active, start)?;
    let mut added = list.len().saturating_sub(start.len());
    problem.rotations = rotations_for(layout, list.len() as u128 == whole);
    let solved = solve_space(&ctx, &transformed.active, sector, &list, &solver)?;
    let mut point = assemble(&ctx, &problem, transformed, solved)?;

    let nuclear = reference.nuclear_repulsion;
    let mut history: Vec<Iteration> = Vec::new();
    let mut cycles: Vec<SelectionCycle> = Vec::new();
    let mut orthonormality_error = 0.0_f64;
    let mut cycle = 0_u32;
    loop {
        cycle += 1;
        ctx.check_cancelled()?;
        let energy_selected = point.electronic + nuclear;
        let converged = iterate(
            &ctx,
            &problem,
            settings,
            stored,
            false,
            nuclear,
            point,
            &|coefficients| {
                let transformed = transform(&ctx, reference, layout, coefficients)?;
                let solved = solve_space(&ctx, &transformed.active, sector, &list, &solver)?;
                assemble(&ctx, &problem, transformed, solved)
            },
        )?;
        orthonormality_error = orthonormality_error.max(converged.orthonormality_error);
        let offset = history.last().map_or(0, |record| record.iteration);
        let previous = history.last().map(|record| record.energy);
        for (index, record) in converged.history.iter().enumerate() {
            let mut record = *record;
            record.iteration += offset;
            if let (0, Some(previous)) = (index, previous) {
                record.energy_change = record.energy - previous;
            }
            history.push(record);
        }
        point = converged.point;
        cycles.push(SelectionCycle {
            cycle,
            dimension: list.len(),
            added,
            rotations: problem.rotations.len(),
            energy_selected,
            energy_converged: point.electronic + nuclear,
            iterations: converged
                .history
                .last()
                .map_or(0, |record| record.iteration),
        });

        let next = select(&point.active, &list)?;
        if next == list {
            break;
        }
        if cycle == selection.max_selections {
            return Err(numeric(format!(
                "the selected space was still growing after {} spaces at {} ({} determinants \
                 would become {});{}",
                selection.max_selections,
                ctx.scope(),
                list.len(),
                next.len(),
                render(&cycles)
            )));
        }
        added = next.len().saturating_sub(list.len());
        list = next;
        problem.rotations = rotations_for(layout, list.len() as u128 == whole);
        let transformed = point.into_transformed();
        let solved = solve_space(&ctx, &transformed.active, sector, &list, &solver)?;
        point = assemble(&ctx, &problem, transformed, solved)?;
    }

    // The correction on the converged orbitals: the selection that found
    // nothing to add, run once more with its perturbative stage.
    let perturbative = if selection.perturbative {
        let corrected = sci::run_with(
            &ctx,
            &point.active,
            sector,
            &list,
            &selection.sci,
            &selection.options,
        )?;
        if corrected.determinants != list {
            return Err(QError::Internal {
                location: "corr/casscf/selected".into(),
                message: "the space the correction ran on is not the converged one".into(),
            });
        }
        Some(PerturbativeCorrection {
            energy_pt2: corrected.energy_pt2,
            energy_total: point.electronic + nuclear + corrected.energy_pt2,
            external_determinants: corrected.external_determinants,
            smallest_denominator: corrected.smallest_denominator,
        })
    } else {
        None
    };

    let residual_norm = point.state.residual_norm;
    let rotations = problem.rotations.len();
    let active_rotations = rotations - layout.rotations().len();
    let result = finish(
        &ctx,
        reference,
        &problem,
        space,
        sector,
        settings,
        point,
        history,
        orthonormality_error,
        None,
    )?;
    Ok(describe(
        result,
        Selected {
            whole,
            residual_norm,
            perturbative,
            active_rotations,
            reselections: cycle - 1,
            cycles,
        },
    ))
}

/// What the selected route adds to a converged result.
struct Selected {
    whole: u128,
    residual_norm: f64,
    perturbative: Option<PerturbativeCorrection>,
    active_rotations: usize,
    reselections: u32,
    cycles: Vec<SelectionCycle>,
}

/// The result of the shared assembly as the selected route returns it: the
/// same numbers, the wavefunction as a list, and the selection's record.
#[allow(
    clippy::too_many_lines,
    reason = "one result taken apart and the other put together, field by field"
)]
fn describe(result: CasscfResult, selected: Selected) -> SelectedCasscf {
    let CasscfResult {
        energy_total,
        energy_electronic,
        energy_core,
        energy_active,
        energy_nuclear,
        coefficients,
        space,
        sector,
        frozen_core,
        active_hamiltonian,
        orbital_hamiltonian,
        wavefunction,
        leading_determinants,
        spin_squared,
        density,
        two_particle_density,
        natural_orbitals,
        natural_occupations,
        gradient_norm,
        lowest_curvature,
        rotations,
        orthonormality_error,
        iterations,
        history,
        integral_symmetry,
        solver_integrals_symmetrised,
        state_average: _,
        relaxed: _,
        mut budget,
    } = result;
    let Selected {
        whole,
        residual_norm,
        perturbative,
        active_rotations,
        reselections,
        cycles,
    } = selected;
    let complete = wavefunction.determinants.len() as u128 == whole;
    match perturbative {
        Some(correction) => budget.push(ErrorTerm {
            kind: TermKind::Method,
            minus: correction.energy_pt2.abs(),
            plus: correction.energy_pt2.abs(),
            basis: ConfidenceBasis::Heuristic,
            coverage: None,
            calibration: None,
            source: Some(if complete {
                "every determinant of the active sector is selected: the complete active \
                 space in these orbitals"
                    .into()
            } else {
                "selected active space: the magnitude of the second-order correction stands \
                 for the error of E_var against the complete active space in these orbitals, \
                 uncalibrated; the orbitals are optimised for E_var"
                    .into()
            }),
        }),
        None if complete => {}
        None => budget.omitted.push(
            "selection error: the active space is a selected one and its second-order \
             correction was not evaluated"
                .into(),
        ),
    }
    SelectedCasscf {
        energy_total,
        energy_electronic,
        energy_core,
        energy_active,
        energy_nuclear,
        perturbative,
        coefficients,
        space,
        sector,
        frozen_core,
        orbital_hamiltonian,
        wavefunction: SparseWavefunction {
            orbitals: active_hamiltonian.one_body.rows(),
            sector,
            determinants: wavefunction.determinants,
            coefficients: wavefunction.coefficients,
            sector_dimension: whole,
            residual_norm,
        },
        active_hamiltonian,
        leading_determinants,
        spin_squared,
        density,
        two_particle_density,
        natural_orbitals,
        natural_occupations,
        gradient_norm,
        lowest_curvature,
        rotations,
        active_rotations,
        orthonormality_error,
        iterations,
        history,
        reselections,
        selections: cycles,
        integral_symmetry,
        solver_integrals_symmetrised,
        budget,
    }
}
