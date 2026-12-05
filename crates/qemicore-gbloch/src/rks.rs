//! Restricted Kohn–Sham and global hybrids over a k-mesh: insulators with
//! fixed occupations, and metals with the smearing of [`crate::occupations`],
//! which the cycle of [`crate::rhf`] applies unchanged.
//!
//! # The equations
//!
//! The cycle is that of [`crate::rhf`] with the exchange matrix weighted by
//! the functional's fraction `c` of exact exchange and the matrix of its
//! semilocal part added, all per unit cell:
//!
//! ```text
//! F(k) = T(k) + V(k) + J(k) − ½ c K(k) + V_xc(k)
//! E    = (1/N_k) Σ_k Re tr{P(k) [T + V + ½J − ¼ c K](k)} + E_xc[ρ] + E_nn
//! ```
//!
//! `J`, `K` and the nuclear terms are the fitted ones of [`crate::fitting`];
//! `E_xc` and `V_xc` come from [`crate::xc`] on the cell quadrature of
//! [`crate::grid`].
//!
//! # The exchange divergence of a hybrid
//!
//! `K` of [`crate::rhf`] is the fitted exchange plus `ξ S P S`, the
//! probe-charge Ewald term that restores the zero-momentum sample the fitted
//! tensors omit. The whole of `K` is linear in the interaction kernel, and a
//! global hybrid keeps the fraction `c` of that kernel at every wavevector,
//! the omitted one included. The correction of a hybrid is therefore `c`
//! times that of Hartree–Fock — `c ξ S P S` in the matrix and `−c ξ N_el/2`
//! in the energy per cell — and it is applied by scaling `K` as built, not by
//! a second formula. A pure functional (`c = 0`) has no such term at all and
//! its exchange is not built.
//!
//! # What follows for a molecule in a box
//!
//! With `ψ(r) = 1/r − ξ + (2π/3L³) r² + O(r⁴/L⁵)` the potential of a charge
//! with its images and background in a cube of edge `L`, the electrostatic
//! energy of the neutral molecule picks up `−(2π/3L³)|μ|²` and the exact
//! exchange, after its Madelung term, `−(4π/3L³) Ω_I` with `Ω_I` the
//! gauge-invariant spread of the occupied orbitals. The semilocal energy is
//! a functional of the local density and has no image term beyond the
//! overlap of the densities, which is exponentially small. So
//!
//! ```text
//! E(L) = E_mol − [c (4π/3) Ω_I + (2π/3) |μ|²] / L³ + O(L⁻⁵)
//! ```
//!
//! A pure functional on a non-polar molecule converges as `L⁻⁵`, where
//! Hartree–Fock converges as `L⁻³`; a hybrid carries the fraction `c` of the
//! Hartree–Fock coefficient, with the spread of its own orbitals.
//!
//! # What does not vanish with the cell: the charge of the fit residual
//!
//! A Coulomb-metric fit does not conserve charge. The fitted Hartree energy
//! is the exact one minus half the self-energy of the residual, and in a
//! cell that self-energy is taken with the periodic kernel, so against a
//! molecular energy fitted with the same auxiliary set the periodic one is
//! high by `½ ξ q²`, with `q` the charge of the residual: a term in `1/L`,
//! second order in the fit error. Measured for H2 in STO-3G with
//! def2-universal-JKFIT and PBE it is `3.3e-6` Hartree at 18 Bohr and
//! `1.9e-6` at 26; with a near-complete auxiliary set the energy is within
//! `4e-8` of the molecular four-centre one at 22 Bohr. It belongs to the
//! auxiliary-basis error, which no term of the budget covers, and
//! Hartree–Fock carries it too at the weight its exchange leaves.
//!
//! # The quadrature error
//!
//! Not bounded. On request ([`KsSettings::reference_grid`]) the semilocal
//! energy of the converged density is evaluated again on a second grid and
//! the change is reported as a measured term of the budget. A crystal needs
//! a denser angular rule than a molecule (see [`crate::grid`]), which is why
//! the default grid here is not the molecular one.

use std::cell::Cell as Slot;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_dft::functional::Functional;

use crate::cell::{Cell, KPoints};
use crate::fitting::{self, Fitted, Pairs};
use crate::grid::{self, Grid, GridSettings};
use crate::linalg::CMatrix;
use crate::occupations::Smeared;
use crate::overlap::{self, OneElectron};
use crate::rhf::{self, Energies, Extra, RhfResult};
use crate::settings::Settings;
use crate::xc::{self, Sampled};

/// Controls of the Kohn–Sham part: the quadrature and the basis values on it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KsSettings {
    /// Radial and angular rules of the cell quadrature.
    pub grid: GridSettings,
    /// A second grid on which the semilocal energy of the converged density
    /// is evaluated again, to measure the quadrature error.
    pub reference_grid: Option<GridSettings>,
    /// A shell enters the lattice sum of a basis-function value while its
    /// rigorous envelope is at least this at the point.
    pub value_threshold: f64,
}

impl Default for KsSettings {
    /// Seventy-five radial shells at angular degree 59, pruned, and no
    /// second grid. Measured on rock-salt LiH (see [`crate::grid`]) degree
    /// 59 is within three microhartree of the semilocal energy at degree 83,
    /// where the molecular default of degree 29 is off by sixty; the radial
    /// count matters far less.
    fn default() -> Self {
        Self {
            grid: GridSettings {
                radial: 75,
                angular_degree: 59,
                prune: true,
            },
            reference_grid: None,
            value_threshold: xc::DEFAULT_VALUE_THRESHOLD,
        }
    }
}

/// The measured change of the semilocal energy between two grids.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quadrature {
    /// Points of the second grid.
    pub points: usize,
    /// `E_xc` of the converged density on the second grid minus that on the
    /// grid of the cycle, in Hartree per cell.
    pub energy_change: f64,
    /// Electrons per cell the second grid recovers.
    pub electrons: f64,
}

/// A k-point restricted Kohn–Sham state.
#[derive(Debug, Clone)]
pub struct RksResult {
    /// The self-consistent state. Its total energy includes
    /// [`RksResult::energy_xc`], and its exchange energy is the exact exchange
    /// times [`RksResult::exchange_fraction`].
    pub state: RhfResult,
    /// Name of the functional.
    pub functional: &'static str,
    /// Fraction of exact exchange.
    pub exchange_fraction: f64,
    /// Semilocal exchange–correlation energy per cell, in Hartree.
    pub energy_xc: f64,
    /// Electrons per cell the quadrature recovers from the final density.
    pub electrons_on_grid: f64,
    /// Largest imaginary part of the density on the grid, before it was dropped.
    pub density_imaginary: f64,
    /// Points of the quadrature.
    pub grid_points: usize,
    /// Largest distance of a grid point from its atom, in Bohr.
    pub grid_reach: f64,
    /// Rigorous bound on what the lattice sum of one basis-function value
    /// leaves out.
    pub value_tail: f64,
    /// The measured quadrature change, when a second grid was asked for.
    pub quadrature: Option<Quadrature>,
    /// The lattice-sum estimate and the measured quadrature term, with what
    /// no term covers named as omitted.
    pub budget: Budget,
}

/// Everything the cycle reads that does not depend on the density.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// `S(k)`, `T(k)` and the orthogonaliser.
    pub one_electron: OneElectron,
    /// The fitted tensors and the nuclear attraction.
    pub fitted: Fitted,
    /// The cell quadrature.
    pub grid: Grid,
    /// The Bloch functions on it.
    pub sampled: Sampled,
}

/// Refuse the functionals this route cannot carry, and a grid below the
/// floor a functional states.
pub(crate) fn admit(functional: &dyn Functional, ks: &KsSettings) -> Result<()> {
    xc::admit(functional)?;
    if let Some(floor) = functional.minimum_grid() {
        floor.admit(functional.name(), ks.grid.radial, ks.grid.angular_degree)?;
    }
    Ok(())
}

/// Lattice sums, fit, quadrature and basis values for `functional`.
///
/// The fit holds every k-pair, so the pieces serve any functional of the
/// same kind of sampling and the Hartree–Fock cycle too: [`prepare_pairs`]
/// with [`Pairs::All`]. [`attempt`] and [`run`], which solve for the one
/// functional they prepare for, fit the pairs that functional reads.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a meta-GGA, a range-separated hybrid
/// or a functional with nonlocal correlation, each by name, and propagates
/// the refusals of [`overlap::run`], [`fitting::run`], [`grid::run`] and
/// [`xc::sample`].
pub fn prepare(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    settings: &Settings,
    ks: &KsSettings,
) -> Result<Prepared> {
    prepare_pairs(ctx, cell, kpoints, functional, settings, ks, Pairs::All)
}

/// [`prepare`] with the fit restricted to the k-pairs `pairs`.
///
/// A pure functional reads the diagonal pairs only
/// ([`Pairs::for_exchange`]); with [`Pairs::Diagonal`] the fitted tensors
/// take `N_k` times less memory and every number the cycle returns is the
/// same bits. The pieces then serve pure functionals only: [`solve`] with a
/// hybrid, [`crate::rhf::solve`] and [`crate::mp2::run`] refuse them.
///
/// # Errors
/// As [`prepare`], and [`QError::InvalidInput`] for a functional with exact
/// exchange and pairs that are not all of them.
pub fn prepare_pairs(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    settings: &Settings,
    ks: &KsSettings,
    pairs: Pairs,
) -> Result<Prepared> {
    admit(functional, ks)?;
    if !pairs.covers(Pairs::for_exchange(functional.exact_exchange())) {
        return Err(QError::InvalidInput {
            field: "gbloch.rks.pairs".into(),
            message: format!(
                "{} keeps the fraction {} of the exact exchange, which reads every k-pair:                  fit with Pairs::All",
                functional.name(),
                functional.exact_exchange()
            ),
        });
    }
    settings.validate()?;
    // The cheapest refusals first: the grid before any integral.
    let grid = grid::run(ctx, cell, ks.grid)?;
    let one_electron = overlap::run(ctx, cell, kpoints, settings)?;
    let fitted = fitting::run_pairs(ctx, cell, kpoints, &one_electron, settings, pairs)?;
    // The table of Bloch-function values is the largest array of the job.
    // It is held when the budget has room beside the fitted tensors and
    // recomputed by every evaluation when it has not: the same numbers.
    let sampled = xc::sample_admitted(
        ctx,
        cell,
        kpoints,
        &grid,
        functional.needs_gradient(),
        ks.value_threshold,
        fitted.tensor_bytes,
    )?;
    Ok(Prepared {
        one_electron,
        fitted,
        grid,
        sampled,
    })
}

/// Stages in order: lattice sums, fit, quadrature, self-consistent cycle.
///
/// # Errors
/// As [`attempt`], and [`QError::ScfNoConvergence`] when the cycle ends above
/// [`Settings::convergence`]; [`attempt`] returns that state with its history.
pub fn run(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    settings: &Settings,
    ks: &KsSettings,
) -> Result<RksResult> {
    let result = attempt(ctx, cell, kpoints, functional, settings, ks)?;
    if result.state.converged {
        Ok(result)
    } else {
        Err(QError::ScfNoConvergence {
            iterations: settings.max_iterations,
            residual: result.state.residual,
            threshold: settings.convergence,
            stage: "gbloch/rks".into(),
        })
    }
}

/// [`run`] that returns an unconverged state, flagged, with its history.
///
/// The fit holds the k-pairs `functional` reads: the diagonal ones for a
/// pure functional, every pair for a hybrid ([`Pairs::for_exchange`]).
///
/// # Errors
/// Propagates the refusals of [`prepare_pairs`] and [`solve`], and those of
/// the second grid when one is asked for.
pub fn attempt(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    settings: &Settings,
    ks: &KsSettings,
) -> Result<RksResult> {
    let pairs = Pairs::for_exchange(functional.exact_exchange());
    let prepared = prepare_pairs(ctx, cell, kpoints, functional, settings, ks, pairs)?;
    let mut result = solve(ctx, cell, kpoints, functional, &prepared, settings)?;
    if let Some(reference) = ks.reference_grid {
        let second = grid::run(ctx, cell, reference)?;
        // The first table is still held beside the fitted tensors.
        let sampled = xc::sample_admitted(
            ctx,
            cell,
            kpoints,
            &second,
            functional.needs_gradient(),
            ks.value_threshold,
            prepared.fitted.tensor_bytes + prepared.sampled.table_bytes,
        )?;
        let value = xc::run(ctx, functional, &sampled, &result.state.density)?;
        let measured = Quadrature {
            points: second.len(),
            energy_change: value.energy - result.energy_xc,
            electrons: value.electrons,
        };
        result.budget = budget(
            &result.state,
            result.value_tail,
            Some((&measured, ks.grid, reference)),
        );
        result.quadrature = Some(measured);
    }
    Ok(result)
}

/// The exact-exchange fraction as the cycle takes it.
fn extra<'a>(functional: &dyn Functional, term: rhf::Term<'a>) -> Extra<'a> {
    Extra {
        exchange: functional.exact_exchange(),
        term: Some(term),
        stage: "gbloch/rks",
    }
}

/// The self-consistent cycle on pieces already built.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a functional this route refuses and
/// for a converged state whose gap is below [`Settings::minimum_gap`],
/// [`QError::InvalidInput`] for pieces of another cell or mesh, a hybrid on
/// pieces whose fit holds the diagonal k-pairs only, or a
/// gradient-corrected functional on values sampled without gradients, and
/// propagates Ewald, eigensolver, memory and cancellation failures.
pub fn solve(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    prepared: &Prepared,
    settings: &Settings,
) -> Result<RksResult> {
    xc::admit(functional)?;
    check(cell, kpoints, functional, prepared)?;
    let sampled = &prepared.sampled;
    let seen = Slot::new((0.0, 0.0));
    let term = |ctx: &Ctx, densities: &[CMatrix]| -> Result<(f64, Vec<CMatrix>)> {
        let value = xc::run(ctx, functional, sampled, densities)?;
        seen.set((value.electrons, value.imaginary));
        Ok((value.energy, value.potential))
    };
    let (state, energy_xc) = rhf::cycle(
        ctx,
        cell,
        kpoints,
        &prepared.one_electron,
        &prepared.fitted,
        settings,
        &extra(functional, &term),
    )?;
    let (electrons_on_grid, density_imaginary) = seen.get();
    let mut result = RksResult {
        state,
        functional: functional.name(),
        exchange_fraction: functional.exact_exchange(),
        energy_xc,
        electrons_on_grid,
        density_imaginary,
        grid_points: prepared.grid.len(),
        grid_reach: prepared.grid.reach,
        value_tail: sampled.value_tail,
        quadrature: None,
        budget: Budget::new(),
    };
    result.budget = budget(&result.state, result.value_tail, None);
    Ok(result)
}

/// The energy functional at densities `P(k)` that need not be
/// self-consistent: one Fock build, no diagonalisation.
///
/// # Errors
/// As [`solve`], without the gap refusal, and [`QError::InvalidInput`] for
/// densities of another basis or mesh.
pub fn energies(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    prepared: &Prepared,
    densities: &[CMatrix],
) -> Result<Energies> {
    xc::admit(functional)?;
    check(cell, kpoints, functional, prepared)?;
    let term = |ctx: &Ctx, densities: &[CMatrix]| -> Result<(f64, Vec<CMatrix>)> {
        let value = xc::run(ctx, functional, &prepared.sampled, densities)?;
        Ok((value.energy, value.potential))
    };
    rhf::evaluate(
        ctx,
        cell,
        kpoints,
        &prepared.one_electron,
        &prepared.fitted,
        &extra(functional, &term),
        densities,
    )
}

/// Refuse sampled values of another cell, mesh or kind.
pub(crate) fn check(
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    prepared: &Prepared,
) -> Result<()> {
    let sampled = &prepared.sampled;
    if sampled.kpoints() != kpoints.len()
        || sampled.functions() != cell.basis().n_functions()
        || sampled.points() != prepared.grid.len()
    {
        return Err(QError::InvalidInput {
            field: "gbloch.rks.inputs".into(),
            message: "the sampled basis is not that of this cell, mesh and grid".into(),
        });
    }
    if functional.needs_gradient() && !sampled.gradients() {
        return Err(QError::InvalidInput {
            field: "gbloch.rks.inputs".into(),
            message: format!(
                "{} reads the density gradient and the basis was sampled without gradients",
                functional.name()
            ),
        });
    }
    Ok(())
}

/// The budget of a restricted result: the lattice-sum estimate, the
/// measured quadrature change when there is one, and what neither covers.
fn budget(
    state: &RhfResult,
    value_tail: f64,
    measured: Option<(&Quadrature, GridSettings, GridSettings)>,
) -> Budget {
    budget_of(
        state.energy_estimate,
        state.electrons,
        value_tail,
        measured,
        state.smearing.as_ref(),
    )
}

/// The budget of a Kohn–Sham result from its pieces: the lattice-sum
/// estimate `estimate`, the electrons per cell, the basis-value tail, the
/// measured quadrature change when there is one, and what nothing covers.
pub(crate) fn budget_of(
    estimate: f64,
    electrons: f64,
    value_tail: f64,
    measured: Option<(&Quadrature, GridSettings, GridSettings)>,
    smearing: Option<&Smeared>,
) -> Budget {
    let mut out = Budget::new();
    // A function value off by the tail changes the density by twice the
    // tail times the density matrix, and the energy by that times a
    // potential of order one: the form of the lattice-sum estimate.
    let values = 2.0 * electrons * value_tail;
    out.push(ErrorTerm {
        source: Some(format!(
            "estimate, not a bound: lattice-sum truncations of the one-electron matrices and \
             the fit ({estimate:.1e} Hartree) and of the basis values on the grid ({values:.1e} Hartree)"
        )),
        ..ErrorTerm::symmetric(
            TermKind::Numeric,
            estimate + values,
            ConfidenceBasis::Heuristic,
        )
    });
    match measured {
        Some((quadrature, from, to)) => out.push(ErrorTerm {
            source: Some(format!(
                "measured: the exchange-correlation energy of the converged density changed by \
                 {:+.3e} Hartree per cell between the grid of {} radial shells at degree {} and \
                 the grid of {} at degree {}; a difference of two quadratures, not a bound on \
                 the distance of either from the integral",
                quadrature.energy_change,
                from.radial,
                from.angular_degree,
                to.radial,
                to.angular_degree
            )),
            ..ErrorTerm::symmetric(
                TermKind::Numeric,
                quadrature.energy_change,
                ConfidenceBasis::Heuristic,
            )
        }),
        None => out.omitted.push(
            "quadrature of the exchange-correlation energy: not measured, no second grid was \
             requested"
                .into(),
        ),
    }
    out.omitted
        .push("auxiliary-basis error of the density fit: no fit can state it".into());
    out.omitted
        .push("finite k-mesh: not estimated by a single run".into());
    if let Some(smeared) = smearing {
        out.omitted.push(format!(
            "smearing: the state is that of {} occupations of width {:e} Hartree; the \
             zero-width estimate is reported beside the energy and its error is not bounded",
            smeared.scheme.name(),
            smeared.scheme.width().unwrap_or(0.0)
        ));
    }
    out
}
