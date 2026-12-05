//! Unrestricted Kohn–Sham and global hybrids over a k-mesh: the cycle of
//! [`crate::uhf`] with a fraction of the exchange and the spin-polarised
//! semilocal matrices of [`crate::xc`].
//!
//! # The equations
//!
//! Per unit cell, with `c` the functional's fraction of exact exchange and
//! `K[D]` the exchange matrix of [`crate::rhf`]:
//!
//! ```text
//! F_σ(k) = T(k) + V(k) + J[P](k) − c K[P_σ](k) + V_xc,σ(k)
//! E      = (1/N_k) Σ_k Re tr{P (T + V + ½J)} − ½ c (1/N_k) Σ_k Σ_σ Re tr{P_σ K[P_σ]}
//!          + E_xc[ρ_α, ρ_β] + E_nn
//! ```
//!
//! `E_xc` and `V_xc,σ` are evaluated by [`crate::xc::run_polarized`] on the
//! cell quadrature, every point handed to the molecular functional layer as
//! its pair of spin densities and gradients. The divergence correction of a
//! hybrid is `c` times that of Hartree–Fock for the reason [`crate::rks`]
//! gives, channel by channel.
//!
//! At `P_α = P_β = P/2` every grid point is the closed-shell point of
//! [`crate::rks`] (the spin densities are exactly halves), the Fock matrices
//! are the restricted one and the energy is the restricted energy, which the
//! test suite checks; the occupations, the start and the refusals are those
//! of [`crate::uhf`]. The quadrature error is measured on request exactly as
//! in [`crate::rks`].

use std::cell::Cell as Slot;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Budget;
use qemicore_common::{QError, Result};
use qemicore_dft::functional::Functional;

use crate::cell::{Cell, KPoints};
use crate::fitting::Pairs;
use crate::grid;
use crate::linalg::CMatrix;
use crate::rks::{self, KsSettings, Prepared, Quadrature};
use crate::settings::Settings;
use crate::uhf::{self, Spin, SpinExtra, UhfResult};
use crate::xc;

/// A k-point unrestricted Kohn–Sham state.
#[derive(Debug, Clone)]
pub struct UksResult {
    /// The self-consistent state. Its total energy includes
    /// [`UksResult::energy_xc`], and its exchange energy is the exact
    /// exchange times [`UksResult::exchange_fraction`].
    pub state: UhfResult,
    /// Name of the functional.
    pub functional: &'static str,
    /// Fraction of exact exchange.
    pub exchange_fraction: f64,
    /// Semilocal exchange–correlation energy per cell, in Hartree.
    pub energy_xc: f64,
    /// Electrons per cell the quadrature recovers from the final densities.
    pub electrons_on_grid: f64,
    /// Largest imaginary part of a spin density on the grid, before it was
    /// dropped.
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
    spin: Spin,
) -> Result<UksResult> {
    run_from(ctx, cell, kpoints, functional, settings, ks, spin, &[])
}

/// [`run`] from a start with site moments, one per atom of the reference
/// cell, as [`uhf::run_from`] describes; empty for the core start.
///
/// # Errors
/// As [`run`] and [`uhf::run_from`].
#[allow(clippy::too_many_arguments)] // The arguments of run and the start.
pub fn run_from(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    settings: &Settings,
    ks: &KsSettings,
    spin: Spin,
    initial_moments: &[f64],
) -> Result<UksResult> {
    let result = attempt_from(
        ctx,
        cell,
        kpoints,
        functional,
        settings,
        ks,
        spin,
        initial_moments,
    )?;
    if result.state.converged {
        Ok(result)
    } else {
        Err(QError::ScfNoConvergence {
            iterations: settings.max_iterations,
            residual: result.state.residual,
            threshold: settings.convergence,
            stage: "gbloch/uks".into(),
        })
    }
}

/// [`run`] that returns an unconverged state, flagged, with its history.
///
/// # Errors
/// Propagates the refusals of [`rks::prepare`] and [`solve`], and those of the
/// second grid when one is asked for.
pub fn attempt(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    settings: &Settings,
    ks: &KsSettings,
    spin: Spin,
) -> Result<UksResult> {
    attempt_from(ctx, cell, kpoints, functional, settings, ks, spin, &[])
}

/// [`attempt`] from a start with site moments, as [`run_from`].
///
/// The fit holds the k-pairs `functional` reads: the diagonal ones for a
/// pure functional, every pair for a hybrid ([`Pairs::for_exchange`]).
///
/// # Errors
/// As [`attempt`] and [`uhf::run_from`].
#[allow(clippy::too_many_arguments)] // The arguments of attempt and the start.
pub fn attempt_from(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    settings: &Settings,
    ks: &KsSettings,
    spin: Spin,
    initial_moments: &[f64],
) -> Result<UksResult> {
    // The spin state is refused before any integral.
    settings.validate()?;
    spin.counts(cell.electrons(), settings.occupations)?;
    uhf::check_moments(cell, spin, initial_moments)?;
    let pairs = Pairs::for_exchange(functional.exact_exchange());
    let prepared = rks::prepare_pairs(ctx, cell, kpoints, functional, settings, ks, pairs)?;
    let mut result = solve_from(
        ctx,
        cell,
        kpoints,
        functional,
        &prepared,
        settings,
        spin,
        initial_moments,
    )?;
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
        let value = xc::run_polarized(
            ctx,
            functional,
            &sampled,
            &result.state.alpha.density,
            &result.state.beta.density,
        )?;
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

/// The self-consistent cycle on pieces already built.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a functional the quadrature refuses,
/// [`QError::InvalidInput`] for pieces of another cell or mesh or a
/// gradient-corrected functional on values sampled without gradients, and
/// every refusal of [`uhf::solve`].
pub fn solve(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    prepared: &Prepared,
    settings: &Settings,
    spin: Spin,
) -> Result<UksResult> {
    solve_from(
        ctx,
        cell,
        kpoints,
        functional,
        prepared,
        settings,
        spin,
        &[],
    )
}

/// [`solve`] from a start with site moments, as [`run_from`].
///
/// # Errors
/// As [`solve`] and [`uhf::run_from`].
#[allow(clippy::too_many_arguments)] // The arguments of solve and the start.
pub fn solve_from(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    functional: &dyn Functional,
    prepared: &Prepared,
    settings: &Settings,
    spin: Spin,
    initial_moments: &[f64],
) -> Result<UksResult> {
    xc::admit(functional)?;
    rks::check(cell, kpoints, functional, prepared)?;
    let sampled = &prepared.sampled;
    let seen = Slot::new((0.0, 0.0));
    let term = |ctx: &Ctx,
                alpha: &[CMatrix],
                beta: &[CMatrix]|
     -> Result<(f64, Vec<CMatrix>, Vec<CMatrix>)> {
        let value = xc::run_polarized(ctx, functional, sampled, alpha, beta)?;
        seen.set((value.electrons, value.imaginary));
        Ok((value.energy, value.potential_alpha, value.potential_beta))
    };
    let extra = SpinExtra {
        exchange: functional.exact_exchange(),
        term: Some(&term),
        stage: "gbloch/uks",
    };
    let (state, energy_xc) = uhf::cycle(
        ctx,
        cell,
        kpoints,
        &prepared.one_electron,
        &prepared.fitted,
        settings,
        spin,
        initial_moments,
        &extra,
    )?;
    let (electrons_on_grid, density_imaginary) = seen.get();
    let budget = budget(&state, prepared.sampled.value_tail, None);
    Ok(UksResult {
        state,
        functional: functional.name(),
        exchange_fraction: functional.exact_exchange(),
        energy_xc,
        electrons_on_grid,
        density_imaginary,
        grid_points: prepared.grid.len(),
        grid_reach: prepared.grid.reach,
        value_tail: prepared.sampled.value_tail,
        quadrature: None,
        budget,
    })
}

fn budget(
    state: &UhfResult,
    value_tail: f64,
    measured: Option<(&Quadrature, grid::GridSettings, grid::GridSettings)>,
) -> Budget {
    rks::budget_of(
        state.energy_estimate,
        state.electrons,
        value_tail,
        measured,
        state.smearing.as_ref(),
    )
}
