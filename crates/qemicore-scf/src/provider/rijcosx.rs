//! RI-J + COSX as one Fock route, with a grid schedule.
//!
//! A hybrid functional's two-electron part is a Coulomb matrix and a fraction
//! of an exchange matrix. This route builds the first from a density fit and
//! the second seminumerically on a grid — the combination Neese, Wennmohs,
//! Hansen and Becker (2009) introduced as RIJCOSX — and hands the pair to the
//! supplied-interaction molecular drivers ([`super::run_rhf`],
//! [`super::run_uhf`]) as a single interaction
//! ([`qemicore_ints::seminumerical_k::route::JK`]). The iteration is the
//! native one, unchanged; nothing the native entry points execute is
//! rerouted, and nothing here is a default of anything.
//!
//! The grid, the basis values on it and the Coulomb handle are the caller's:
//! this crate sits below the grid generator. A [`Route`] names
//!
//! * the Coulomb half — the stored fitted tensor, the split build that never
//!   stores it, or any provider's `J`;
//! * the exchange the iterations run on;
//! * optionally, a second exchange on a larger grid for the final energy.
//!
//! # The schedule
//!
//! Exchange tolerates a coarse grid while the density is still moving, and
//! the energy that is reported need not be evaluated on the grid the
//! iterations used. With [`Route::last`] set the SCF is converged on
//! [`Route::iterations`], and the exchange energy of the converged density is
//! then evaluated on both grids:
//!
//! ```text
//! E_reported = E_SCF + a · [ E_x^final(P) − E_x^iterations(P) ]
//! ```
//!
//! with `a` the exact-exchange fraction. That is the energy functional of the
//! final grid at the density that is stationary for the iteration grid's, so
//! its distance from the final grid's own self-consistent energy is second
//! order in the difference of the two exchange operators. No second SCF is
//! run and the orbitals stay the iteration grid's. This is the first two
//! steps of the three-grid scheme of the chain-of-spheres papers (iterations,
//! final energy, gradient); there is no gradient grid because this route has
//! no analytic gradient.
//!
//! Both energies, both exchange energies and both point counts are returned
//! ([`Schedule`]). The step between the grids enters the state's budget as a
//! heuristic numeric term. It is a measurement of how far apart the two
//! grids are at one density, not a bound on the final grid's own error, which
//! stays among the budget's omitted contributions.
//!
//! # What the route declares
//!
//! Bare exchange (the driver applies a hybrid's fraction), the response
//! statement (the seminumerical tensor has the symmetries of an integral, so
//! its general exchange is the derivative of the energy the Fock builds
//! minimise — Newton steps and the Hartree–Fock stability analysis may use
//! it), and no native kernel: analytic gradients, Hessians and response
//! properties of a state converged here are refused by name.
//!
//! # Not offered
//!
//! Restricted open-shell Hartree–Fock, a functional without exact exchange
//! (the split or stored Coulomb build alone serves it), and range-separated
//! exchange.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_ints::seminumerical_k::exchange::{Exchange, Spin, Symmetry, trace_product};
use qemicore_ints::seminumerical_k::route::{Coulomb, JK};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

use super::{Capabilities, Exchange as Scaling, Interaction, Outcome};
use crate::driver::ScfSettings;
use crate::finite_basis::{RhfResult, UhfResult};
use crate::fock::FockContribution;

/// The two halves of the route and its grid schedule.
#[derive(Debug, Clone, Copy)]
pub struct Route<'a> {
    /// Where the Coulomb matrix comes from.
    pub coulomb: Coulomb<'a>,
    /// What the Coulomb half cannot say of itself, for the recorded
    /// identity: the auxiliary set of a fit (`"def2-universal-JKFIT"`), or a
    /// supplied provider's description.
    pub coulomb_label: &'a str,
    /// The exchange every Fock build of the iteration uses.
    pub iterations: &'a Exchange,
    /// The exchange the reported energy is evaluated with, on a larger grid;
    /// `None` reports the iteration grid's energy.
    pub last: Option<&'a Exchange>,
}

/// What the final-grid step measured, at the converged density.
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    /// Points of the iteration grid.
    pub points_iterations: usize,
    /// Points of the final grid.
    pub points_final: usize,
    /// The total energy the SCF converged to on the iteration grid.
    pub energy_iterations: f64,
    /// The reported total energy: the iteration grid's with the exchange
    /// energy replaced by the final grid's.
    pub energy_final: f64,
    /// Exchange energy on the iteration grid, at full exchange, in Hartree.
    pub exchange_iterations: f64,
    /// Exchange energy on the final grid, at full exchange.
    pub exchange_final: f64,
    /// `energy_final − energy_iterations`: the exchange-energy difference
    /// scaled by the exact-exchange fraction, signed.
    pub change: f64,
    /// Largest absolute difference of any exchange-matrix element between
    /// the two grids, over every spin, unscaled.
    pub matrix_change: f64,
}

/// A converged state of the route.
#[derive(Debug, Clone)]
pub struct Scheduled<T> {
    /// The converged state and the record of the interaction. With a
    /// schedule, `scf.energy_total` and `scf.energy_electronic` are the
    /// final grid's; the orbitals, the density and the orbital energies are
    /// the iteration grid's.
    pub outcome: Outcome<T>,
    /// The final-grid step, when [`Route::last`] was set.
    pub schedule: Option<Schedule>,
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("scf.provider.rijcosx.{field}"),
        message: message.into(),
    }
}

/// The composition and the identity it is recorded under, checked.
fn compose<'a>(
    route: &Route<'a>,
    contribution: Option<&dyn FockContribution>,
) -> Result<(JK<'a>, String, u64)> {
    let fraction = contribution.map_or(1.0, FockContribution::exact_exchange);
    if !(fraction.is_finite() && fraction > 0.0 && fraction <= 1.0) {
        return Err(QError::Unsupported {
            what: format!(
                "the RI-J + COSX route for a functional with exact-exchange fraction {fraction}"
            ),
            hint: Some(
                "a functional without exact exchange builds no exchange matrix; run it on the \
                 Coulomb build alone"
                    .into(),
            ),
        });
    }
    if route.coulomb_label.trim().is_empty() {
        return Err(invalid(
            "coulomb_label",
            "the Coulomb half needs a label to be recorded under",
        ));
    }
    let jk = JK::new(route.coulomb, route.iterations)?;
    let mut identity = jk.identity(route.coulomb_label.trim());
    let mut workspace = jk.workspace_bytes()?;
    if let Some(last) = route.last {
        if last.nbf() != route.iterations.nbf() {
            return Err(invalid(
                "last",
                format!(
                    "the final exchange is over {} functions and the iteration exchange over {}",
                    last.nbf(),
                    route.iterations.nbf()
                ),
            ));
        }
        if last.identity() == route.iterations.identity() {
            return Err(invalid(
                "last",
                "the final exchange is the iteration exchange; the schedule's step would be \
                 zero by construction. Leave `last` unset to report the iteration grid's energy",
            ));
        }
        identity.push_str("; final energy with ");
        identity.push_str(&last.identity());
        workspace = workspace.max(jk.with_exchange(last)?.workspace_bytes()?);
    }
    Ok((jk, identity, workspace))
}

fn interaction<'a>(jk: &'a JK<'a>, identity: &'a str, workspace_bytes: u64) -> Interaction<'a> {
    Interaction {
        provider: jk,
        identity,
        capabilities: Capabilities {
            exchange: Scaling::Bare,
            response: true,
            native_kernel: false,
        },
        workspace_bytes,
    }
}

/// The exchange of the converged spin densities on both grids.
fn step(
    ctx: &Ctx,
    route: &Route<'_>,
    last: &Exchange,
    density: Spin<'_>,
    fraction: f64,
    energy_iterations: f64,
) -> Result<Schedule> {
    let (matrices, prefactor): (Vec<&Matrix<f64>>, f64) = match density {
        Spin::Restricted(p) => (vec![p], -0.25),
        Spin::Unrestricted { alpha, beta } => (vec![alpha, beta], -0.5),
    };
    let coarse = route
        .iterations
        .build(ctx, &matrices, Symmetry::Symmetric)?;
    let fine = last.build(ctx, &matrices, Symmetry::Symmetric)?;
    let (mut exchange_iterations, mut exchange_final, mut matrix_change) = (0.0, 0.0, 0.0_f64);
    for ((p, a), b) in matrices.iter().zip(&coarse.exchange).zip(&fine.exchange) {
        exchange_iterations += prefactor * trace_product(p, a);
        exchange_final += prefactor * trace_product(p, b);
        matrix_change = matrix_change.max(a.axpy(-1.0, b)?.max_abs());
    }
    let change = fraction * (exchange_final - exchange_iterations);
    Ok(Schedule {
        points_iterations: route.iterations.points(),
        points_final: last.points(),
        energy_iterations,
        energy_final: energy_iterations + change,
        exchange_iterations,
        exchange_final,
        change,
        matrix_change,
    })
}

fn term(route: &Route<'_>, last: &Exchange, schedule: &Schedule, fraction: f64) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(
        TermKind::Numeric,
        schedule.change,
        ConfidenceBasis::Heuristic,
    );
    term.source = Some(format!(
        "RI-J + COSX grid schedule: measured step of the exchange energy between the iteration \
         grid ({}, {} points) and the final grid ({}, {} points) at the converged density, \
         scaled by the exact-exchange fraction {fraction}; the reported energy is the final \
         grid's, and this is a measurement of the step, not a bound on the final grid's error",
        route.iterations.label(),
        schedule.points_iterations,
        last.label(),
        schedule.points_final,
    ));
    term
}

const OMITTED: &str = "seminumerical-exchange quadrature error of the grid the reported energy \
                       is evaluated on; it is not variationally bounded";

/// Closed-shell SCF on RI-J + COSX: Hartree–Fock without a contribution, a
/// hybrid Kohn–Sham run with one.
///
/// # Errors
/// Refuses, before any matrix is built: a contribution whose exact-exchange
/// fraction is not in `(0, 1]`, an empty Coulomb label, a stored Coulomb
/// handle that is not density-fitted, exchanges on different bases, and a
/// final exchange identical to the iteration one. Then as [`super::run_rhf`],
/// with the exchange's and the Coulomb build's own refusals propagated.
pub fn run_rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    route: Route<'_>,
    contribution: Option<&dyn FockContribution>,
) -> Result<Scheduled<RhfResult>> {
    ctx.check_cancelled()?;
    let (jk, identity, workspace) = compose(&route, contribution)?;
    let mut outcome = super::run_rhf(
        ctx,
        mol,
        basis,
        engine,
        settings,
        interaction(&jk, &identity, workspace),
        contribution,
    )?;
    outcome.scf.budget.omitted.push(OMITTED.to_owned());
    let Some(last) = route.last else {
        return Ok(Scheduled {
            outcome,
            schedule: None,
        });
    };
    let fraction = outcome.provider.exact_exchange;
    let schedule = step(
        ctx,
        &route,
        last,
        Spin::Restricted(&outcome.scf.density),
        fraction,
        outcome.scf.energy_total,
    )?;
    outcome.scf.energy_total = schedule.energy_final;
    outcome.scf.energy_electronic += schedule.change;
    outcome
        .scf
        .budget
        .push(term(&route, last, &schedule, fraction));
    Ok(Scheduled {
        outcome,
        schedule: Some(schedule),
    })
}

/// Unrestricted SCF on RI-J + COSX. See [`run_rhf`]; the iteration is
/// [`super::run_uhf`]'s, which asks the route for both spins' exchange in one
/// build.
///
/// # Errors
/// As [`run_rhf`] and [`super::run_uhf`].
pub fn run_uhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    route: Route<'_>,
    contribution: Option<&dyn FockContribution>,
) -> Result<Scheduled<UhfResult>> {
    ctx.check_cancelled()?;
    let (jk, identity, workspace) = compose(&route, contribution)?;
    let mut outcome = super::run_uhf(
        ctx,
        mol,
        basis,
        engine,
        settings,
        interaction(&jk, &identity, workspace),
        contribution,
    )?;
    outcome.scf.budget.omitted.push(OMITTED.to_owned());
    let Some(last) = route.last else {
        return Ok(Scheduled {
            outcome,
            schedule: None,
        });
    };
    let fraction = outcome.provider.exact_exchange;
    let schedule = step(
        ctx,
        &route,
        last,
        Spin::Unrestricted {
            alpha: &outcome.scf.alpha.density,
            beta: &outcome.scf.beta.density,
        },
        fraction,
        outcome.scf.energy_total,
    )?;
    outcome.scf.energy_total = schedule.energy_final;
    outcome.scf.energy_electronic += schedule.change;
    outcome
        .scf
        .budget
        .push(term(&route, last, &schedule, fraction));
    Ok(Scheduled {
        outcome,
        schedule: Some(schedule),
    })
}
