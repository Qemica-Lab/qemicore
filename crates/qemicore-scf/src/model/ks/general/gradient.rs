//! Stationary contributed valence gradients on the general ECP model.
//!
//! [`general::directional_terms`] differentiates the complete model attraction
//! and effective-ion repulsion along each of the `3N` Cartesian directions with
//! the radial panels of the undisplaced geometry; the reference is converged
//! once, from the core guess, on the terms of the first direction. The
//! kinetic, two-electron (exchange scaled by the captured exact-exchange
//! fraction) and Pulay terms come once from the ordinary analytic derivative
//! integrals (`crate::model::gradient::ordinary`, no dual-number envelope),
//! and the contribution's own explicit nuclear response is added at the
//! converged spin densities. A direction whose accepted panels or value report
//! differ from the first is refused as a mismatch rather than mixed.
//!
//! # What is not here
//!
//! The valence superposition guess (derivative references always start from
//! the core guess) and differentiation of SCF iterations or mesh selection.

use super::{Settings as Energy, Solve, solve, work_plan as energy_plan};
use crate::{
    finite_basis::contributed::adapter,
    model::{
        general::Guess,
        gradient::{REPORT_BYTES, ordinary},
        ks::{
            Spin,
            gradient::{Gradient, NuclearContribution, contributed},
        },
    },
};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, general};
use qemicore_mol::Molecule;

/// General-model KS controls plus the explicit nuclear callback quota.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// SCF, quadrature, shift and Fock callback controls. Derivatives require
    /// stationarity in `[1e-12, 1e-10]` and the core guess; the default is
    /// 1e-11 and 256 iterations.
    pub ks: Energy,
    /// Entire additional nuclear callback peak, with a one-MiB minimum quota.
    pub nuclear_workspace_bytes: u64,
}

impl Default for Settings {
    fn default() -> Self {
        let mut ks = Energy::default();
        ks.model.scf.convergence = 1e-11;
        ks.model.scf.max_iterations = 256;
        Self {
            ks,
            nuclear_workspace_bytes: 1 << 20,
        }
    }
}

/// Pre-grid/SCF gradient admission, excluding funded caller inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkPlan {
    /// The reference solve's own quote.
    pub ks: super::WorkPlan,
    /// General-evaluator dual-number workspace of one direction (the model
    /// attraction's derivative; every other term streams without one).
    pub directional_bytes: u64,
    /// Retained gradient/vector/refinement-report ownership.
    pub report_bytes: u64,
    /// Isolated explicit contribution callback allowance.
    pub nuclear_bytes: u64,
    /// Complete admission, not an RSS prediction or numerical success promise.
    pub memory_bytes: u64,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.model.ks.general.gradient".into(),
        message: message.into(),
    }
}

/// Plan the solve, directional and callback peaks before SCF or grids.
///
/// # Errors
/// Refuses coincident nuclei, loose stationarity, the valence guess, checked
/// size overflow and cancellation; inherits [`super::work_plan`].
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    spin: Spin,
) -> Result<WorkPlan> {
    ctx.check_cancelled()?;
    mol.nuclear_repulsion()?;
    if !(1e-12..=1e-10).contains(&settings.ks.model.scf.convergence) {
        return Err(invalid("requires stationarity in [1e-12,1e-10]"));
    }
    if settings.ks.model.guess != Guess::Core {
        return Err(invalid(
            "gradient references converge from the core guess; the valence guess applies to energies",
        ));
    }
    let ks = energy_plan(ctx, mol, basis, sites, settings.ks, spin)?;
    let directional_bytes = general::workspace_bytes(basis, true)?;
    let report_bytes = REPORT_BYTES;
    let nuclear_bytes = settings.nuclear_workspace_bytes.max(1 << 20);
    let peak = ks.solver_bytes.max(directional_bytes).max(16 << 20);
    // Both callback contexts may escape and remain live during later native
    // work. Admit that overlap, not merely the larger of their transient peaks.
    let memory_bytes = peak
        .checked_add(report_bytes + ks.result_bytes + ks.contribution_bytes)
        .and_then(|b| b.checked_add(nuclear_bytes))
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(|| invalid("gradient workspace size overflow"))?;
    Ok(WorkPlan {
        ks,
        directional_bytes,
        report_bytes,
        nuclear_bytes,
        memory_bytes,
    })
}

/// Solve and differentiate a contributed valence state on the general model.
///
/// The same checked Fock callback serves the SCF; its nuclear response is
/// evaluated once on the converged spin densities and added to each integral
/// derivative. No SCF re-solve per component and no displaced geometry.
/// Assumes a smooth stationary branch and full overlap rank; this is not a
/// stability or ground-state certificate.
///
/// # Errors
/// Applies [`work_plan`] before assembly; propagates general-evaluator
/// (domain, quadrature, component mismatch), callback, SCF, reference,
/// memory and cancellation failures and the 1e-8 Ha unscreened
/// energy-reconstruction gate. No partial vector is returned.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    spin: Spin,
    contribution: &dyn NuclearContribution,
) -> Result<Gradient<'ctx>> {
    let plan = work_plan(ctx, mol, basis, sites, settings, spin)?;
    ctx.memory().check(plan.memory_bytes)?;
    let metadata = adapter::metadata(contribution)?;
    let quadrature = settings.ks.model.quadrature;
    let gradient = ordinary::gradient(ctx, mol, basis, sites, quadrature, |model| {
        let state = solve(
            ctx,
            mol,
            basis,
            sites,
            Solve {
                settings: settings.ks,
                spin,
                metadata,
                plan: plan.ks,
                supplied: Some(model),
                initial: None,
            },
            contribution,
        )?;
        contributed(ctx, mol, state, contribution, plan.nuclear_bytes)
    })?;
    Ok(gradient.map_reference(|reference| reference.state))
}
