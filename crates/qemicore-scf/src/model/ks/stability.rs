//! Internal stability of an unrestricted contributed Kohn–Sham solution.
//!
//! The analysis is the lowest eigenvalue of the real orbital Hessian of the
//! Kohn–Sham energy: the Hartree–Fock part scaled to the term's exact-exchange
//! fraction plus the term's own density kernel. Without the kernel the
//! Hessian is that of a different energy, which is why a term that has none
//! is refused rather than analysed. Real rotations only; complex and
//! spin-flip classes are not examined, and the report says so by leaving
//! them `None`.
//!
//! In `Follow` mode an instability is followed as the Hartree–Fock drivers
//! follow theirs: rotate the orbitals along the descent direction by the
//! follow step and re-converge with the same coupled-spin iteration, at most
//! `max_follows` attempts. A DIIS solve from the core guess can stop on a
//! saddle (the LANL2DZ FeCl²⁺ sextet in B3LYP did, 9.8e-3 Eh above the
//! minimum, until the unrestricted solve kept its second-order rescue on
//! 2026-11-05), and nothing in the iteration itself can tell. The saddle can
//! also be the iteration's attractor: there, a 0.2 rad kick re-converges onto
//! it to rounding, while 0.5 rad descends. So an attempt that does not lower
//! the energy by [`DESCENT`] keeps the saddle and doubles the step (to at
//! most one radian), and only real descents count as follows.

use crate::{
    ScfSettings,
    driver::{Prepared, density_from_coefficients},
    fock::{Density, FockContribution, FockResponse},
    soscf,
    stability::{self, Mode, Report, StabilityMode, StabilitySettings},
    uhf::{DiisMode, UhfResult},
};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Occupation;
use qemicore_tensor::dense::Matrix;

/// The term the iteration evaluates (`term`, the checked adapter) and the
/// contribution whose density kernel it is (`contribution`).
#[derive(Clone, Copy)]
pub(super) struct Terms<'a> {
    pub term: &'a dyn FockContribution,
    pub contribution: &'a dyn FockContribution,
}

/// Converge from `guess` with the coupled-spin iteration, then analyse (and
/// follow) as `controls` ask; `None` returns the plain solution untouched.
///
/// # Errors
/// Propagates the iteration's failures and those of [`unrestricted`].
pub(super) fn solve(
    ctx: &Ctx,
    prep: &Prepared,
    guess: [Matrix<f64>; 2],
    occ: Occupation,
    scf: ScfSettings,
    terms: Terms<'_>,
    controls: Option<StabilitySettings>,
) -> Result<UhfResult> {
    let converged = crate::uhf::iterate(
        ctx,
        prep,
        guess,
        occ,
        scf,
        Some(terms.term),
        DiisMode::Coupled,
    )?;
    match controls {
        Some(controls) => unrestricted(ctx, prep, occ, scf, terms, controls, converged),
        None => Ok(converged),
    }
}

/// Analyse `state`, following instabilities if `controls` ask, and return
/// the final solution with its report.
///
/// # Errors
/// Refuses a contribution without a density kernel; propagates Fock-build,
/// kernel, eigenvalue-search and re-convergence failures. A follow that does
/// not re-converge fails the solve rather than return the saddle.
fn unrestricted(
    ctx: &Ctx,
    prep: &Prepared,
    occ: Occupation,
    scf: ScfSettings,
    terms: Terms<'_>,
    controls: StabilitySettings,
    mut state: UhfResult,
) -> Result<UhfResult> {
    let kernel = terms
        .contribution
        .density_kernel()
        .ok_or_else(|| QError::Unsupported {
            what: format!(
                "Kohn-Sham stability analysis with {}",
                terms.contribution.name()
            ),
            hint: Some(
                "the term implements no density kernel, and the Hartree-Fock Hessian is not \
                 the Kohn-Sham one"
                    .into(),
            ),
        })?;
    let mut follows = 0;
    let mut attempts = 0;
    let mut step = controls.follow_step;
    let mut mode = lowest(ctx, prep, occ, terms.term, kernel, &state, controls)?;
    loop {
        ctx.check_cancelled()?;
        if mode.is_unstable(controls.threshold)
            && controls.mode == StabilityMode::Follow
            && attempts < controls.max_follows
        {
            attempts += 1;
            let next = kicked(ctx, prep, occ, scf, terms.term, &state, &mode, step)?;
            if next.energy_total < state.energy_total - DESCENT {
                state = next;
                follows += 1;
                step = controls.follow_step;
                mode = lowest(ctx, prep, occ, terms.term, kernel, &state, controls)?;
            } else {
                // Back on the saddle (or above it): the kick did not leave
                // the iteration's basin. Keep the saddle and kick harder.
                step = (2.0 * step).min(MAX_STEP);
            }
            continue;
        }
        state.stability = Some(Report {
            internal: mode.eigenvalue,
            spin: None,
            complex: None,
            spin_flip: None,
            converged: mode.converged,
            search: mode.search,
            follows,
        });
        return Ok(state);
    }
}

/// The energy a follow must lose to count as a descent, Ha. A kick that
/// re-converges onto the saddle it left returns its energy to rounding.
const DESCENT: f64 = 1e-7;
/// The largest follow rotation, in radians.
const MAX_STEP: f64 = 1.0;

/// Rotate `state` along `mode` by `step` and re-converge.
#[allow(clippy::too_many_arguments)]
fn kicked(
    ctx: &Ctx,
    prep: &Prepared,
    occ: Occupation,
    scf: ScfSettings,
    term: &dyn FockContribution,
    state: &UhfResult,
    mode: &Mode,
    step: f64,
) -> Result<UhfResult> {
    let alpha = soscf::rotate(
        &state.alpha.coefficients,
        &soscf::scaled(&mode.direction[0], step),
        occ.alpha,
    )?;
    let beta = soscf::rotate(
        &state.beta.coefficients,
        &soscf::scaled(&mode.direction[1], step),
        occ.beta,
    )?;
    crate::uhf::iterate(
        ctx,
        prep,
        [
            density_from_coefficients(&alpha, occ.alpha, prep.nbf, 1.0),
            density_from_coefficients(&beta, occ.beta, prep.nbf, 1.0),
        ],
        occ,
        scf,
        Some(term),
        DiisMode::Coupled,
    )
}

/// The lowest real mode of the Kohn–Sham orbital Hessian at `state`.
fn lowest(
    ctx: &Ctx,
    prep: &Prepared,
    occ: Occupation,
    term: &dyn FockContribution,
    kernel: &dyn FockResponse,
    state: &UhfResult,
    controls: StabilitySettings,
) -> Result<Mode> {
    let (alpha, beta) = (&state.alpha.density, &state.beta.density);
    let (j_alpha, k_alpha) = prep.eri.build_jk(ctx, alpha)?;
    let (j_beta, k_beta) = prep.eri.build_jk(ctx, beta)?;
    let hybrid = term.exact_exchange();
    let coulomb = prep.h_core.axpy(1.0, &j_alpha)?.axpy(1.0, &j_beta)?;
    let mut fock_alpha = coulomb.axpy(-hybrid, &k_alpha)?;
    let mut fock_beta = coulomb.axpy(-hybrid, &k_beta)?;
    let evaluated = term.evaluate(ctx, &Density::Unrestricted { alpha, beta })?;
    if let Some(potential) = evaluated.fock {
        fock_alpha = fock_alpha.axpy(1.0, potential.alpha())?;
        fock_beta = fock_beta.axpy(1.0, potential.beta())?;
    }
    let problem = soscf::Uhf::with_exact_exchange(
        ctx,
        [&fock_alpha, &fock_beta],
        [&state.alpha.coefficients, &state.beta.coefficients],
        [occ.alpha, occ.beta],
        &prep.eri,
        hybrid,
    )?
    .with_kernel(kernel, [alpha.clone(), beta.clone()]);
    stability::lowest_mode(ctx, &problem, controls.max_iterations, controls.tolerance)
}
