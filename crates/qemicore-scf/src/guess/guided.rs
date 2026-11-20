//! The SCF drivers started from a provider's density.
//!
//! [`rhf`], [`uhf`] and [`rohf`] are `rhf::run_with`, `uhf::run_with` and
//! `rohf::run` with one difference: the starting density is decided by an
//! [`InitialGuessProvider`] through [`super::provider::recorded`] — the
//! never-worse check and its fallback to the configured deterministic guess
//! (`ScfSettings::guess`) — instead of by [`super::seed`] alone. Everything
//! before the guess (preparation, the stability admission) and after it (the
//! iteration, the stability analysis) is the plain driver's, call for call.
//!
//! # The convergence half of never-worse
//!
//! A density that passes the check can still start an SCF that does not
//! converge. When the iteration from an *accepted* proposal ends in
//! `SCF_NO_CONV`, the driver runs again from [`super::seed`] — the start the
//! plain driver would have taken — and returns that run, with a second
//! record ([`super::provider::rerun_record`]) saying why. A default, refused
//! or failed proposal already started from the deterministic guess, so its
//! `SCF_NO_CONV` is the plain driver's and propagates unchanged; so does
//! every other error, from either run.
//!
//! With a provider that *is* the deterministic default for the configured
//! guess, the density is bit for bit the one [`super::seed`] gives, and so
//! is the whole run.
//!
//! # What is not here
//!
//! - **The model and X2C drivers.** Their guesses are fixed by their own
//!   Hamiltonians; no provider reaches them.
//! - **A comparison of two converged runs.** See
//!   [`super::provider`]'s "What is not here".

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::{DecisionRecord, Outcome};
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::dense::Matrix;

use super::provider::{Guess, GuessInputs, InitialGuessProvider, recorded, rerun_record};
use super::seed;
use crate::driver::{Prepared, ScfSettings, diagonalize, prepare};
use crate::fock::FockContribution;
use crate::rhf::RhfResult;
use crate::rohf::{Convention, RohfResult};
use crate::stability::{self, StabilityMode};
use crate::uhf::{DiisMode, UhfResult};

mod reference;
pub use reference::ReferenceOrbitals;

/// A converged state and the decisions its start was taken by: one record,
/// or two when the accepted proposal's run did not converge and the
/// deterministic start was run in its place.
#[derive(Debug, Clone)]
pub struct Guided<T> {
    /// The state, as the plain driver returns it.
    pub result: T,
    /// The decision records, in the order taken.
    pub records: Vec<DecisionRecord>,
}

/// What a guess is built from, out of a driver's preparation.
fn guess_inputs<'a>(
    mol: &'a Molecule,
    basis: &'a BasisSet,
    engine: &'a dyn IntegralEngine,
    prep: &'a Prepared,
    occ: Occupation,
) -> GuessInputs<'a> {
    GuessInputs {
        mol,
        basis,
        engine,
        h_core: &prep.h_core,
        overlap: &prep.overlap,
        x: &prep.x,
        occ,
    }
}

fn accepted(record: &DecisionRecord) -> bool {
    matches!(record.outcome, Outcome::Accepted)
}

/// `rhf::run_with`, started from `provider`'s density.
///
/// # Errors
/// As `rhf::run_with`; a cancellation from the provider or its check.
pub fn rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    contribution: Option<&dyn FockContribution>,
    provider: &dyn InitialGuessProvider,
) -> Result<Guided<RhfResult>> {
    let ctx = ctx.child("scf");
    let n_occ = mol.n_occupied_closed_shell()?;
    let prep = prepare(&ctx, mol, basis, engine, settings, n_occ)?;
    if contribution.is_none() && settings.stability.mode != StabilityMode::Off {
        stability::admit_analysis(
            &ctx,
            prep.nbf,
            prep.x.cols(),
            stability::Determinant::Restricted { occupied: n_occ },
            settings.stability.classes,
        )?;
    }
    let occ = mol.occupation()?;
    let (guess, record) = recorded(
        &ctx,
        provider,
        settings.guess,
        &guess_inputs(mol, basis, engine, &prep, occ),
    )?
    .into_parts();
    let total = |guess: &Guess| guess.alpha.axpy(1.0, &guess.beta);
    let density = total(&guess)?;
    match crate::rhf::iterate(&ctx, prep, density, n_occ, settings, contribution) {
        Err(error @ QError::ScfNoConvergence { .. }) if accepted(&record) => {
            // The first preparation went with the failed iteration (RHF hands
            // its integrals on to the result); the rerun prepares again,
            // exactly as the plain driver would.
            let prep = prepare(&ctx, mol, basis, engine, settings, n_occ)?;
            let inputs = guess_inputs(mol, basis, engine, &prep, occ);
            let default = seed(&ctx, settings.guess, &inputs)?;
            let second = rerun_record(&record, &inputs, &default, &error);
            let density = total(&default)?;
            let result = crate::rhf::iterate(&ctx, prep, density, n_occ, settings, contribution)?;
            Ok(Guided {
                result,
                records: vec![record, second],
            })
        }
        outcome => outcome.map(|result| Guided {
            result,
            records: vec![record],
        }),
    }
}

/// `uhf::run_with`, started from `provider`'s densities.
///
/// # Errors
/// As `uhf::run_with`; a cancellation from the provider or its check.
pub fn uhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    contribution: Option<&dyn FockContribution>,
    provider: &dyn InitialGuessProvider,
) -> Result<Guided<UhfResult>> {
    let ctx = ctx.child("uhf");
    let occ = mol.occupation()?;
    let prep = prepare(&ctx, mol, basis, engine, settings, occ.alpha)?;
    if contribution.is_none() && settings.stability.mode != StabilityMode::Off {
        stability::admit_analysis(
            &ctx,
            prep.nbf,
            prep.x.cols(),
            stability::Determinant::Unrestricted {
                alpha: occ.alpha,
                beta: occ.beta,
            },
            settings.stability.classes,
        )?;
    }
    let inputs = guess_inputs(mol, basis, engine, &prep, occ);
    let (guess, record) = recorded(&ctx, provider, settings.guess, &inputs)?.into_parts();
    let run = |guess: Guess| {
        crate::uhf::iterate(
            &ctx,
            &prep,
            [guess.alpha, guess.beta],
            occ,
            settings,
            contribution,
            DiisMode::Independent,
        )
    };
    finish(run(guess), record, |record, error| {
        let default = seed(&ctx, settings.guess, &inputs)?;
        let second = rerun_record(record, &inputs, &default, error);
        Ok((run(default)?, second))
    })
}

/// `rohf::run`, started from `provider`'s densities.
///
/// # Errors
/// As `rohf::run`; a cancellation from the provider or its check.
pub fn rohf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    provider: &dyn InitialGuessProvider,
) -> Result<Guided<RohfResult>> {
    let ctx = ctx.child("rohf");
    let occ = mol.occupation()?;
    let prep = prepare(&ctx, mol, basis, engine, settings, occ.alpha)?;
    if settings.stability.mode != StabilityMode::Off {
        stability::admit_analysis(
            &ctx,
            prep.nbf,
            prep.x.cols(),
            stability::Determinant::RestrictedOpen {
                alpha: occ.alpha,
                beta: occ.beta,
            },
            settings.stability.classes,
        )?;
    }
    let inputs = guess_inputs(mol, basis, engine, &prep, occ);
    let (guess, record) = recorded(&ctx, provider, settings.guess, &inputs)?.into_parts();
    let start = |ctx: &Ctx| -> Result<Matrix<f64>> {
        let (_, coefficients) = diagonalize(ctx, &prep.h_core, &prep.x)?;
        Ok(coefficients)
    };
    let run = |guess: Guess| {
        crate::rohf::iterate(
            &ctx,
            &prep,
            [guess.alpha, guess.beta],
            start(&ctx)?,
            occ,
            settings,
            Convention::default(),
        )
    };
    finish(run(guess), record, |record, error| {
        let default = seed(&ctx, settings.guess, &inputs)?;
        let second = rerun_record(record, &inputs, &default, error);
        Ok((run(default)?, second))
    })
}

/// The first run's outcome, or the rerun's after an accepted proposal's
/// `SCF_NO_CONV`.
fn finish<T>(
    first: Result<T>,
    record: DecisionRecord,
    rerun: impl FnOnce(&DecisionRecord, &QError) -> Result<(T, DecisionRecord)>,
) -> Result<Guided<T>> {
    match first {
        Err(error @ QError::ScfNoConvergence { .. }) if accepted(&record) => {
            let (result, second) = rerun(&record, &error)?;
            Ok(Guided {
                result,
                records: vec![record, second],
            })
        }
        outcome => outcome.map(|result| Guided {
            result,
            records: vec![record],
        }),
    }
}

#[cfg(test)]
mod tests;
