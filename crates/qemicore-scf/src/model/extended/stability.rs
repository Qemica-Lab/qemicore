//! Opt-in orbital-Hessian evidence for a converged model reference: the
//! extended-envelope (LANL2DZ) model and, since 2026-10-27, the general (def2)
//! model of [`super::super::general`], whose results are the same types.
//!
//! The model attraction — local and semilocal projector terms together — is a
//! fixed one-electron matrix, so the orbital Hessian of a model RHF/UHF/ROHF
//! energy is the ordinary Hartree–Fock one with that matrix inside the Fock
//! operator. The analyses are therefore those of [`crate::x2c::stability`],
//! which are the ordinary drivers' own; only the preparation differs. Here it
//! reuses the complete model Hamiltonian the reference retained, so no radial
//! quadrature is repeated and the operator probed is exactly the one that was
//! converged.
//!
//! The eigenvalues are curvatures of the valence model energy at the returned
//! determinant. They are not a ground-state or global-minimum certificate, say
//! nothing about the frozen core or the transferability of the potential, and
//! a negative one is reported, never followed. Valence Kohn–Sham references
//! are not accepted: every kernel here is the Hartree–Fock one.

use super::{Rohf, Settings, Uhf};
use crate::{
    driver::{Prepared, prepare_model},
    rhf::analytic_model::ModelRhfResult,
    stability::{Report, StabilitySettings},
    x2c::stability::{closed, restricted_open, unrestricted, validate},
};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::relativistic::ecp::LocalTerms;
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

pub use crate::x2c::stability::ENERGY_CONSISTENCY;

/// Scratch reserved while the dense two-electron integrals are rebuilt and
/// probed: the solver class the SCF itself held and has released.
pub const WORKSPACE_BYTES: u64 = crate::rhf::MODEL_WORKSPACE_BYTES;

const FIELD: &str = "scf.model.stability";

/// Analyse a converged model RHF reference: real, spin, complex and spin-flip.
///
/// `settings` are the controls the reference was solved with; a closed-shell
/// model result does not retain them. Only the overlap cutoff is read, and the
/// envelope not at all — the retained Hamiltonian already is the model.
///
/// # Errors
/// Requires `StabilityMode::Check`, a finite non-negative threshold, a
/// positive finite tolerance and at least one Davidson iteration; `Follow` is
/// refused by name, and so is `spin_flip` without `real`: on a closed shell
/// the two answer the non-collinear question together (see
/// [`crate::x2c::stability::rhf`]).
/// Requires the molecule and basis of the reference, and refuses when the
/// rebuilt energy differs from it by more than [`ENERGY_CONSISTENCY`].
/// Reserves [`WORKSPACE_BYTES`], released on every return; propagates
/// integral, memory and cancellation failures.
pub fn rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    state: &ModelRhfResult,
    settings: Settings,
    stability: StabilitySettings,
) -> Result<Report> {
    ctx.check_cancelled()?;
    validate(stability, FIELD)?;
    crate::x2c::stability::closed_classes(stability, FIELD)?;
    let occupied = state.model.hamiltonian.occupation;
    if occupied.alpha != state.scf.n_occupied || occupied.beta != state.scf.n_occupied {
        return Err(reference(
            "the RHF reference is not its model's closed shell",
        ));
    }
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let stage = ctx.stage("scf/model/stability");
    let prep = prepare(
        stage.ctx(),
        mol,
        basis,
        settings.scf,
        &state.model.hamiltonian,
    )?;
    closed(
        stage.ctx(),
        &prep,
        &state.scf.density,
        &state.scf.coefficients,
        state.scf.n_occupied,
        state.scf.energy_total,
        stability,
        FIELD,
    )
}

/// Analyse a converged valence UHF reference: real, complex and spin-flip.
///
/// # Errors
/// As [`rhf`], with the controls the reference itself retains.
pub fn uhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    state: &Uhf<'_>,
    stability: StabilitySettings,
) -> Result<Report> {
    ctx.check_cancelled()?;
    validate(stability, FIELD)?;
    let (alpha, beta) = (state.alpha(), state.beta());
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let stage = ctx.stage("scf/model/stability");
    let prep = prepare(
        stage.ctx(),
        mol,
        basis,
        state.settings(),
        &state.model().hamiltonian,
    )?;
    unrestricted(
        stage.ctx(),
        &prep,
        [&alpha.density, &beta.density],
        [&alpha.coefficients, &beta.coefficients],
        [alpha.n_occupied, beta.n_occupied],
        state.energy_total(),
        stability,
        FIELD,
    )
}

/// Analyse a converged valence ROHF reference: real, complex and spin-flip.
///
/// Independent of the effective-Fock diagonal convention, and of whether the
/// reference started from the core guess or a supplied frame.
///
/// # Errors
/// As [`rhf`], with the controls the reference itself retains.
pub fn rohf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    state: &Rohf<'_>,
    stability: StabilitySettings,
) -> Result<Report> {
    ctx.check_cancelled()?;
    validate(stability, FIELD)?;
    let occupied = state.occupation();
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let stage = ctx.stage("scf/model/stability");
    let prep = prepare(
        stage.ctx(),
        mol,
        basis,
        state.settings(),
        &state.model().hamiltonian,
    )?;
    restricted_open(
        stage.ctx(),
        &prep,
        [state.density_alpha(), state.density_beta()],
        state.coefficients(),
        [occupied.alpha, occupied.beta],
        state.energy_total(),
        stability,
        FIELD,
    )
}

/// The reference's own operators: kinetic energy, the retained model
/// attraction and ion repulsion, and dense native integrals.
fn prepare(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: crate::model::Settings,
    model: &LocalTerms,
) -> Result<Prepared> {
    if model.attraction.rows() != basis.n_functions() {
        return Err(reference(
            "the basis must be the one the reference was converged in",
        ));
    }
    prepare_model(ctx, mol, basis, crate::model::scf_settings(settings), model)
}

fn reference(message: &str) -> QError {
    QError::InvalidInput {
        field: FIELD.into(),
        message: message.into(),
    }
}
