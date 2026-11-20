//! Explicit extended-envelope RHF/UHF/ROHF and stationary model derivatives.
//!
//! Reuses the existing native supplied-Hamiltonian solvers. Physical atoms,
//! effective-charge bookkeeping, occupation and solver guards are unchanged.
//! No physical ECP pairing, accuracy or ordinary-job support is implied, and no
//! solve analyses stability; [`stability`] examines a converged reference on request.
//! The envelope is retained separately from the existing SCF threshold controls.

use super::{Rohf, Uhf};
use crate::rhf::analytic_model::{self, ModelRhfResult};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

pub use analytic::extended::Envelope;
pub mod gradient;
pub mod stability;

/// Existing solver thresholds plus explicit native radial coverage.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    /// Ordinary model SCF controls; radial thresholds/rounds use the extended mesh.
    pub scf: super::Settings,
    /// Numerical domain and mesh coverage, not a physical accuracy target.
    pub envelope: Envelope,
}

/// An explicit envelope and the original native result/ownership contract.
/// Spin references and spin-gradient report owners remain live through drop.
/// RHF outputs retain their existing caller-owned result convention.
#[derive(Debug)]
pub struct Evaluation<R> {
    /// Actual requested numerical envelope; not silently replaced by defaults.
    pub envelope: Envelope,
    /// Native energy/derivative result, including full radial reports.
    pub result: R,
}

impl Settings {
    pub(super) fn radial(self) -> analytic::Settings {
        analytic::Settings {
            tolerance: self.scf.radial.tolerance,
            max_rounds: self.scf.radial.max_rounds,
        }
    }
    pub(super) fn validate(self, ctx: &Ctx) -> Result<()> {
        ctx.check_cancelled()?;
        self.envelope.validate()?;
        crate::rhf::validate_model_settings(self.scf.scf_controls())
    }
}

/// Solve closed-shell native model RHF on the explicitly declared envelope.
/// Admits the existing 16 MiB solver region plus actual scalar-sized radial work.
///
/// # Errors
/// Inherits native integral/refinement, occupation, SCF, memory and cancellation
/// refusals. No partially converged reference or physical ECP certificate.
pub fn run_rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<Evaluation<ModelRhfResult>> {
    run_rhf_in_field(ctx, mol, basis, sites, settings, [0.0; 3])
}

/// [`run_rhf`] in a uniform electric field `field` (atomic units, potential
/// from the coordinate origin, the effective ions' `−Z_eff F·R` in the ion
/// repulsion): what a finite-field property differences. A zero field is
/// [`run_rhf`] bitwise.
///
/// # Errors
/// As [`run_rhf`]; a nonfinite field is refused.
pub fn run_rhf_in_field(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    field: [f64; 3],
) -> Result<Evaluation<ModelRhfResult>> {
    settings.validate(ctx)?;
    let model = {
        let _memory = Reservation::new(ctx, crate::rhf::MODEL_WORKSPACE_BYTES)?;
        super::with_field(
            ctx,
            mol,
            basis,
            analytic::extended::terms(
                ctx,
                mol,
                basis,
                sites,
                settings.envelope,
                settings.radial(),
            )?,
            field,
        )?
    };
    let result = analytic_model::solve(ctx, mol, basis, model, settings.scf.scf_controls())?;
    Ok(Evaluation {
        envelope: settings.envelope,
        result,
    })
}

/// Solve valence UHF, retaining the existing 8 MiB reference owner through drop.
/// Zero beta occupation, coupled-spin DIIS and existing core guesses are unchanged.
///
/// # Errors
/// Inherits [`run_rhf`] with native UHF occupation/rank/stationarity guards.
pub fn run_uhf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<Evaluation<Uhf<'ctx>>> {
    run_uhf_in_field(ctx, mol, basis, sites, settings, [0.0; 3])
}

/// [`run_uhf`] in a uniform electric field, as [`run_rhf_in_field`].
///
/// # Errors
/// As [`run_uhf`]; a nonfinite field is refused.
pub fn run_uhf_in_field<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    field: [f64; 3],
) -> Result<Evaluation<Uhf<'ctx>>> {
    settings.validate(ctx)?;
    let result = super::solve_uhf(ctx, mol, basis, settings.scf, || {
        super::with_field(
            ctx,
            mol,
            basis,
            analytic::extended::terms(
                ctx,
                mol,
                basis,
                sites,
                settings.envelope,
                settings.radial(),
            )?,
            field,
        )
    })?;
    Ok(Evaluation {
        envelope: settings.envelope,
        result,
    })
}

/// Solve shared-orbital valence ROHF with either native diagonal convention.
/// The reference retains its existing admission and physical spin bookkeeping.
///
/// # Errors
/// Inherits [`run_uhf`] and native ROHF stationarity/occupation guards.
pub fn run_rohf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    convention: crate::rohf::Convention,
) -> Result<Evaluation<Rohf<'ctx>>> {
    run_rohf_in_field(ctx, mol, basis, sites, settings, convention, [0.0; 3])
}

/// [`run_rohf`] in a uniform electric field, as [`run_rhf_in_field`].
///
/// # Errors
/// As [`run_rohf`]; a nonfinite field is refused.
pub fn run_rohf_in_field<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    convention: crate::rohf::Convention,
    field: [f64; 3],
) -> Result<Evaluation<Rohf<'ctx>>> {
    settings.validate(ctx)?;
    let result = super::solve_rohf(ctx, mol, basis, settings.scf, convention, || {
        super::with_field(
            ctx,
            mol,
            basis,
            analytic::extended::terms(
                ctx,
                mol,
                basis,
                sites,
                settings.envelope,
                settings.radial(),
            )?,
            field,
        )
    })?;
    Ok(Evaluation {
        envelope: settings.envelope,
        result,
    })
}

/// Solve ROHF from a caller-supplied complete initial orbital frame.
///
/// Rows follow the target basis's AO order; columns follow the usual
/// closed/open/virtual occupation order. The frame must already satisfy
/// `C^T S C = I` to 1e-8;
/// no transport, rotation, normalization or core-guess fallback is inferred.
/// Reuses the unchanged native iteration and existing 16 MiB scratch/8 MiB
/// retained-reference admission plus integral work. The result retains the
/// initial frame's fingerprint through [`Rohf::initial_orbitals_hash`].
/// This can initialize nearby reconvergence, but is not maximum-overlap
/// occupation locking, guaranteed root following, stability or a ground state.
/// Ordinary [`run_rohf`] and gradient/job defaults remain core guesses.
///
/// # Errors
/// Inherits [`run_rohf`]. Additionally refuses nonfinite, nonsquare, incomplete,
/// projected-rank or nonorthonormal initial frames; all owners refund on error.
pub fn run_rohf_with_guess<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    convention: crate::rohf::Convention,
    initial: &qemicore_tensor::dense::Matrix<f64>,
) -> Result<Evaluation<Rohf<'ctx>>> {
    settings.validate(ctx)?;
    let result = super::solve_rohf_with_guess(
        ctx,
        mol,
        basis,
        settings.scf,
        convention,
        Some(initial),
        || analytic::extended::terms(ctx, mol, basis, sites, settings.envelope, settings.radial()),
    )?;
    Ok(Evaluation {
        envelope: settings.envelope,
        result,
    })
}

#[cfg(test)]
mod tests;
