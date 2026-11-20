//! Density-fitted RHF forward-AD gradient proof.
//!
//! [`super::gradient`] differentiates the exact Hamiltonian and refuses, by
//! construction, to be handed a fitted reference. This is the same argument
//! for the fitted one: the converged `P` and `W` of a density-fitted RHF are
//! held fixed, and so are the fit coefficients, because the fitted energy is
//! stationary in them as well
//! ([`qemicore_ints::autodiff::fitted`]). What is differentiated is the energy
//! the density-fitted Fock build actually minimized, so the result is the
//! gradient of that Hamiltonian and differs from the dense gradient by the
//! fitting error.
//!
//! The assumptions of [`super`] carry over: a smooth isolated stationary
//! branch and constant overlap rank, neither certified here. The fit adds one
//! of its own, constant metric rank, and a metric that has already lost a
//! direction is refused. Fitted `S′/h′/F′` for a response solve, fitted
//! Hessians, and open-shell, Kohn–Sham or model/ECP fitted gradients are not
//! provided. No workflow dispatches to this path.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::autodiff::fitted::{Contraction, metric_floor, validate_auxiliary};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Molecule;

use crate::driver::{FittingInfo, FockBuild};

/// Largest admitted difference, in Ha, between the fitted Lagrangian value
/// with `W:S` added back and the energy the fitted SCF reported.
///
/// The two are the same Hamiltonian reached through different arithmetic: the
/// SCF contracts `B = M J^{-1/2}`, the contraction the inverse metric itself.
/// A larger difference means they were not fitted over the same set.
pub const ENERGY_TOLERANCE: f64 = 1e-8;

/// A fitted gradient with the fit it belongs to.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedGradient {
    /// `dE/dR` of the density-fitted RHF energy in Ha/Bohr, atom order and
    /// x/y/z order within each atom.
    pub gradient: Vec<[f64; 3]>,
    /// Total energy of the fitted reference the gradient was taken at, in Ha.
    pub energy_total: f64,
    /// The fit the reference converged on. Its `error_estimate` is the
    /// heuristic energy budget of the fit, not a bound on how far this
    /// gradient is from the dense one.
    pub fitting: FittingInfo,
    /// Lowest eigenvalue of the auxiliary metric over its largest diagonal
    /// element. A conditioning measurement, not an error bar; see
    /// [`qemicore_ints::autodiff::fitted::MIN_METRIC_EIGENVALUE`].
    pub metric_floor: f64,
    /// Absolute difference in Ha between the contraction's reconstructed
    /// energy and the SCF energy; values above [`ENERGY_TOLERANCE`] are
    /// refused. A consistency check, not a derivative error bound.
    pub energy_consistency_change: f64,
}

/// Compute a small-system density-fitted closed-shell RHF gradient using
/// native dual three- and two-centre kernels.
///
/// Runs its own tight, zero-field, core-guess native RHF reference with the
/// Fock build fitted over the library set `auxiliary`, exactly as
/// [`FockBuild::DensityFitted`] resolves it, then one dual pass per nuclear
/// coordinate against fixed `P`, `W` and fit coefficients. The dual passes are
/// unscreened and nothing of size `naux·nbf²` is held at dual width.
///
/// # Errors
/// Before the SCF it refuses the orbital domains outside
/// [`qemicore_ints::autodiff::validate`], an unknown auxiliary set or one
/// that does not cover the molecule, the auxiliary domains outside
/// [`validate_auxiliary`], and, as `Unsupported`, the metrics
/// [`metric_floor`] refuses: one that loses a direction to the fit's
/// threshold and one below the conditioning floor of the contraction. Both
/// depend on the geometry and the set alone. The SCF refuses open shells.
/// After it, an overlap-projected reference and a reference whose own report
/// says its fit dropped a direction are `Unsupported`, and a reconstructed
/// energy further than [`ENERGY_TOLERANCE`] from the SCF's is `Numeric`.
/// Propagates SCF failure, cancellation and memory admission. It does not
/// certify RHF stability.
pub fn gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    auxiliary: &'static str,
) -> Result<FittedGradient> {
    ctx.check_cancelled()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    // The set the fitted Fock build will resolve from the same name.
    let fitting_set = BasisSet::build(auxiliary, mol)?;
    validate_auxiliary(mol, &fitting_set)?;
    // Neither metric refusal needs a density, so neither waits for one.
    metric_floor(ctx, mol, &fitting_set)?;
    let reference = crate::rhf::run(
        ctx,
        mol,
        basis,
        &MdEngine,
        crate::ScfSettings {
            fock: FockBuild::DensityFitted { auxiliary },
            ..super::settings()
        },
    )?;
    super::require_full_rank(&reference, basis)?;
    let fitting = reference.fitting.ok_or_else(|| QError::Numeric {
        operation: "fitted RHF AD gradient".into(),
        message: "the fitted reference did not report its fit".into(),
    })?;
    require_complete_fit(&fitting)?;

    let w = super::super::analytic::energy_weighted_density(&reference);
    let contraction = Contraction::new(ctx, mol, basis, &fitting_set, &reference.density, &w)?;
    let overlap = MdEngine.one_electron(
        ctx,
        mol,
        basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    let pulay = crate::driver::trace_product(&w, &overlap);
    let mut direction = vec![[0.0; 3]; mol.len()];
    let mut gradient = vec![[0.0; 3]; mol.len()];
    let mut energy_consistency_change = 0.0_f64;
    for (atom, components) in gradient.iter_mut().enumerate() {
        for (axis, component) in components.iter_mut().enumerate() {
            direction[atom][axis] = 1.0;
            let pass = contraction.lagrangian(ctx, &direction)?;
            direction[atom][axis] = 0.0;
            // The value does not depend on the seed; it is checked on every
            // pass because every pass is contracted against the same fit.
            let change = (pass.value + pulay - reference.energy_total).abs();
            if !change.is_finite() || change > ENERGY_TOLERANCE {
                return Err(QError::Numeric {
                    operation: "fitted RHF AD gradient energy consistency".into(),
                    message: format!(
                        "the fitted contraction differs from the fitted SCF by {change:e} Ha"
                    ),
                });
            }
            energy_consistency_change = energy_consistency_change.max(change);
            *component = pass.derivative;
        }
    }
    ctx.check_cancelled()?;
    Ok(FittedGradient {
        gradient,
        energy_total: reference.energy_total,
        fitting,
        metric_floor: contraction.metric_floor(),
        energy_consistency_change,
    })
}

// The SCF's own account of the fit. `metric_floor` has already applied the
// same rule to the metric it built; this is the cross-check on what the
// reference actually used.
fn require_complete_fit(fitting: &FittingInfo) -> Result<()> {
    if fitting.naux != fitting.naux_offered {
        return Err(QError::Unsupported {
            what: format!(
                "fitted AD gradient on a rank-truncated auxiliary metric \
                 ({} of {} functions of {} kept)",
                fitting.naux, fitting.naux_offered, fitting.auxiliary
            ),
            hint: Some(
                "the fitted energy then carries a metric projector whose derivative is not \
                 formed; use an auxiliary set that is linearly independent at this geometry"
                    .into(),
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
