//! Stationary extended-envelope HF gradients using the existing contractions.
//! All calls assume a smooth full-rank stationary branch, not global stability.
//! Directions solve their own accepted mesh; full gradients share one finest
//! mesh and return no partial vector. No mesh/DIIS iteration is differentiated.

use super::{Envelope, Evaluation};
use crate::grad::autodiff::analytic_model::{
    self as rhf, Assembly, ModelDirectionalDerivative, ModelGradient,
};
use crate::{
    model::{self, Rohf, Uhf},
    rohf::Convention,
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic};
use qemicore_mol::Molecule;

/// Explicit radial envelope and independently required value/derivative gates.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    /// Declared exponent-ratio and scaled-distance bounds.
    pub envelope: Envelope,
    /// Value/derivative tolerances and allowed radial rounds.
    pub radial: analytic::DirectionalSettings,
}

impl Settings {
    fn assembly(self, ctx: &Ctx) -> Result<Assembly> {
        ctx.check_cancelled()?;
        self.envelope.validate()?;
        Ok(Assembly::Extended(self.envelope, self.radial))
    }
    fn spin(self) -> model::Settings {
        model::Settings {
            convergence: 1e-11,
            max_iterations: 256,
            radial: analytic::wide::Settings {
                tolerance: self.radial.value.tolerance,
                max_rounds: self.radial.value.max_rounds,
            },
            ..model::Settings::default()
        }
    }
    fn wrap<R>(self, result: R) -> Evaluation<R> {
        Evaluation {
            envelope: self.envelope,
            result,
        }
    }
}

/// RHF directional energy derivative on its actual accepted Hamiltonian.
/// Uses existing 1e-11 stationarity, 200-iteration and 1e-8 Ha consistency gates.
///
/// # Errors
/// Refuses invalid domains/seeds, nonconvergence, projected rank, mismatched
/// Hamiltonians/reports, failed reconstruction, memory exhaustion or cancellation.
pub fn rhf_directional(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: Settings,
) -> Result<Evaluation<ModelDirectionalDerivative>> {
    let result = rhf::directional_impl(ctx, mol, basis, sites, direction, settings.assembly(ctx)?)?;
    Ok(settings.wrap(result))
}

/// Full RHF Cartesian gradient sharing one native finest-mesh reference.
///
/// # Errors
/// Inherits [`rhf_directional`]; no partial gradient on any component failure.
pub fn rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<Evaluation<ModelGradient>> {
    let result = rhf::gradient_impl(ctx, mol, basis, sites, settings.assembly(ctx)?)?;
    Ok(settings.wrap(result))
}

/// UHF directional energy derivative, with retained native reference/report owners.
/// Spin SCF uses 1e-11 stationarity and at most 256 iterations.
///
/// # Errors
/// Inherits [`rhf_directional`]; also refuses inconsistent occupied spin densities.
pub fn uhf_directional<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: Settings,
) -> Result<Evaluation<model::gradient::Directional<'ctx, Uhf<'ctx>>>> {
    let result = model::gradient::directional(
        ctx,
        mol,
        basis,
        sites,
        direction,
        settings.assembly(ctx)?,
        |terms| model::solve_uhf(ctx, mol, basis, settings.spin(), || Ok(terms)),
    )?;
    Ok(settings.wrap(result))
}

/// ROHF directional derivative using its physical shared-orbital multiplier.
///
/// # Errors
/// Inherits [`uhf_directional`] and either native ROHF convention's guards.
pub fn rohf_directional<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: Settings,
    convention: Convention,
) -> Result<Evaluation<model::gradient::Directional<'ctx, Rohf<'ctx>>>> {
    let result = model::gradient::directional(
        ctx,
        mol,
        basis,
        sites,
        direction,
        settings.assembly(ctx)?,
        |terms| model::solve_rohf(ctx, mol, basis, settings.spin(), convention, || Ok(terms)),
    )?;
    Ok(settings.wrap(result))
}

/// Full UHF Cartesian gradient with one finest-mesh reference and live owners.
///
/// # Errors
/// Inherits [`uhf_directional`]; no partial result on later failure/cancellation.
pub fn uhf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<Evaluation<model::gradient::Gradient<'ctx, Uhf<'ctx>>>> {
    let result =
        model::gradient::gradient(ctx, mol, basis, sites, settings.assembly(ctx)?, |terms| {
            model::solve_uhf(ctx, mol, basis, settings.spin(), || Ok(terms))
        })?;
    Ok(settings.wrap(result))
}

/// Full ROHF Cartesian gradient with the physical spin Pulay contraction.
///
/// # Errors
/// Inherits [`rohf_directional`]; every component must match the common reference.
pub fn rohf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    convention: Convention,
) -> Result<Evaluation<model::gradient::Gradient<'ctx, Rohf<'ctx>>>> {
    let result =
        model::gradient::gradient(ctx, mol, basis, sites, settings.assembly(ctx)?, |terms| {
            model::solve_rohf(ctx, mol, basis, settings.spin(), convention, || Ok(terms))
        })?;
    Ok(settings.wrap(result))
}
