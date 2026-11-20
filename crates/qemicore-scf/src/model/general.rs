//! Valence RHF/UHF/ROHF on the general semilocal ECP model (s–f projectors,
//! no envelope), and their stationary Cartesian gradients.
//!
//! The complete valence attraction `−Σ_A Z_eff,A/r_A + Σ_C U_C`, the
//! effective-charge ion repulsion and the valence occupation come from
//! [`general::terms`] and enter the same supplied-Hamiltonian solvers as the
//! envelope-bounded routes ([`super::extended`]): core guess, dense native
//! ERIs, ordinary DIIS (coupled-spin for UHF), no stability analysis or
//! rescue. Physical atoms and the molecular charge are never rewritten.
//!
//! Gradients differentiate [`general::directional_terms`] along each of the
//! `3N` Cartesian directions for the model attraction and effective-ion
//! repulsion, and take the kinetic, two-electron and Pulay terms from the
//! ordinary analytic derivative integrals
//! (`super::gradient::ordinary`): no dual-number envelope. All directions
//! must accept the radial panels of the first one; a centre that needs a
//! further refinement round for one direction only changes the value report
//! and is refused as a component mismatch rather than mixed. The previous
//! dual-number assembly of the same gradients is kept as a test cross-check
//! (they agree to 1.5e-14 Ha/Bohr on HI and HI⁺).
//!
//! # Quadrature reports in the shared result types
//!
//! The solvers and the workflow carry radial diagnostics as
//! [`analytic::Refinement`] rows. The general evaluator measures one
//! site-level change (largest elementwise difference between the 16- and the
//! 24-point panel rules), so each row holds: `radial_order` = accepted fine
//! radial nodes of the centre, `comparison_order` = the coarse nodes on the
//! same panels, and `net` = `term_sum` = that site change with no per-term
//! split (`terms` empty). The row is a numerical diagnostic, not an error
//! bound.
//!
//! # What is not here
//!
//! Kohn–Sham, which is [`super::ks::general`] (the same terms under a
//! supplied exchange-correlation contribution), response, polarizabilities,
//! frequencies, stability analysis, correlated methods and any physical
//! accuracy certificate. The workflow analyses these references with the
//! shared model stability analysis ([`super::extended::stability`]) and
//! solves their static polarizability with the shared coupled-perturbed
//! solvers; neither lives here.

use super::{Rohf, Uhf, gradient::contraction::Reference};
#[cfg(test)]
use crate::grad::autodiff::analytic_model::Assembly;
use crate::grad::autodiff::analytic_model::ModelGradient;
use crate::rhf::analytic_model::{self as model_rhf, ModelRhfResult};
use crate::rohf::Convention;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic, general};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Coarse/fine Gauss–Legendre points per panel of [`general`] (16 and 24).
const COARSE_POINTS: usize = 16;
const FINE_POINTS: usize = 24;

/// Where the energy iterations start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Guess {
    /// The core Hamiltonian's orbitals (the default, as on every model route).
    #[default]
    Core,
    /// Superposed spherical valence atoms of the model
    /// ([`crate::guess::sad::valence`]): each element converged under its own
    /// ECP with its valence ground configuration.
    Sad,
}

/// Ordinary model SCF controls plus the general radial quadrature controls.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    /// Convergence, iteration, overlap-rank and DIIS controls; the `radial`
    /// field of this struct is not read by this route.
    pub scf: super::Settings,
    /// General-evaluator panel tolerance and refinement rounds.
    pub quadrature: general::Settings,
    /// Starting point of the energy iterations. Gradients always start from
    /// the core guess (their references are converged to 1e-11 either way).
    pub guess: Guess,
}

impl Settings {
    pub(crate) fn validate(self, ctx: &Ctx) -> Result<()> {
        ctx.check_cancelled()?;
        crate::rhf::validate_model_settings(self.scf.scf_controls())
    }

    /// The valence guess density, when asked for.
    pub(crate) fn initial(
        self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
    ) -> Result<Option<qemicore_tensor::dense::Matrix<f64>>> {
        match self.guess {
            Guess::Core => Ok(None),
            Guess::Sad => Ok(Some(crate::guess::sad::valence::build(
                ctx,
                mol,
                basis,
                sites,
                self.quadrature,
            )?)),
        }
    }
}

/// One shared-result-type row per general quadrature report.
fn refinement(q: &general::SiteQuadrature, derivative: bool) -> analytic::Refinement {
    let changes = |change: f64| analytic::Changes {
        net: change,
        term_sum: change,
        terms: Vec::new(),
    };
    analytic::Refinement {
        atom: q.atom,
        radial_order: q.nodes,
        comparison_order: q.nodes / FINE_POINTS * COARSE_POINTS,
        value: changes(q.change),
        derivative: derivative.then(|| changes(q.derivative_change)),
    }
}

/// General terms in the bundle the shared model solvers consume.
pub(crate) fn terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: general::Settings,
) -> Result<analytic::Terms> {
    let got = general::terms(ctx, mol, basis, sites, settings)?;
    Ok(analytic::Terms {
        refinement: got
            .quadrature
            .iter()
            .map(|q| refinement(q, false))
            .collect(),
        hamiltonian: got.hamiltonian,
    })
}

/// General directional terms in the bundle the shared contractions consume.
pub(crate) fn directional_terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: general::Settings,
) -> Result<analytic::DirectionalTerms> {
    let got = general::directional_terms(ctx, mol, basis, sites, direction, settings)?;
    Ok(analytic::DirectionalTerms {
        refinement: got.quadrature.iter().map(|q| refinement(q, true)).collect(),
        hamiltonian: got.hamiltonian,
    })
}

/// Closed-shell valence RHF on the general model.
///
/// # Errors
/// Inherits [`general::terms`] (domain, quadrature and memory refusals) and
/// the native model RHF occupation, convergence and cancellation refusals.
pub fn run_rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<ModelRhfResult> {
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
) -> Result<ModelRhfResult> {
    settings.validate(ctx)?;
    let initial = settings.initial(ctx, mol, basis, sites)?;
    let model = {
        let _memory = Reservation::new(ctx, crate::rhf::MODEL_WORKSPACE_BYTES)?;
        super::with_field(
            ctx,
            mol,
            basis,
            terms(ctx, mol, basis, sites, settings.quadrature)?,
            field,
        )?
    };
    if initial.is_none() {
        return model_rhf::solve(ctx, mol, basis, model, settings.scf.scf_controls());
    }
    let scf = crate::rhf::solve_model_hamiltonian_from(
        ctx,
        mol,
        basis,
        &model.hamiltonian,
        settings.scf.scf_controls(),
        initial.as_ref(),
    )?;
    Ok(ModelRhfResult { scf, model })
}

/// Valence UHF on the general model; an empty beta channel is supported.
///
/// # Errors
/// As [`run_rhf`], with the native UHF occupation and rank guards.
pub fn run_uhf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<Uhf<'ctx>> {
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
) -> Result<Uhf<'ctx>> {
    settings.validate(ctx)?;
    let initial = settings.initial(ctx, mol, basis, sites)?;
    super::solve_uhf_from(ctx, mol, basis, settings.scf, initial.as_ref(), || {
        super::with_field(
            ctx,
            mol,
            basis,
            terms(ctx, mol, basis, sites, settings.quadrature)?,
            field,
        )
    })
}

/// Shared-orbital valence ROHF on the general model, either convention.
///
/// # Errors
/// As [`run_uhf`], with the native ROHF guards.
pub fn run_rohf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    convention: Convention,
) -> Result<Rohf<'ctx>> {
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
    convention: Convention,
    field: [f64; 3],
) -> Result<Rohf<'ctx>> {
    settings.validate(ctx)?;
    let initial = settings.initial(ctx, mol, basis, sites)?;
    super::solve_rohf_start(
        ctx,
        mol,
        basis,
        settings.scf,
        convention,
        initial.as_ref().map(super::RohfStart::Density),
        || {
            super::with_field(
                ctx,
                mol,
                basis,
                terms(ctx, mol, basis, sites, settings.quadrature)?,
                field,
            )
        },
    )
}

/// Spin-SCF controls of the derivative references (as the extended route).
fn spin() -> super::Settings {
    super::Settings {
        convergence: 1e-11,
        max_iterations: 256,
        ..super::Settings::default()
    }
}

/// Full RHF Cartesian gradient on one common reference (convergence 1e-11,
/// at most 200 iterations, 1e-8 Ha energy-reconstruction gate), assembled
/// from the ordinary analytic derivative integrals and the general
/// directional model attraction (`super::gradient::ordinary`).
///
/// # Errors
/// Inherits [`run_rhf`] and [`general::directional_terms`]; refuses a
/// projected overlap rank and any direction whose accepted panels or value
/// report differ from the first. No partial gradient is returned.
pub fn gradient_rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    quadrature: general::Settings,
) -> Result<ModelGradient> {
    ctx.check_cancelled()?;
    let got = super::gradient::ordinary::gradient(ctx, mol, basis, sites, quadrature, |model| {
        Closed::solve(ctx, mol, basis, model)
    })?;
    Ok(ModelGradient {
        reference: got.reference.result,
        gradient: got.gradient,
        refinement: got.refinement,
        energy_consistency_change: got.energy_consistency_change,
    })
}

/// Full UHF Cartesian gradient (spin SCF to 1e-11, at most 256 iterations).
///
/// # Errors
/// As [`gradient_rhf`], with the native UHF guards.
pub fn gradient_uhf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    quadrature: general::Settings,
) -> Result<super::gradient::Gradient<'ctx, Uhf<'ctx>>> {
    ctx.check_cancelled()?;
    super::gradient::ordinary::gradient(ctx, mol, basis, sites, quadrature, |terms| {
        super::solve_uhf(ctx, mol, basis, spin(), || Ok(terms))
    })
}

/// Full ROHF Cartesian gradient with the physical spin Pulay contraction.
///
/// # Errors
/// As [`gradient_uhf`], with either ROHF convention's guards.
pub fn gradient_rohf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    quadrature: general::Settings,
    convention: Convention,
) -> Result<super::gradient::Gradient<'ctx, Rohf<'ctx>>> {
    ctx.check_cancelled()?;
    super::gradient::ordinary::gradient(ctx, mol, basis, sites, quadrature, |terms| {
        super::solve_rohf(ctx, mol, basis, spin(), convention, || Ok(terms))
    })
}

/// A closed-shell model RHF reference in the spin form the shared
/// contraction consumes (half the density in each spin).
struct Closed {
    result: ModelRhfResult,
    half: Matrix<f64>,
}

impl Closed {
    fn solve(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, model: analytic::Terms) -> Result<Self> {
        let result = model_rhf::solve(
            ctx,
            mol,
            basis,
            model,
            crate::rhf::ModelSettings {
                convergence: 1e-11,
                max_iterations: 200,
                ..crate::rhf::ModelSettings::default()
            },
        )?;
        let half = result.scf.density.axpy(-0.5, &result.scf.density)?;
        Ok(Self { result, half })
    }
}

impl Reference for Closed {
    fn terms(&self) -> &analytic::Terms {
        &self.result.model
    }
    fn energy(&self) -> f64 {
        self.result.scf.energy_total
    }
    fn spins(&self) -> [&Matrix<f64>; 2] {
        [&self.half, &self.half]
    }
    fn orbitals(&self) -> [(&Matrix<f64>, usize); 2] {
        let frame = (&self.result.scf.coefficients, self.result.scf.n_occupied);
        [frame, frame]
    }
    fn weighted(&self, _ctx: &Ctx, _mol: &Molecule, _basis: &BasisSet) -> Result<Matrix<f64>> {
        Ok(crate::grad::analytic::energy_weighted_density(
            &self.result.scf,
        ))
    }
}

/// The previous dual-number assembly of the same gradients (s/p/d, at most
/// 32 atoms, shells and AOs), kept as an independent cross-check.
#[cfg(test)]
pub(crate) mod dual {
    use super::*;

    pub(crate) fn gradient_rhf(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
        quadrature: general::Settings,
    ) -> Result<ModelGradient> {
        crate::grad::autodiff::analytic_model::gradient_impl(
            ctx,
            mol,
            basis,
            sites,
            Assembly::General(quadrature),
        )
    }

    pub(crate) fn gradient_uhf<'ctx>(
        ctx: &'ctx Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
        quadrature: general::Settings,
    ) -> Result<crate::model::gradient::Gradient<'ctx, Uhf<'ctx>>> {
        crate::model::gradient::gradient(
            ctx,
            mol,
            basis,
            sites,
            Assembly::General(quadrature),
            |terms| crate::model::solve_uhf(ctx, mol, basis, spin(), || Ok(terms)),
        )
    }

    pub(crate) fn gradient_rohf<'ctx>(
        ctx: &'ctx Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
        quadrature: general::Settings,
        convention: Convention,
    ) -> Result<crate::model::gradient::Gradient<'ctx, Rohf<'ctx>>> {
        crate::model::gradient::gradient(
            ctx,
            mol,
            basis,
            sites,
            Assembly::General(quadrature),
            |terms| crate::model::solve_rohf(ctx, mol, basis, spin(), convention, || Ok(terms)),
        )
    }
}

#[cfg(test)]
mod tests;
