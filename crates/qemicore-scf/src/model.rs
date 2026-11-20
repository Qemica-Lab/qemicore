//! Native valence UHF/ROHF for explicit wider analytic-angular ECP models.
//!
//! Physical atoms and molecular charge are never rewritten. The complete model
//! attraction, effective ion repulsion and valence occupations enter the shared
//! native SCF preparation. These are model-only references, not validated physical
//! ECP calculations or ordinary all-electron property/gradient references.

use crate::driver::{Prepared, density_from_coefficients, diagonalize, prepare_model};
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::error_term::{Budget, ConfidenceBasis},
};
use qemicore_ints::relativistic::semilocal::{Site, analytic};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

pub use crate::rhf::analytic_model::wide::Settings;
pub use reference::{Rohf, Uhf};
pub mod extended;
pub mod general;
pub mod gradient;
pub(crate) mod initial;
pub mod ks;
mod reference;
pub mod response;

/// Put a uniform electric field `field` (atomic units) into model terms: the
/// potential `F·r`, measured from the coordinate origin, is added to the
/// one-electron model attraction (`F_k ⟨μ|r_k|ν⟩`, the integrals the dipole
/// uses) and the effective ions' `−Σ_A Z_eff,A F·R_A` to the ion repulsion,
/// so every model solver converges in the field and a correlated stage that
/// reads the attraction sees it. A zero field returns the terms bitwise
/// unchanged.
///
/// # Errors
/// As the dipole integrals; a nonfinite field component is refused.
pub(crate) fn with_field(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    mut terms: analytic::Terms,
    field: [f64; 3],
) -> Result<analytic::Terms> {
    if field.iter().any(|f| !f.is_finite()) {
        return Err(QError::InvalidInput {
            field: "scf.model.electric_field".into(),
            message: "a field component is not finite".into(),
        });
    }
    if field.iter().all(|f| *f == 0.0) {
        return Ok(terms);
    }
    let view = qemicore_basis::view::GaussianBasis::new(ctx, basis)?;
    for (k, axis) in qemicore_ints::Axis::ALL.into_iter().enumerate() {
        if field[k] == 0.0 {
            continue;
        }
        let moment = qemicore_tensor::operator::OneBody::matrix(
            &qemicore_ints::operator::MolecularOperator::new(
                view,
                mol,
                &qemicore_ints::MdEngine,
                qemicore_ints::OneElectronOperator::Dipole(axis),
            ),
            ctx,
        )?;
        terms.hamiltonian.attraction = terms.hamiltonian.attraction.axpy(field[k], &moment)?;
    }
    for (atom, &charge) in mol.atoms.iter().zip(&terms.hamiltonian.effective_charges) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            terms.hamiltonian.nuclear_repulsion -= field[k] * f64::from(charge) * r[k];
        }
    }
    Ok(terms)
}

const WORKSPACE_BYTES: u64 = 16 << 20;
const RESULT_BYTES: u64 = 8 << 20;

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.model.occupation".into(),
        message: message.into(),
    }
}

fn scf_settings(settings: Settings) -> crate::ScfSettings {
    let mut scf = crate::ScfSettings {
        convergence: settings.convergence,
        max_iterations: settings.max_iterations,
        linear_dependency_threshold: settings.linear_dependency_threshold,
        diis_space: settings.diis_space,
        guess: crate::guess::InitialGuess::Core,
        electric_field: [0.; 3],
        fock: crate::driver::FockBuild::Dense,
        level_shift: 0.,
        keep_integrals: false,
        ..crate::ScfSettings::default()
    };
    scf.second_order.mode = crate::soscf::SecondOrderMode::Off;
    scf.stability.mode = crate::stability::StabilityMode::Off;
    scf
}

// Caller holds the solver reservation; model assembly is native and validated
// for precisely this molecule/basis. No public supplied-terms bypass is exposed.
fn prepare<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    assemble: impl FnOnce() -> Result<analytic::Terms>,
) -> Result<(Prepared, analytic::Terms, Reservation<'ctx>)> {
    let memory = Reservation::new(ctx, RESULT_BYTES)?;
    let model = assemble()?;
    let occ = model.hamiltonian.occupation;
    if occ.alpha == 0 || occ.beta > occ.alpha || occ.alpha > basis.n_functions() {
        return Err(invalid(
            "positive valence occupations alpha>=beta must fit the basis",
        ));
    }
    let prep = prepare_model(ctx, mol, basis, scf_settings(settings), &model.hamiltonian)?;
    Ok((prep, model, memory))
}

fn honest_budget(budget: &mut Budget) {
    for term in &mut budget.terms {
        term.basis = ConfidenceBasis::Heuristic;
        term.source = Some("model spin-HF stationarity residual; not an energy-error bound".into());
    }
    budget.omitted.extend(
        [
            "model quadrature and ERI screening error",
            "basis, physical ECP transferability and correlation error",
            "SCF root/global-minimum uncertainty",
        ]
        .map(str::to_owned),
    );
}

/// Solve native valence UHF on the explicit wider analytic-angular model domain.
///
/// Uses separate alpha/beta core guesses and coupled-spin DIIS, dense native
/// ERIs, zero field and no stability/rescue. Ordinary UHF defaults are unchanged.
/// An empty beta channel is supported. Convergence does not certify spin purity,
/// a global minimum, physical ECP accuracy or applicability of ordinary gradients.
///
/// # Errors
/// Inherits [`analytic::wide::terms`] domain/refinement/input refusals and native
/// SCF nonconvergence. Requires positive valence population fitting retained
/// overlap rank; energy-only references may have projected rank. Reserves 16 MiB
/// scratch plus 8 MiB retained state and additional temporary integral storage.
/// Cancellation and admission failures release every reservation.
pub fn run_uhf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<Uhf<'ctx>> {
    solve_uhf(ctx, mol, basis, settings, || {
        analytic::wide::terms(ctx, mol, basis, sites, settings.radial)
    })
}

// Only native assembly for this exact molecule/basis may supply terms here.
fn solve_uhf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    assemble: impl FnOnce() -> Result<analytic::Terms>,
) -> Result<Uhf<'ctx>> {
    solve_uhf_from(ctx, mol, basis, settings, None, assemble)
}

// As above; a supplied spin-summed density is split evenly between the spins.
fn solve_uhf_from<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    initial: Option<&qemicore_tensor::dense::Matrix<f64>>,
    assemble: impl FnOnce() -> Result<analytic::Terms>,
) -> Result<Uhf<'ctx>> {
    ctx.check_cancelled()?;
    crate::rhf::validate_model_settings(settings.scf_controls())?;
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let (prep, model, memory) = prepare(ctx, mol, basis, settings, assemble)?;
    let occ = model.hamiltonian.occupation;
    let (alpha, beta) = if let Some(initial) = initial {
        initial::validate_density(initial, prep.nbf)?;
        let half = initial.axpy(-0.5, initial)?;
        (half.clone(), half)
    } else {
        let (_, coefficients) = diagonalize(ctx, &prep.h_core, &prep.x)?;
        (
            density_from_coefficients(&coefficients, occ.alpha, prep.nbf, 1.),
            density_from_coefficients(&coefficients, occ.beta, prep.nbf, 1.),
        )
    };
    let mut state = crate::uhf::iterate(
        ctx,
        &prep,
        [alpha, beta],
        occ,
        scf_settings(settings),
        None,
        crate::uhf::DiisMode::Coupled,
    )?;
    honest_budget(&mut state.budget);
    ctx.check_cancelled()?;
    Ok(Uhf {
        state,
        model,
        settings,
        _memory: memory,
    })
}

/// Solve native shared-orbital valence ROHF with an explicit Fock convention.
///
/// Uses the same model preparation and core guess as [`run_uhf`], but the
/// existing ROHF iteration and one shared spatial frame. Both Roothaan and
/// Davidson conventions are supported. Effective orbital energies depend on
/// that convention and are not physical ionization energies.
///
/// # Errors
/// Inherits [`run_uhf`]'s integral, occupation/rank, SCF, resource and cancellation
/// refusals. No stability, gradient, physical accuracy or root certificate.
pub fn run_rohf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    convention: crate::rohf::Convention,
) -> Result<Rohf<'ctx>> {
    solve_rohf(ctx, mol, basis, settings, convention, || {
        analytic::wide::terms(ctx, mol, basis, sites, settings.radial)
    })
}

fn solve_rohf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    convention: crate::rohf::Convention,
    assemble: impl FnOnce() -> Result<analytic::Terms>,
) -> Result<Rohf<'ctx>> {
    solve_rohf_with_guess(ctx, mol, basis, settings, convention, None, assemble)
}

fn solve_rohf_with_guess<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    convention: crate::rohf::Convention,
    initial: Option<&qemicore_tensor::dense::Matrix<f64>>,
    assemble: impl FnOnce() -> Result<analytic::Terms>,
) -> Result<Rohf<'ctx>> {
    solve_rohf_start(
        ctx,
        mol,
        basis,
        settings,
        convention,
        initial.map(RohfStart::Orbitals),
        assemble,
    )
}

/// What a model ROHF iteration starts from besides the core Hamiltonian.
#[derive(Clone, Copy)]
enum RohfStart<'a> {
    /// A complete orthonormal orbital frame (densities from its occupations).
    Orbitals(&'a qemicore_tensor::dense::Matrix<f64>),
    /// A spin-summed density, split evenly; the core orbitals seed the frame,
    /// as in the ordinary ROHF driver.
    Density(&'a qemicore_tensor::dense::Matrix<f64>),
}

fn solve_rohf_start<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    convention: crate::rohf::Convention,
    start: Option<RohfStart<'_>>,
    assemble: impl FnOnce() -> Result<analytic::Terms>,
) -> Result<Rohf<'ctx>> {
    ctx.check_cancelled()?;
    if let Some(RohfStart::Orbitals(initial)) = start {
        initial::validate_shape(initial)?;
    }
    crate::rhf::validate_model_settings(settings.scf_controls())?;
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let (prep, model, memory) = prepare(ctx, mol, basis, settings, assemble)?;
    let occ = model.hamiltonian.occupation;
    let (coefficients, initial_orbitals_hash) = if let Some(RohfStart::Orbitals(initial)) = start {
        initial::prepare(ctx, &prep, initial)?
    } else {
        (diagonalize(ctx, &prep.h_core, &prep.x)?.1, None)
    };
    let (alpha, beta) = if let Some(RohfStart::Density(density)) = start {
        initial::validate_density(density, prep.nbf)?;
        let half = density.axpy(-0.5, density)?;
        (half.clone(), half)
    } else {
        (
            density_from_coefficients(&coefficients, occ.alpha, prep.nbf, 1.),
            density_from_coefficients(&coefficients, occ.beta, prep.nbf, 1.),
        )
    };
    let mut state = crate::rohf::iterate(
        ctx,
        &prep,
        [alpha, beta],
        coefficients,
        occ,
        scf_settings(settings),
        convention,
    )?;
    honest_budget(&mut state.budget);
    ctx.check_cancelled()?;
    Ok(Rohf {
        state,
        model,
        settings,
        convention,
        initial_orbitals_hash,
        _memory: memory,
    })
}

#[cfg(test)]
mod tests;
