//! Shared-orbital collinear determinant for the native X2C Hamiltonian.
use super::{RESULT_BYTES, Settings, WORKSPACE_BYTES, scf_settings, validate};
use crate::{
    driver::{density_from_coefficients, diagonalize, prepare_x2c},
    rohf::{Convention, RohfResult},
};
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::error_term::{Budget, ConfidenceBasis},
};
use qemicore_ints::relativistic::x2c::{MolecularHamiltonian, NuclearModel};
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Converged X2C-ROHF determinant, not an ordinary property/gradient reference.
/// The densities are in the original two-component AO representation.
///
/// ```compile_fail
/// fn ordinary_reference(state: &qemicore_scf::x2c::Rohf<'_>) {
///     let _: &qemicore_scf::rohf::RohfResult = state;
/// }
/// ```
#[derive(Debug)]
pub struct Rohf<'ctx> {
    state: RohfResult,
    /// Actual recontracted operator, primitive transformation and diagnostics.
    pub hamiltonian: MolecularHamiltonian<'ctx>,
    /// Controls used; core guess, DIIS, zero field and no stability or rescue.
    pub settings: Settings,
    /// Diagonal-block convention of the effective Fock matrix.
    pub convention: Convention,
    _memory: Reservation<'ctx>,
}

impl Rohf<'_> {
    /// Total energy including physical nuclear repulsion, in Hartree.
    #[must_use]
    pub fn energy_total(&self) -> f64 {
        self.state.energy_total
    }
    /// Electronic energy, in Hartree.
    #[must_use]
    pub fn energy_electronic(&self) -> f64 {
        self.state.energy_electronic
    }
    /// Physical nuclear repulsion, in Hartree.
    #[must_use]
    pub fn energy_nuclear(&self) -> f64 {
        self.state.energy_nuclear
    }
    /// Single shared set of original-AO spatial orbitals.
    #[must_use]
    pub fn coefficients(&self) -> &Matrix<f64> {
        &self.state.coefficients
    }
    /// Alpha density; not a picture-changed physical density.
    #[must_use]
    pub fn density_alpha(&self) -> &Matrix<f64> {
        &self.state.density_alpha
    }
    /// Beta density; zero beta occupation is supported.
    #[must_use]
    pub fn density_beta(&self) -> &Matrix<f64> {
        &self.state.density_beta
    }
    /// Effective-Fock eigenvalues, convention-dependent, in Hartree.
    /// These are deliberately not exposed as physical HOMO/LUMO estimates.
    #[must_use]
    pub fn effective_orbital_energies(&self) -> &[f64] {
        &self.state.orbital_energies
    }
    /// Alpha/beta electron counts.
    #[must_use]
    pub fn occupation(&self) -> Occupation {
        self.state.occupation
    }
    /// Completed SCF iterations.
    #[must_use]
    pub fn iterations(&self) -> u32 {
        self.state.iterations
    }
    /// Effective-Fock stationarity residual, not an energy error bound.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.state.residual
    }
    /// Exact S(S+1) identity for the collinear two-component determinant.
    /// Not a measured or picture-changed four-component spin expectation.
    #[must_use]
    pub fn s_squared(&self) -> f64 {
        self.state.s_squared()
    }
    /// Heuristic incomplete numerical budget, not calibrated physical accuracy.
    #[must_use]
    pub fn budget(&self) -> &Budget {
        &self.state.budget
    }
}

pub(super) fn run<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    convention: Convention,
    nuclei: &NuclearModel,
) -> Result<Rohf<'ctx>> {
    run_reference(ctx, mol, basis, settings, convention, nuclei, false)
}

pub(super) fn run_reference<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    convention: Convention,
    nuclei: &NuclearModel,
    unscreened: bool,
) -> Result<Rohf<'ctx>> {
    ctx.check_cancelled()?;
    validate(basis, settings)?;
    let occ = super::uhf::occupation(mol, basis)?;
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let memory = Reservation::new(ctx, RESULT_BYTES)?;
    let hamiltonian = super::hamiltonian(ctx, mol, basis, nuclei)?;
    let stage = ctx.stage("scf/x2c/rohf");
    let scf = scf_settings(settings);
    let prep = if unscreened {
        crate::driver::prepare_x2c_screened(
            stage.ctx(),
            mol,
            basis,
            scf,
            occ.alpha,
            &hamiltonian,
            qemicore_ints::Screening { threshold: 0. },
        )?
    } else {
        prepare_x2c(stage.ctx(), mol, basis, scf, occ.alpha, &hamiltonian)?
    };
    let (_, coefficients) = diagonalize(stage.ctx(), &prep.h_core, &prep.x)?;
    let alpha = density_from_coefficients(&coefficients, occ.alpha, prep.nbf, 1.0);
    let beta = density_from_coefficients(&coefficients, occ.beta, prep.nbf, 1.0);
    let mut state = crate::rohf::iterate(
        stage.ctx(),
        &prep,
        [alpha, beta],
        coefficients,
        occ,
        scf,
        convention,
    )?;
    for term in &mut state.budget.terms {
        term.basis = ConfidenceBasis::Heuristic;
        term.source = Some("SF-X2C-1e ROHF effective-Fock stationarity scale; basis, correlation, finite-nucleus, spin-orbit and two-electron picture-change errors are not bounded; SCF stability is not certified".into());
    }
    ctx.check_cancelled()?;
    Ok(Rohf {
        state,
        hamiltonian,
        settings,
        convention,
        _memory: memory,
    })
}

#[cfg(test)]
mod tests;
