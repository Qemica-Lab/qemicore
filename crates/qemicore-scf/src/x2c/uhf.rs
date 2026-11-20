//! Unrestricted collinear determinant for the native spin-free Hamiltonian.

use super::{RESULT_BYTES, Settings, WORKSPACE_BYTES, invalid, scf_settings, validate};
use crate::{
    driver::{density_from_coefficients, diagonalize, prepare_x2c},
    uhf::{SpinChannel, UhfResult},
};
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::error_term::{Budget, ConfidenceBasis},
};
use qemicore_ints::relativistic::x2c::{MolecularHamiltonian, NuclearModel, WorkPlan};
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::workspace::Reservation;

/// X2C-UHF determinant, deliberately not an ordinary nonrelativistic reference.
/// Alpha/beta channels describe the original two-component AO representation.
/// Their densities require picture-changed operators for physical properties.
///
/// ```compile_fail
/// fn ordinary_reference(state: &qemicore_scf::x2c::Uhf<'_>) {
///     let _: &qemicore_scf::uhf::UhfResult = state;
/// }
/// ```
#[derive(Debug)]
pub struct Uhf<'ctx> {
    state: UhfResult,
    /// Actual recontracted one-electron operator and primitive lifts.
    pub hamiltonian: MolecularHamiltonian<'ctx>,
    /// Native controls used; no stability analysis or second-order rescue.
    pub settings: Settings,
    _memory: Reservation<'ctx>,
}

impl Uhf<'_> {
    /// Total energy including physical nuclear repulsion, in Hartree.
    #[must_use]
    pub fn energy_total(&self) -> f64 {
        self.state.energy_total
    }
    /// Electronic energy in Hartree.
    #[must_use]
    pub fn energy_electronic(&self) -> f64 {
        self.state.energy_electronic
    }
    /// Physical nuclear repulsion in Hartree.
    #[must_use]
    pub fn energy_nuclear(&self) -> f64 {
        self.state.energy_nuclear
    }
    /// Alpha channel, with one electron per occupied orbital.
    #[must_use]
    pub fn alpha(&self) -> &SpinChannel {
        &self.state.alpha
    }
    /// Beta channel; zero beta occupation is supported.
    #[must_use]
    pub fn beta(&self) -> &SpinChannel {
        &self.state.beta
    }
    /// Completed SCF iterations.
    #[must_use]
    pub fn iterations(&self) -> u32 {
        self.state.iterations
    }
    /// Combined alpha/beta stationarity residual.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.state.residual
    }
    /// Collinear two-component determinant S² diagnostic, in units of hbar².
    /// Not a picture-changed four-component spin observable.
    #[must_use]
    pub fn s_squared(&self) -> f64 {
        self.state.s_squared
    }
    /// S(S+1) for the requested spin multiplicity, in units of hbar².
    #[must_use]
    pub fn s_squared_exact(&self) -> f64 {
        self.state.s_squared_exact
    }
    /// Excess determinant S² relative to the requested pure spin state.
    #[must_use]
    pub fn spin_contamination(&self) -> f64 {
        self.state.spin_contamination()
    }
    /// Highest occupied orbital energy across both spin channels.
    #[must_use]
    pub fn homo(&self) -> Option<f64> {
        self.state.homo()
    }
    /// Lowest unoccupied orbital energy across both spin channels.
    #[must_use]
    pub fn lumo(&self) -> Option<f64> {
        self.state.lumo()
    }
    /// Incomplete heuristic numerical budget, not physical accuracy.
    #[must_use]
    pub fn budget(&self) -> &Budget {
        &self.state.budget
    }
}

pub(super) fn occupation(mol: &Molecule, basis: &BasisSet) -> Result<Occupation> {
    let occ = mol.occupation()?;
    if occ.alpha == 0 || occ.alpha > basis.n_functions() || occ.beta > basis.n_functions() {
        return Err(invalid(
            "occupation",
            "requires positive electron count and both spin occupations fitting the basis",
        ));
    }
    Ok(occ)
}

/// Structural X2C-UHF plan with actual shared primitives and conservative memory.
///
/// # Errors
/// Applies [`super::run_uhf`]'s structural domain without an integral build or SCF.
/// Does not certify conditioning, convergence, spin purity or physical accuracy.
pub fn work_plan_uhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
) -> Result<WorkPlan> {
    ctx.check_cancelled()?;
    validate(basis, settings)?;
    occupation(mol, basis)?;
    let mut plan = qemicore_ints::relativistic::x2c::point_nuclear_work_plan(ctx, mol, basis)?;
    // 32-AO dense ERIs, both DIIS histories, Fock/density/eigenvector blocks and
    // iteration scratch fit the same conservative 64 MiB class as RHF.
    plan.memory_bytes += 2 * WORKSPACE_BYTES + RESULT_BYTES;
    Ok(plan)
}

/// Solve native all-electron point-nuclear spin-free X2C-1e UHF.
///
/// Shares the ordinary spin-general HF iteration using the actual X2C core,
/// ordinary dense/direct Coulomb/exchange and separate alpha/beta core guesses.
/// No DFT, stability following, field, ECP, spin-orbit or property operators.
/// Convergence does not establish the lowest-energy determinant or spin purity.
///
/// # Errors
/// Requires positive electron count, valid collinear spin occupation, at most
/// 32 original/128 primitive AOs and the same integral/control domain as RHF.
/// Refuses overlap pruning; propagates metric/integral failures, memory limits,
/// cancellation and nonconvergence. Retains 1 MiB plus the native Hamiltonian;
/// temporary SCF scratch reserves 64 MiB and releases on every return.
pub(super) fn run<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    nuclei: &NuclearModel,
) -> Result<Uhf<'ctx>> {
    run_reference(ctx, mol, basis, settings, nuclei, false)
}

pub(super) fn run_reference<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    nuclei: &NuclearModel,
    unscreened: bool,
) -> Result<Uhf<'ctx>> {
    ctx.check_cancelled()?;
    validate(basis, settings)?;
    let occ = occupation(mol, basis)?;
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let memory = Reservation::new(ctx, RESULT_BYTES)?;
    let hamiltonian = super::hamiltonian(ctx, mol, basis, nuclei)?;
    let stage = ctx.stage("scf/x2c/uhf");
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
    let mut state = crate::uhf::iterate(
        stage.ctx(),
        &prep,
        [alpha, beta],
        occ,
        scf,
        None,
        crate::uhf::DiisMode::Coupled,
    )?;
    for term in &mut state.budget.terms {
        term.basis = ConfidenceBasis::Heuristic;
        term.source = Some("SF-X2C-1e UHF stationarity residual scale; basis, correlation, finite-nucleus, spin-orbit and two-electron picture-change errors are not bounded; spin purity and SCF stability are not certified".into());
    }
    ctx.check_cancelled()?;
    Ok(Uhf {
        state,
        hamiltonian,
        settings,
        _memory: memory,
    })
}

#[cfg(test)]
mod tests;
