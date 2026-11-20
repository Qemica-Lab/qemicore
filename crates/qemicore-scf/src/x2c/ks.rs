//! Spin-free one-electron X2C with an explicit two-component density contribution.
//! The SCF layer does not build functionals or grids. DFT supplies the ordinary
//! AO-density XC term; neither its density nor its operators are picture changed.

use super::{RESULT_BYTES, Settings, WORKSPACE_BYTES, invalid, scf_settings};
use crate::{
    driver::{density_from_coefficients, diagonalize, prepare_x2c},
    fock::FockContribution,
    uhf::{SpinChannel, UhfResult},
};
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::error_term::{Budget, ConfidenceBasis},
};
pub use qemicore_ints::relativistic::x2c::WorkPlan;
use qemicore_ints::relativistic::x2c::{MolecularHamiltonian, NuclearModel};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

/// Explicit spin treatment; restricted open-shell KS is not supplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    /// Equal alpha/beta densities from the closed-shell iteration.
    Restricted,
    /// Independent channels with joint-spin DIIS.
    Unrestricted,
}

/// Unestimated contributions shared by the native budget and DFT adapter.
pub const UNCERTAINTY_OMISSION: &str = "SF-X2C-1e KS: grid, functional, basis, finite-nucleus, spin-orbit, density/XC and two-electron picture-change errors are not estimated; physical basis suitability and SCF stability are not validated; auxiliary determinant spin is not a four-component observable";

/// A contributed X2C determinant, not an ordinary HF/property reference.
/// Orbitals are generalized KS eigenvalues, not ionization-energy estimates.
///
/// ```compile_fail
/// fn ordinary(state: &qemicore_scf::x2c::ks::KohnSham<'_>) {
///     let _: &qemicore_scf::uhf::UhfResult = state;
/// }
/// ```
#[derive(Debug)]
pub struct KohnSham<'ctx> {
    state: UhfResult,
    /// Native recontracted Hamiltonian and primitive lifts.
    pub hamiltonian: MolecularHamiltonian<'ctx>,
    /// Actual bounded SCF controls.
    pub settings: Settings,
    /// Requested spin treatment.
    pub spin: Spin,
    /// Supplied term's declared identity.
    pub contribution: &'static str,
    /// Fraction multiplying ordinary exact exchange.
    pub exact_exchange: f64,
    _memory: Reservation<'ctx>,
}

impl KohnSham<'_> {
    /// Total energy, in Hartree.
    #[must_use]
    pub fn energy_total(&self) -> f64 {
        self.state.energy_total
    }
    /// Electronic energy, in Hartree.
    #[must_use]
    pub fn energy_electronic(&self) -> f64 {
        self.state.energy_electronic
    }
    /// Nuclear repulsion, in Hartree.
    #[must_use]
    pub fn energy_nuclear(&self) -> f64 {
        self.state.energy_nuclear
    }
    /// Alpha orbitals and untransformed two-component density.
    #[must_use]
    pub fn alpha(&self) -> &SpinChannel {
        &self.state.alpha
    }
    /// Beta orbitals and untransformed two-component density.
    #[must_use]
    pub fn beta(&self) -> &SpinChannel {
        &self.state.beta
    }
    /// Completed iterations.
    #[must_use]
    pub fn iterations(&self) -> u32 {
        self.state.iterations
    }
    /// Stationarity residual, not an energy error bound.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.state.residual
    }
    /// Auxiliary collinear determinant diagnostic, not physical four-component spin.
    #[must_use]
    pub fn s_squared(&self) -> f64 {
        self.state.s_squared
    }
    /// S(S+1) for the requested multiplicity.
    #[must_use]
    pub fn s_squared_exact(&self) -> f64 {
        self.state.s_squared_exact
    }
    /// Incomplete heuristic numerical budget; no functional/grid calibration.
    #[must_use]
    pub fn budget(&self) -> &Budget {
        &self.state.budget
    }
}

/// Structural/native-SCF admission only. A supplied term's storage is additional.
///
/// # Errors
/// Applies the X2C RHF/UHF occupation, basis and settings domains.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
) -> Result<WorkPlan> {
    match spin {
        Spin::Restricted => super::work_plan(ctx, mol, basis, settings),
        Spin::Unrestricted => super::work_plan_uhf(ctx, mol, basis, settings),
    }
}

/// Iterate a native X2C core with a contribution evaluated on the ordinary
/// two-component AO density. The caller must supply a variationally consistent
/// energy/potential pair and account for its storage. This explicitly omits
/// density, XC and two-electron picture change; it is not full relativistic DFT.
/// Use `qemicore_dft::x2c` for native functionals with grid admission/provenance.
///
/// # Errors
/// Requires exact exchange in `[0,1]` and the native RHF/UHF structural domain.
/// Propagates contribution, memory, conditioning, cancellation and SCF failures.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
    term: &dyn FockContribution,
) -> Result<KohnSham<'ctx>> {
    run_with_nuclei(ctx, mol, basis, settings, spin, term, &NuclearModel::Point)
}

/// Iterate contributed X2C KS with an explicit point or Gaussian nuclear model.
/// Both electronic attraction and pair energy use this model. XC remains an
/// untransformed two-component AO-density approximation as in [`run`].
///
/// # Errors
/// Applies [`run`] and finite radius/count validation before reservations.
pub fn run_with_nuclei<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
    term: &dyn FockContribution,
    nuclei: &NuclearModel,
) -> Result<KohnSham<'ctx>> {
    run_reference(ctx, mol, basis, settings, spin, term, nuclei, false)
}

/// Converge an explicitly unscreened contributed X2C reference for derivatives.
/// Uses zero ERI screening for both dense and direct providers. Ordinary
/// [`run_with_nuclei`] defaults are unchanged. The caller must retain the actual
/// contribution and account for its value-callback workspace and stored tables.
///
/// # Errors
/// As [`run_with_nuclei`]. This does not certify stability or root continuity.
pub fn run_unscreened_with_nuclei<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
    term: &dyn FockContribution,
    nuclei: &NuclearModel,
) -> Result<KohnSham<'ctx>> {
    let state = run_reference(ctx, mol, basis, settings, spin, term, nuclei, true)?;
    ctx.check_cancelled()?;
    Ok(state)
}

fn run_reference<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
    term: &dyn FockContribution,
    nuclei: &NuclearModel,
    unscreened: bool,
) -> Result<KohnSham<'ctx>> {
    let exact_exchange = term.exact_exchange();
    if !(0.0..=1.0).contains(&exact_exchange) {
        return Err(invalid(
            "exact_exchange",
            "requires a finite fraction in [0,1]",
        ));
    }
    super::work_plan_with_nuclei(ctx, mol, basis, settings, spin, nuclei)?;
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let memory = Reservation::new(ctx, RESULT_BYTES)?;
    let hamiltonian = super::hamiltonian(ctx, mol, basis, nuclei)?;
    let stage = ctx.stage("scf/x2c/ks");
    let occ = mol.occupation()?;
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
    let mut state = match spin {
        Spin::Restricted => {
            let density = density_from_coefficients(&coefficients, occ.alpha, prep.nbf, 2.0);
            restricted(crate::rhf::iterate(
                stage.ctx(),
                prep,
                density,
                occ.alpha,
                scf,
                Some(term),
            )?)?
        }
        Spin::Unrestricted => {
            let alpha = density_from_coefficients(&coefficients, occ.alpha, prep.nbf, 1.0);
            let beta = density_from_coefficients(&coefficients, occ.beta, prep.nbf, 1.0);
            crate::uhf::iterate(
                stage.ctx(),
                &prep,
                [alpha, beta],
                occ,
                scf,
                Some(term),
                crate::uhf::DiisMode::Coupled,
            )?
        }
    };
    for error in &mut state.budget.terms {
        error.basis = ConfidenceBasis::Heuristic;
        error.source = Some("SF-X2C-1e KS stationarity scale only; grid, functional, basis, finite-nucleus, spin-orbit, density/XC and two-electron picture-change errors are not estimated; stability is not certified".into());
    }
    state.budget.omitted.push(UNCERTAINTY_OMISSION.into());
    ctx.check_cancelled()?;
    Ok(KohnSham {
        state,
        hamiltonian,
        settings,
        spin,
        contribution: term.name(),
        exact_exchange,
        _memory: memory,
    })
}

fn restricted(r: crate::rhf::RhfResult) -> Result<UhfResult> {
    let alpha = SpinChannel {
        density: r.density.axpy(-0.5, &r.density)?,
        coefficients: r.coefficients,
        orbital_energies: r.orbital_energies,
        n_occupied: r.n_occupied,
    };
    Ok(UhfResult {
        energy_total: r.energy_total,
        energy_electronic: r.energy_electronic,
        energy_nuclear: r.energy_nuclear,
        beta: alpha.clone(),
        alpha,
        iterations: r.iterations,
        residual: r.residual,
        s_squared: 0.0,
        s_squared_exact: 0.0,
        budget: r.budget,
        stability: None,
        fitting: None,
    })
}
