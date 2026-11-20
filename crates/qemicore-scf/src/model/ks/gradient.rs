//! Stationary contributed valence gradients on one common finest ECP mesh.
//! No differentiation of SCF iteration, radial mesh selection or density labels.
use super::{KohnSham, Spin};
use crate::{
    fock::FockContribution,
    grad::autodiff::analytic_model::Assembly,
    model::gradient::{
        self as native,
        contraction::{self, Reference},
    },
};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

/// Explicit contribution energy and fixed-AO-density nuclear derivative.
/// Neither exact-exchange nor density/Pulay relaxation belongs in these fields.
#[derive(Debug)]
pub struct NuclearTerms {
    /// Contribution energy at the actual converged spin densities, Ha.
    pub energy: f64,
    /// Complete basis/grid/explicit nuclear response, atom order, Ha/Bohr.
    pub gradient: Vec<[f64; 3]>,
}

/// The same retained object supplies SCF values and explicit nuclear response.
///
/// Implementations must retain the actual functional, ordered basis and grid,
/// and differentiate their own energy at fixed AO density. The derivative
/// callback always receives separate one-spin densities, including closed shells.
/// Numerical checks cannot certify a supplied arbitrary functional's derivative.
/// Persistent inputs are caller-funded; transient work must use the callback
/// context and fit [`Settings::nuclear_workspace_bytes`]. Escaped context clones
/// retain their quota. This is an accounting contract, not an allocator sandbox.
pub trait NuclearContribution: FockContribution {
    /// Evaluate explicit response at the supplied converged spin densities.
    ///
    /// # Errors
    /// Return typed errors for unsupported response, memory, cancellation or
    /// invalid numerical data; no numerical-difference or HF fallback is implied.
    fn nuclear_terms(&self, ctx: &Ctx, densities: [&Matrix<f64>; 2]) -> Result<NuclearTerms>;
}

/// Native KS controls plus independently admitted explicit nuclear response.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Actual model/SCF/level-shift and Fock callback controls. Derivatives require
    /// convergence at most 1e-10; the default is 1e-11 and 256 iterations.
    pub ks: super::Settings,
    /// Independent net and raw radial derivative tolerance, [1e-13,1e-6] Ha/Bohr.
    pub derivative_tolerance: f64,
    /// Entire additional nuclear callback peak, with a one-MiB minimum quota.
    pub nuclear_workspace_bytes: u64,
}

impl Default for Settings {
    fn default() -> Self {
        let mut ks = super::Settings::default();
        ks.model.scf.convergence = 1e-11;
        ks.model.scf.max_iterations = 256;
        Self {
            ks,
            derivative_tolerance: 1e-10,
            nuclear_workspace_bytes: 1 << 20,
        }
    }
}

/// Pre-grid/SCF gradient admission, excluding funded caller inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkPlan {
    /// Unchanged checked KS solve quote and native radial peaks.
    pub ks: super::WorkPlan,
    /// Independently retained gradient/vector/refinement-report ownership.
    pub report_bytes: u64,
    /// Isolated explicit contribution callback allowance.
    pub nuclear_bytes: u64,
    /// Complete admission, not an RSS prediction or numerical success promise.
    pub memory_bytes: u64,
}

/// Full gradient, common-mesh immutable KS reference and per-component reports.
pub type Gradient<'ctx> = native::Gradient<'ctx, KohnSham<'ctx>>;

/// Plan the actual native solve/derivative/callback peaks before SCF or grids.
///
/// # Errors
/// Inherits native KS/AD domain and memory guards. Refuses loose stationarity,
/// invalid derivative tolerance, checked size overflow and cancellation.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    spin: Spin,
) -> Result<WorkPlan> {
    ctx.check_cancelled()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    if !(1e-12..=1e-10).contains(&settings.ks.model.scf.convergence)
        || !(1e-13..=1e-6).contains(&settings.derivative_tolerance)
    {
        return Err(invalid(
            "requires stationarity in [1e-12,1e-10] and derivative tolerance in [1e-13,1e-6]",
        ));
    }
    let ks = super::work_plan(ctx, mol, basis, sites, settings.ks, spin)?;
    let report_bytes = native::REPORT_BYTES;
    let nuclear_bytes = settings.nuclear_workspace_bytes.max(1 << 20);
    let peak = ks
        .solver_bytes
        .max(ks.integrals.directional_bytes)
        .max(16 << 20);
    // Both callback contexts may escape and remain live during later native
    // work. Admit that overlap, not merely the larger of their transient peaks.
    let memory_bytes = peak
        .checked_add(report_bytes + ks.result_bytes + ks.contribution_bytes)
        .and_then(|b| b.checked_add(nuclear_bytes))
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(|| invalid("gradient workspace size overflow"))?;
    Ok(WorkPlan {
        ks,
        report_bytes,
        nuclear_bytes,
        memory_bytes,
    })
}

/// Solve and differentiate a contributed valence state on one finest radial mesh.
///
/// Uses the same checked Fock callback for SCF and actual unshifted KS orbital
/// energies for Pulay weights. Nuclear response is evaluated once on the actual
/// spin densities, then added to each integral derivative. No SCF re-solve per
/// component or displaced geometry is performed. Assumes a smooth stationary
/// branch and full overlap rank; this is not a stability/ground-state certificate.
///
/// # Errors
/// Applies [`work_plan`] before assembly, inherited reference/density/mesh checks,
/// finite contribution shape/energy/gradient validation, and a 1e-8 Ha unscreened
/// energy-reconstruction gate. No partial vector escapes failures or cancellation.
/// Output retains 8 MiB reports plus 8 MiB reference until drop, independently of
/// callback contexts. No functional/grid construction or public job is supplied.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    spin: Spin,
    contribution: &dyn NuclearContribution,
) -> Result<Gradient<'ctx>> {
    let plan = work_plan(ctx, mol, basis, sites, settings, spin)?;
    ctx.memory().check(plan.memory_bytes)?;
    let assembly = Assembly::Extended(
        settings.ks.model.envelope,
        analytic::DirectionalSettings {
            value: settings.ks.model.radial(),
            derivative_tolerance: settings.derivative_tolerance,
        },
    );
    let gradient = native::gradient(ctx, mol, basis, sites, assembly, |model| {
        let state = super::solve(
            ctx,
            mol,
            basis,
            sites,
            settings.ks,
            spin,
            contribution,
            Some(model),
            false,
        )?;
        contributed(ctx, mol, state, contribution, plan.nuclear_bytes)
    })?;
    Ok(gradient.map_reference(|reference| reference.state))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.model.ks.gradient".into(),
        message: message.into(),
    }
}

/// A converged reference with the contribution's explicit nuclear terms at
/// its own spin densities: what the stationary contraction consumes.
pub(super) struct Contributed<'ctx> {
    pub(super) state: KohnSham<'ctx>,
    terms: NuclearTerms,
}

/// Evaluate and check the explicit nuclear terms of `contribution` at the
/// converged spin densities of `state`, in an isolated callback quota.
pub(super) fn contributed<'ctx>(
    ctx: &Ctx,
    mol: &Molecule,
    state: KohnSham<'ctx>,
    contribution: &dyn NuclearContribution,
    nuclear_bytes: u64,
) -> Result<Contributed<'ctx>> {
    let term_ctx = ctx
        .child("model-ks/nuclear-contribution")
        .reserve_memory(nuclear_bytes)?;
    let terms =
        contribution.nuclear_terms(&term_ctx, [&state.alpha().density, &state.beta().density])?;
    ctx.check_cancelled()?;
    if !terms.energy.is_finite()
        || terms.gradient.len() != mol.len()
        || terms.gradient.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "nuclear contribution requires finite energy and one finite Cartesian gradient per atom",
        ));
    }
    Ok(Contributed { state, terms })
}

impl Reference for Contributed<'_> {
    fn terms(&self) -> &analytic::Terms {
        self.state.model()
    }
    fn energy(&self) -> f64 {
        self.state.energy_total()
    }
    fn spins(&self) -> [&Matrix<f64>; 2] {
        [&self.state.alpha().density, &self.state.beta().density]
    }
    fn orbitals(&self) -> [(&Matrix<f64>, usize); 2] {
        [
            (
                &self.state.alpha().coefficients,
                self.state.alpha().n_occupied,
            ),
            (
                &self.state.beta().coefficients,
                self.state.beta().n_occupied,
            ),
        ]
    }
    fn weighted(&self, _ctx: &Ctx, _mol: &Molecule, _basis: &BasisSet) -> Result<Matrix<f64>> {
        Ok(crate::grad::analytic::energy_weighted_density_unrestricted(
            &self.state.state,
        ))
    }
    fn contribution(&self) -> Option<contraction::Contribution<'_>> {
        Some(contraction::Contribution {
            energy: self.terms.energy,
            gradient: &self.terms.gradient,
            exact_exchange: self.state.contribution().exact_exchange,
        })
    }
}
