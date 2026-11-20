//! Contributed valence SCF on the general semilocal ECP model (the def2 ECP:
//! s–f projectors, no atom, AO or exponent envelope).
//!
//! The same contributed iteration as [`super::run`] — checked callback,
//! restricted or coupled-spin unrestricted loops, explicit level shift, no
//! stability analysis or rescue — with the complete valence attraction
//! `−Σ_A Z_eff,A/r_A + Σ_C U_C`, the effective-ion repulsion and the valence
//! occupation taken from [`general::terms`] instead of the envelope-bounded
//! extended evaluator. The iterations start from the core Hamiltonian's
//! orbitals or, on request, from the superposed spherical valence atoms of
//! [`model::Guess::Sad`] (each element converged under its own ECP; an
//! unrestricted start splits that spin-summed density in halves).
//!
//! [`gradient`] differentiates the same reference along the `3N` Cartesian
//! directions with [`general::directional_terms`] and the stationary
//! Lagrangian of [`super::gradient`].
//!
//! # What is not here
//!
//! Functional or grid construction (the caller supplies the contribution:
//! `qemicore_dft::ecp::general` does), a reconstructed core density or
//! nonlinear core correction, response, polarizabilities, frequencies,
//! stability analysis and any physical accuracy certificate.

use super::{Iteration, KohnSham, Quote, Spin, iterate};
use crate::{
    finite_basis::contributed::{Metadata, adapter},
    fock::FockContribution,
    model::{RESULT_BYTES, WORKSPACE_BYTES, extended, general as model, invalid},
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic, general};
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::dense::Matrix;

pub mod gradient;

/// General-model controls plus the explicit shift and callback quota.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// SCF thresholds, general-evaluator quadrature and the starting guess.
    pub model: model::Settings,
    /// Virtual-orbital level shift in Ha, finite in `0..=1`; zero by default.
    /// Only iteration is shifted; final residuals, energies and orbital
    /// eigenvalues use the physical unshifted Fock matrices.
    pub level_shift: f64,
    /// Extra callback bytes beyond eight AO matrices plus 4096 bytes, rounded
    /// together to a MiB class. Persistent callback inputs are caller-funded.
    pub contribution_workspace_bytes: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: model::Settings::default(),
            level_shift: 0.0,
            contribution_workspace_bytes: 0,
        }
    }
}

impl Settings {
    /// The contributed-reference record: the SCF controls, shift and quota
    /// are these; the extended envelope is the default and is not read.
    fn record(self) -> super::Settings {
        super::Settings {
            model: extended::Settings {
                scf: self.model.scf,
                envelope: extended::Envelope::default(),
            },
            level_shift: self.level_shift,
            contribution_workspace_bytes: self.contribution_workspace_bytes,
            stability: None,
        }
    }
}

/// Admission of one general-model contributed solve, before any integral.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkPlan {
    /// AO count of the supplied basis.
    pub functions: usize,
    /// Valence occupations after removal of the sites' cores.
    pub occupation: Occupation,
    /// General-evaluator value workspace ([`general::workspace_bytes`]).
    pub integral_bytes: u64,
    /// Dense native two-electron integrals, `8 n⁴` bytes.
    pub eri_bytes: u64,
    /// Solver scratch, integral workspace and dense ERIs together.
    pub solver_bytes: u64,
    /// Isolated callback allowance, retained by any escaped context clone.
    pub contribution_bytes: u64,
    /// Retained immutable reference allowance, released on reference drop.
    pub result_bytes: u64,
    /// Complete additional admission, excluding already funded caller inputs.
    pub memory_bytes: u64,
}

impl WorkPlan {
    fn quote(self) -> Quote {
        Quote {
            functions: self.functions,
            solver_bytes: self.solver_bytes,
            contribution_bytes: self.contribution_bytes,
            result_bytes: self.result_bytes,
            memory_bytes: self.memory_bytes,
        }
    }
}

/// Valence occupation after core removal, as [`general::terms`] forms it:
/// a site's atom takes its potential's effective charge, every other atom
/// keeps its physical one, and the molecule's charge and multiplicity apply
/// to what is left.
fn occupation(mol: &Molecule, sites: &[Site<'_>]) -> Result<Occupation> {
    let mut charges: Vec<i64> = mol.atoms.iter().map(|a| i64::from(a.z)).collect();
    for site in sites {
        let slot = charges
            .get_mut(site.atom)
            .ok_or_else(|| invalid("an ECP site names an atom outside the molecule"))?;
        *slot = i64::from(site.potential.local().effective_charge());
    }
    let electrons = charges.iter().sum::<i64>() - i64::from(mol.charge);
    let unpaired = i64::from(mol.multiplicity) - 1;
    if electrons < unpaired || (electrons - unpaired) % 2 != 0 {
        return Err(invalid(
            "molecular charge/multiplicity is impossible after core replacement",
        ));
    }
    Ok(Occupation {
        alpha: usize::try_from(i64::midpoint(electrons, unpaired))
            .map_err(|_| invalid("valence occupation overflow"))?,
        beta: usize::try_from((electrons - unpaired) / 2)
            .map_err(|_| invalid("valence occupation overflow"))?,
    })
}

/// Plan one solve without radial quadrature, guesses or SCF.
///
/// # Errors
/// Refuses invalid SCF/quadrature controls, a level shift outside `[0, 1]`,
/// an impossible or unfitting valence population (restricted spin requires
/// equal positive populations), more AOs than the general evaluator admits,
/// checked size overflow and cancellation.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    spin: Spin,
) -> Result<WorkPlan> {
    settings.model.validate(ctx)?;
    if !(0.0..=1.0).contains(&settings.level_shift) {
        return Err(invalid("level shift requires a finite value in [0,1] Ha"));
    }
    let occupation = occupation(mol, sites)?;
    let functions = basis.n_functions();
    if occupation.alpha == 0
        || occupation.beta > occupation.alpha
        || occupation.alpha > functions
        || (spin == Spin::Restricted && occupation.alpha != occupation.beta)
    {
        return Err(invalid(
            "positive valence populations must fit the basis; restricted KS requires alpha=beta",
        ));
    }
    let integral_bytes = general::workspace_bytes(basis, false)?;
    let n = functions as u64;
    let overflow = || invalid("contributed general model workspace size overflow");
    let eri_bytes = n
        .checked_pow(4)
        .and_then(|x| x.checked_mul(8))
        .ok_or_else(overflow)?;
    let matrix_bytes = n.checked_mul(n).and_then(|x| x.checked_mul(8));
    let contribution_bytes = matrix_bytes
        .and_then(|m| m.checked_mul(8))
        .and_then(|bytes| bytes.checked_add(4096))
        .and_then(|bytes| bytes.checked_add(settings.contribution_workspace_bytes))
        .and_then(|bytes| bytes.checked_add((1 << 20) - 1))
        .map(|bytes| bytes / (1 << 20) * (1 << 20))
        .ok_or_else(overflow)?;
    let solver_bytes = WORKSPACE_BYTES
        .checked_add(integral_bytes)
        .and_then(|bytes| bytes.checked_add(eri_bytes))
        .ok_or_else(overflow)?;
    let memory_bytes = contribution_bytes
        .checked_add(solver_bytes)
        .and_then(|bytes| bytes.checked_add(RESULT_BYTES))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(overflow)?;
    ctx.check_cancelled()?;
    Ok(WorkPlan {
        functions,
        occupation,
        integral_bytes,
        eri_bytes,
        solver_bytes,
        contribution_bytes,
        result_bytes: RESULT_BYTES,
        memory_bytes,
    })
}

/// Solve valence restricted/unrestricted contributed SCF on the general model.
///
/// Callback name and exchange fraction are captured once; finite symmetric
/// potentials must match the AO dimension and restricted spin potentials must
/// agree. Dense native ERIs, ordinary DIIS (coupled-spin when unrestricted),
/// zero field and no stability or Newton fallback.
///
/// # Errors
/// Applies [`work_plan`] and complete admission, then propagates the valence
/// guess, general-evaluator (domain, quadrature, memory), callback,
/// retained-rank, SCF and cancellation failures. No partial reference is
/// returned; every nonescaped owner is released.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    spin: Spin,
    contribution: &dyn FockContribution,
) -> Result<KohnSham<'ctx>> {
    ctx.check_cancelled()?;
    let metadata = adapter::metadata(contribution)?;
    let plan = work_plan(ctx, mol, basis, sites, settings, spin)?;
    ctx.memory().check(plan.memory_bytes)?;
    let initial = settings.model.initial(ctx, mol, basis, sites)?;
    solve(
        ctx,
        mol,
        basis,
        sites,
        Solve {
            settings,
            spin,
            metadata,
            plan,
            supplied: None,
            initial: initial.as_ref(),
        },
        contribution,
    )
}

/// One planned solve; derivative assemblers supply their accepted terms.
struct Solve<'a> {
    settings: Settings,
    spin: Spin,
    metadata: Metadata,
    plan: WorkPlan,
    supplied: Option<analytic::Terms>,
    initial: Option<&'a Matrix<f64>>,
}

fn solve<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    job: Solve<'_>,
    contribution: &dyn FockContribution,
) -> Result<KohnSham<'ctx>> {
    let Solve {
        settings,
        spin,
        metadata,
        plan,
        supplied,
        initial,
    } = job;
    iterate(
        ctx,
        mol,
        basis,
        Iteration {
            settings: settings.record(),
            general: Some(settings.model),
            spin,
            quote: plan.quote(),
            initial,
            unscreened: false,
        },
        contribution,
        metadata,
        |stage| match supplied {
            Some(model) => Ok(model),
            None => model::terms(stage, mol, basis, sites, settings.model.quadrature),
        },
    )
}

#[cfg(test)]
mod tests;
