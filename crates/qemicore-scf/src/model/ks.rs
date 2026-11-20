//! Native contributed valence SCF on the explicit extended ECP model domain.
//!
//! The caller supplies a variationally consistent energy/potential pair for the
//! actual valence density in the ordered Gaussian basis. No grid, functional,
//! core density, response or ordinary HF/property reference is inferred. The
//! mutable contribution update hook is not used; internal variables must converge
//! within `evaluate`. Matrix checks cannot certify that physical contract.

use super::{RESULT_BYTES, WORKSPACE_BYTES, extended, invalid, scf_settings};
use crate::{
    driver::{density_from_coefficients, diagonalize, prepare_model},
    finite_basis::contributed::adapter,
    fock::FockContribution,
    uhf::{SpinChannel, UhfResult},
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx, schema::error_term::ConfidenceBasis};
use qemicore_ints::relativistic::semilocal::{Site, analytic};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

mod reference;
mod stability;
pub use reference::KohnSham;
pub mod general;
pub mod gradient;
pub mod response;

/// Spin constraint, not a physical spin-purity certificate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    /// Equal spin populations and a common closed-shell orbital frame.
    Restricted,
    /// Independent spin densities, including an empty beta channel.
    Unrestricted,
}

/// Bounded model controls and isolated transient callback admission.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Native extended radial envelope and SCF controls.
    pub model: extended::Settings,
    /// Explicit virtual-orbital level shift in Ha, 0..=1. Default zero preserves
    /// the unshifted path. Only iteration is shifted; final residuals, energies
    /// and orbital eigenvalues use the physical unshifted Fock matrices.
    pub level_shift: f64,
    /// Extra callback bytes beyond eight AO matrices plus 4096 bytes, rounded
    /// together to a MiB class. Persistent callback inputs are caller-funded.
    pub contribution_workspace_bytes: u64,
    /// Internal stability analysis of an unrestricted solution on the
    /// Kohn–Sham orbital Hessian (the term's density kernel included), and,
    /// in `Follow` mode, re-convergence along a descent direction. `None`
    /// (the default) analyses nothing and leaves every solve as it was.
    /// Real rotations only: complex and spin-flip classes are not examined.
    pub stability: Option<crate::stability::StabilitySettings>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: extended::Settings::default(),
            level_shift: 0.0,
            contribution_workspace_bytes: 0,
            stability: None,
        }
    }
}

/// Native assembly/solver peak plus independently funded output and callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkPlan {
    /// Native radial plan and validated valence occupations.
    pub integrals: analytic::extended::WorkPlan,
    /// Temporary solver allowance including actual radial work.
    pub solver_bytes: u64,
    /// Isolated callback allowance, retained by any escaped context clone.
    pub contribution_bytes: u64,
    /// Retained immutable reference allowance, released on reference drop.
    pub result_bytes: u64,
    /// Complete additional admission, excluding already funded caller inputs.
    pub memory_bytes: u64,
}

/// Conjugate-gradient iterations per Newton step on the unrestricted solve,
/// against the driver's default of 20. A soft Kohn–Sham mode makes the
/// preconditioned system ill conditioned: on the FeCl²⁺ PBE sextet the
/// curvature along the step falls to 6e-5, every step near convergence used
/// all 20, and the truncated steps converged linearly (5% per two
/// iterations), while the model's predicted decrease matched the achieved
/// one to a few per cent, so the Hessian itself was right. CG stops at its
/// tolerance, so the cap costs only the steps that need it.
///
/// Soft-mode deflation ([`crate::soscf::SoftModes`]) was built to retire
/// this cap and does not, measured on 2026-11-08 (release, fine grid,
/// convergence 1e-10): with the cap at the driver's 20 the plain step fails
/// at 256 iterations (residual 1.5e-8), the deflated one converges in 47
/// (the variants tried, one to four modes, refresh tolerance 1e-4 or 1e-5,
/// an earlier trigger, a separate soft radius, undoing rejected steps and
/// Levenberg damping, took 45 to 57), and this cap takes 44 with 519
/// Hessian-vector products against 600 to 900 deflated. The soft
/// valley is anharmonic and curved (the softest eigenvalue moves from 1e-6
/// to 2e-5 along it), so the exact soft-subspace Newton step overshoots
/// where CG's early stop regularizes. With this cap no step is truncated,
/// deflation never engages and this solve is what it was.
const MAX_MICRO: usize = 100;

/// Uncalibrated physical and supplied-contribution errors.
pub const UNCERTAINTY_OMISSION: &str = "Valence ECP KS: functional/grid and supplied energy/potential consistency, core-density corrections, basis/ECP transferability, spin-orbit and SCF root/stability errors are not estimated; no all-electron absolute-energy or physical-accuracy certificate";

/// Plan the actual native radial peak without radial quadrature or SCF.
/// Local-operator validation uses bounded temporary planning storage. The quoted
/// total is an admission envelope, not an allocation/RSS prediction.
///
/// # Errors
/// Refuses invalid native settings, models, envelopes or valence populations;
/// restricted spin requires equal positive populations. Checked size overflow,
/// planning memory and cancellation failures propagate. Retained overlap rank
/// and numerical convergence are checked during execution, not promised here.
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
    let integrals = analytic::extended::work_plan(
        ctx,
        mol,
        basis,
        sites,
        settings.model.envelope,
        analytic::DirectionalSettings {
            value: settings.model.radial(),
            ..analytic::DirectionalSettings::default()
        },
    )?;
    let occ = integrals.occupation;
    if occ.alpha == 0
        || occ.beta > occ.alpha
        || occ.alpha > integrals.functions
        || (spin == Spin::Restricted && occ.alpha != occ.beta)
    {
        return Err(invalid(
            "positive valence populations must fit the basis; restricted KS requires alpha=beta",
        ));
    }
    // Native domain bounds n<=32; only the caller's extra quota is unbounded.
    let matrix_bytes = 8 * (integrals.functions * integrals.functions) as u64;
    let contribution_bytes = settings
        .contribution_workspace_bytes
        .checked_add(8 * matrix_bytes + 4096)
        .and_then(|bytes| bytes.checked_add((1 << 20) - 1))
        .map(|bytes| bytes / (1 << 20) * (1 << 20))
        .ok_or_else(|| invalid("contribution workspace size overflow"))?;
    let solver_bytes = WORKSPACE_BYTES + integrals.value_bytes;
    let memory_bytes = contribution_bytes
        .checked_add(solver_bytes + RESULT_BYTES)
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| invalid("contributed model workspace size overflow"))?;
    ctx.check_cancelled()?;
    Ok(WorkPlan {
        integrals,
        solver_bytes,
        contribution_bytes,
        result_bytes: RESULT_BYTES,
        memory_bytes,
    })
}

/// Solve native valence restricted/unrestricted contributed SCF.
/// Uses core guesses, dense ERIs, coupled-spin DIIS for unrestricted states,
/// zero field and no HF stability/Newton fallback. Callback name/exchange are
/// captured once; finite symmetric potentials must match the AO dimension and
/// restricted spin potentials must agree. Callback transient allocations must
/// use the provided context; this is a quota contract, not an allocator sandbox.
///
/// # Errors
/// Applies [`work_plan`], complete admission and retained-rank checks, and
/// propagates integral/refinement, callback, cancellation and SCF failures.
/// Failure returns no partial reference and releases all nonescaped owners.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    spin: Spin,
    contribution: &dyn FockContribution,
) -> Result<KohnSham<'ctx>> {
    solve(
        ctx,
        mol,
        basis,
        sites,
        settings,
        spin,
        contribution,
        None,
        false,
    )
}

// Only native derivative assemblers may substitute already validated terms.
// Public energy solves retain their original adaptive value-mesh assembly.
fn solve<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    spin: Spin,
    contribution: &dyn FockContribution,
    supplied: Option<analytic::Terms>,
    unscreened: bool,
) -> Result<KohnSham<'ctx>> {
    ctx.check_cancelled()?;
    let metadata = adapter::metadata(contribution)?;
    let plan = work_plan(ctx, mol, basis, sites, settings, spin)?;
    iterate(
        ctx,
        mol,
        basis,
        Iteration {
            settings,
            general: None,
            spin,
            quote: Quote {
                functions: plan.integrals.functions,
                solver_bytes: plan.solver_bytes,
                contribution_bytes: plan.contribution_bytes,
                result_bytes: plan.result_bytes,
                memory_bytes: plan.memory_bytes,
            },
            initial: None,
            unscreened,
        },
        contribution,
        metadata,
        |stage| match supplied {
            Some(model) => Ok(model),
            None => analytic::extended::terms(
                stage,
                mol,
                basis,
                sites,
                settings.model.envelope,
                settings.model.radial(),
            ),
        },
    )
}

/// The admission one contributed solve holds, from either model's plan.
#[derive(Debug, Clone, Copy)]
struct Quote {
    functions: usize,
    solver_bytes: u64,
    contribution_bytes: u64,
    result_bytes: u64,
    memory_bytes: u64,
}

/// Everything but the model terms that one contributed solve is driven by.
#[derive(Clone, Copy)]
struct Iteration<'a> {
    /// Recorded controls; `settings.model.scf` and the level shift are read.
    settings: Settings,
    /// The general-evaluator controls when the terms come from it.
    general: Option<super::general::Settings>,
    spin: Spin,
    quote: Quote,
    /// A spin-summed starting density instead of the core guess.
    initial: Option<&'a qemicore_tensor::dense::Matrix<f64>>,
    unscreened: bool,
}

// The unrestricted starting densities: the core orbitals filled per spin, or
// a supplied total density split evenly.
fn spin_guess(
    coefficients: Option<&qemicore_tensor::dense::Matrix<f64>>,
    initial: Option<&qemicore_tensor::dense::Matrix<f64>>,
    occ: qemicore_mol::Occupation,
    nbf: usize,
) -> Result<[qemicore_tensor::dense::Matrix<f64>; 2]> {
    Ok(match (coefficients, initial) {
        (Some(c), _) => [
            density_from_coefficients(c, occ.alpha, nbf, 1.),
            density_from_coefficients(c, occ.beta, nbf, 1.),
        ],
        (None, Some(p)) => {
            let half = p.axpy(-0.5, p)?;
            [half.clone(), half]
        }
        (None, None) => unreachable!("a guess is always present"),
    })
}

// The shared contributed iteration: admission, model assembly inside the
// solver stage, core (or supplied) guess and the native RHF/UHF loops.
fn iterate<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    run: Iteration<'_>,
    contribution: &dyn FockContribution,
    metadata: crate::finite_basis::contributed::Metadata,
    assemble: impl FnOnce(&Ctx) -> Result<analytic::Terms>,
) -> Result<KohnSham<'ctx>> {
    let Iteration {
        settings,
        general,
        spin,
        quote,
        initial,
        unscreened,
    } = run;
    ctx.memory().check(quote.memory_bytes)?;
    let memory = Reservation::new(ctx, quote.result_bytes)?;
    let work = ctx
        .child("model-ks/solver")
        .reserve_memory(quote.solver_bytes)?;
    let term = adapter::Checked::new(
        contribution,
        ctx.child("model-ks/contribution")
            .reserve_memory(quote.contribution_bytes)?,
        metadata,
        quote.functions,
        spin == Spin::Restricted,
    );
    let _scratch = Reservation::new(&work, WORKSPACE_BYTES)?;
    let stage = work.stage("scf/model/ks");
    let model = assemble(stage.ctx())?;
    let mut scf = scf_settings(settings.model.scf);
    scf.level_shift = settings.level_shift;
    // The unrestricted solve keeps the second-order rescue when the term
    // supplies its density kernel, so a Newton step is taken on the Kohn–Sham
    // surface. Bit-identical wherever DIIS converges (the rescue engages only
    // on a stall). Without it DIIS parks on a soft mode: the LANL2DZ FeCl²⁺
    // PBE sextet, lowest Kohn–Sham Hessian eigenvalue 2.6e-4, sat on plateaus
    // near 1e-7 and failed at 256 iterations on the fine grid once Fe's inner
    // shells kept their full angular degree (the old grid escaped its own
    // plateau at iteration 100 by chance). With it: 44 iterations to 4e-13.
    // B3LYP, whose DIIS stopped on a saddle 9.8e-3 Eh up, now reaches the
    // minimum PySCF reports without a stability follow: the trust-region
    // step descends along negative curvature where DIIS does not.
    if spin == Spin::Unrestricted && contribution.density_kernel().is_some() {
        scf.second_order.mode = crate::soscf::SecondOrderMode::OnStall;
        scf.second_order.max_micro = MAX_MICRO;
    }
    let prepare = if unscreened {
        crate::driver::prepare_model_unscreened
    } else {
        prepare_model
    };
    let prep = prepare(stage.ctx(), mol, basis, scf, &model.hamiltonian)?;
    let occ = model.hamiltonian.occupation;
    let coefficients = if let Some(initial) = initial {
        super::initial::validate_density(initial, prep.nbf)?;
        None
    } else {
        Some(diagonalize(stage.ctx(), &prep.h_core, &prep.x)?.1)
    };
    let mut state = match spin {
        Spin::Restricted => {
            let density = match (&coefficients, initial) {
                (Some(c), _) => density_from_coefficients(c, occ.alpha, prep.nbf, 2.),
                (None, Some(p)) => p.clone(),
                (None, None) => unreachable!("a guess is always present"),
            };
            restricted(crate::rhf::iterate(
                stage.ctx(),
                prep,
                density,
                occ.alpha,
                scf,
                Some(&term),
            )?)?
        }
        Spin::Unrestricted => stability::solve(
            stage.ctx(),
            &prep,
            spin_guess(coefficients.as_ref(), initial, occ, prep.nbf)?,
            occ,
            scf,
            stability::Terms {
                term: &term,
                contribution,
            },
            settings.stability,
        )?,
    };
    for error in &mut state.budget.terms {
        error.basis = ConfidenceBasis::Heuristic;
        error.source =
            Some("valence ECP KS stationarity residual, not an energy-error bound".into());
    }
    state.budget.omitted.extend([
        "model quadrature and ERI screening error".into(),
        UNCERTAINTY_OMISSION.into(),
    ]);
    drop(stage);
    ctx.check_cancelled()?;
    Ok(KohnSham {
        state,
        model,
        settings,
        general,
        spin,
        contribution: metadata,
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
        s_squared: 0.,
        s_squared_exact: 0.,
        budget: r.budget,
        stability: None,
        fitting: None,
    })
}
