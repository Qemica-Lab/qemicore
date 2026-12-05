//! Closed-shell restricted Hartree–Fock.
//!
//! The walking skeleton: every architectural decision
//! is exercised here on a problem whose answer is known. `Ctx` threads
//! through, allocation is budgeted, reductions go through the deterministic
//! path, and the result carries an error budget and a provenance trail.
//!
//! RHF is written as the special case it is — the spin-general
//! [`crate::fock::Density`] carries the restricted variant, so UHF adds a branch
//! rather than a parallel driver.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::Orbitals;
use qemicore_ints::relativistic::semilocal;
use qemicore_ints::{EriArray, IntegralEngine};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use crate::diis::Diis;
use crate::driver::{
    commutator_error, density_from_coefficients, diagonalize, diagonalize_shifted, ensure_finite,
    prepare, trace_product,
};
use crate::fock::{Density as FockDensity, Evaluated, FockContribution};
use crate::guess::{Guess, GuessInputs, seed};
use crate::incremental::Incremental;
use crate::soscf::{self, SecondOrderMode, SoftModes, Stall, TrustRegion};
use crate::stability::{self, Report, StabilityMode, StabilitySettings};
use crate::warmup::Plan;

pub use crate::driver::ScfSettings;

use crate::driver::FittingInfo;

pub(crate) const MODEL_WORKSPACE_BYTES: u64 = 16 << 20;

pub mod analytic_model;

/// Controls for bounded synthetic-model RHF, not physical ECP jobs.
/// The core guess, dense native ERIs, zero field, ordinary DIIS and no stability
/// analysis are fixed. Defaults for the four SCF controls follow [`ScfSettings`].
#[derive(Debug, Clone, Copy)]
pub struct ModelSettings {
    /// Stationarity threshold in `[1e-12,1e-6]`; not an energy-error bound.
    pub convergence: f64,
    /// Iteration limit in `1..=256`.
    pub max_iterations: u32,
    /// Overlap eigenvalue cutoff in `[1e-12,1e-4]`.
    pub linear_dependency_threshold: f64,
    /// Retained DIIS history length in `2..=16`.
    pub diis_space: usize,
    /// Bounded projector mesh controls and diagnostics, not certified errors.
    pub quadrature: semilocal::Settings,
}

impl Default for ModelSettings {
    fn default() -> Self {
        let scf = ScfSettings::default();
        Self {
            convergence: scf.convergence,
            max_iterations: scf.max_iterations,
            linear_dependency_threshold: scf.linear_dependency_threshold,
            diis_space: scf.diis_space,
            quadrature: semilocal::Settings::default(),
        }
    }
}

/// RHF for a user-supplied unvalidated model, never a physical ECP certificate.
#[derive(Debug)]
pub struct ModelRhfResult {
    /// Converged valence RHF state. Its numeric budget is a heuristic residual
    /// scale only: quadrature, basis, model and correlation errors are omitted.
    /// Stability is not analysed; do not infer a ground-state minimum.
    pub scf: RhfResult,
    /// Complete model attraction, effective ion charges/core bookkeeping and
    /// mesh diagnostics used by this SCF, not a correction to all-electron RHF.
    pub model: semilocal::Terms,
}

/// Solve closed-shell RHF with native local/semilocal model potentials.
///
/// Consumes the complete bounded model Hamiltonian and valence occupation,
/// without changing physical atoms or molecular charge. Overlap, kinetic and
/// dense ERIs use the native engine; the core-Hamiltonian guess avoids using
/// all-electron atomic densities for a valence model. The ordinary RHF
/// iteration is shared, not reimplemented. Model matrices and quadrature
/// diagnostics are returned with the state; no physical parameter/basis pair
/// is validated, no CLI/workflow job is enabled, and no force is computed.
///
/// # Errors
/// Inherits [`semilocal::terms`] limits (32 atoms/shells/AOs and bounded s/p/d
/// projector scaling), cancellation and quadrature refusals. Requires positive
/// equal alpha/beta valence occupations, settings within their documented
/// ranges, and sufficient independent orbitals. Reserves 16 MiB for bounded
/// SCF arrays and scratch plus temporary integral/model reservations. Returns
/// the ordinary structured nonconvergence/numeric errors on SCF failure.
pub fn run_model(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[semilocal::Site<'_>],
    settings: ModelSettings,
) -> Result<ModelRhfResult> {
    let ctx = ctx.child("scf/model");
    ctx.check_cancelled()?;
    validate_model_settings(settings)?;
    let model = {
        // Retain the original admission class during model assembly. The
        // SCF helper then admits its own workspace after this scope releases.
        let _memory = Reservation::new(&ctx, MODEL_WORKSPACE_BYTES)?;
        semilocal::terms(&ctx, mol, basis, sites, settings.quadrature)?
    };
    solve_model(&ctx, mol, basis, model, settings)
}

pub(crate) fn validate_model_settings(settings: ModelSettings) -> Result<()> {
    if !(1e-12..=1e-6).contains(&settings.convergence)
        || !(1..=256).contains(&settings.max_iterations)
        || !(1e-12..=1e-4).contains(&settings.linear_dependency_threshold)
        || !(2..=16).contains(&settings.diis_space)
    {
        return Err(QError::InvalidInput {
            field: "scf.model".into(),
            message: "model RHF controls exceed their documented ranges".into(),
        });
    }
    Ok(())
}

// Internal only: callers must assemble/validate these terms for mol/basis
// through the native semilocal API. This lets the derivative path solve on
// its exact accepted mesh instead of recomputing a potentially different one.
pub(crate) fn solve_model(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: semilocal::Terms,
    settings: ModelSettings,
) -> Result<ModelRhfResult> {
    let scf = solve_model_hamiltonian(ctx, mol, basis, &model.hamiltonian, settings)?;
    Ok(ModelRhfResult { scf, model })
}

// The mesh/report representation does not enter the shared SCF arithmetic.
fn solve_model_hamiltonian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    hamiltonian: &qemicore_ints::relativistic::ecp::LocalTerms,
    settings: ModelSettings,
) -> Result<RhfResult> {
    solve_model_hamiltonian_from(ctx, mol, basis, hamiltonian, settings, None)
}

// As above, from a supplied spin-summed starting density (a valence guess)
// instead of the core Hamiltonian's orbitals.
pub(crate) fn solve_model_hamiltonian_from(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    hamiltonian: &qemicore_ints::relativistic::ecp::LocalTerms,
    settings: ModelSettings,
    initial: Option<&Matrix<f64>>,
) -> Result<RhfResult> {
    ctx.check_cancelled()?;
    validate_model_settings(settings)?;
    let _memory = Reservation::new(ctx, MODEL_WORKSPACE_BYTES)?;
    let occ = hamiltonian.occupation;
    if occ.alpha == 0 || occ.alpha != occ.beta {
        return Err(QError::InvalidInput {
            field: "scf.model.occupation".into(),
            message: "model RHF requires positive equal valence alpha/beta occupations".into(),
        });
    }
    let mut scf_settings = ScfSettings {
        convergence: settings.convergence,
        max_iterations: settings.max_iterations,
        linear_dependency_threshold: settings.linear_dependency_threshold,
        diis_space: settings.diis_space,
        guess: crate::guess::InitialGuess::Core,
        electric_field: [0.0; 3],
        fock: crate::driver::FockBuild::Dense,
        level_shift: 0.0,
        keep_integrals: false,
        ..ScfSettings::default()
    };
    scf_settings.second_order.mode = SecondOrderMode::Off;
    scf_settings.stability.mode = StabilityMode::Off;
    let prep = crate::driver::prepare_model(ctx, mol, basis, scf_settings, hamiltonian)?;
    let density = if let Some(initial) = initial {
        crate::model::initial::validate_density(initial, prep.nbf)?;
        initial.clone()
    } else {
        let (_, coefficients) = diagonalize(ctx, &prep.h_core, &prep.x)?;
        let half = density_from_coefficients(&coefficients, occ.alpha, prep.nbf, 1.0);
        half.axpy(1.0, &half)?
    };
    let mut scf = iterate(ctx, prep, density, occ.alpha, scf_settings, None)?;
    for term in &mut scf.budget.terms {
        term.basis = ConfidenceBasis::Heuristic;
        term.source = Some("model RHF stationarity residual scale; quadrature, basis, model and correlation errors are not bounded".into());
    }
    ctx.check_cancelled()?;
    Ok(scf)
}

/// A converged (or failed) RHF calculation.
#[derive(Debug, Clone)]
pub struct RhfResult {
    /// Total energy, in Hartree.
    pub energy_total: f64,
    /// Electronic energy, in Hartree.
    pub energy_electronic: f64,
    /// Nuclear repulsion, in Hartree.
    pub energy_nuclear: f64,
    /// Orbital energies, occupied block first and ascending within each block.
    /// A converged non-Aufbau root need not be globally energy ordered.
    pub orbital_energies: Vec<f64>,
    /// Molecular orbital coefficients, columns in the same order.
    pub coefficients: Matrix<f64>,
    /// Converged density `P = 2 Σ_occ C Cᵀ`.
    pub density: Matrix<f64>,
    /// Iterations performed.
    pub iterations: u32,
    /// Final DIIS error norm.
    pub residual: f64,
    /// Doubly occupied orbital count.
    pub n_occupied: usize,
    /// Error budget for this result.
    pub budget: Budget,
    /// What stability analysis found, or `None` if it was not run.
    pub stability: Option<Report>,
    /// The exact two-electron integrals the SCF was built on, when the caller
    /// asked to keep them (`ScfSettings::keep_integrals`). `None` otherwise —
    /// an `nbf⁴` array is not something every single point should carry.
    ///
    /// Held in the storage the SCF used: packed when the engine has packed
    /// storage, so a consumer that reads the packed form (MP2) never
    /// allocates `n⁴`. It reads as the full array (`&*eri`, bitwise the dense
    /// one) for every consumer that indexes it directly.
    pub eri: Option<EriArray>,
    /// What density fitting produced, when the Fock builds were fitted
    /// (`ScfSettings::fock`); `None` for the exact dense path.
    pub fitting: Option<FittingInfo>,
    /// The fitted tensor the Fock builds read and the inverse root of the
    /// fitting metric it absorbed, when the caller asked to keep them
    /// (`ScfSettings::keep_fit`) and the builds were fitted. What the
    /// analytic gradient of the fitted energy is assembled from
    /// ([`crate::grad::analytic::two_electron_term_with`]); shared, so a
    /// clone of the result does not copy the tensor.
    pub fit: Option<std::sync::Arc<qemicore_ints::df::FitFactors>>,
}

impl RhfResult {
    /// Highest occupied orbital energy, if any orbital is occupied.
    #[must_use]
    pub fn homo(&self) -> Option<f64> {
        self.n_occupied
            .checked_sub(1)
            .and_then(|i| self.orbital_energies.get(i))
            .copied()
    }

    /// Lowest unoccupied orbital energy, if one exists.
    #[must_use]
    pub fn lumo(&self) -> Option<f64> {
        self.orbital_energies.get(self.n_occupied).copied()
    }
}

/// Run closed-shell RHF to convergence.
///
/// # Errors
/// Returns [`QError::ScfNoConvergence`] if the iteration limit is reached,
/// [`QError::Cancelled`] on cancellation, or a propagated error from the
/// integral engine or linear algebra.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
) -> Result<RhfResult> {
    run_with(ctx, mol, basis, engine, settings, None)
}

/// Run closed-shell SCF with an extra Fock contribution.
///
/// `contribution` is how density-functional theory enters: it supplies the
/// exchange-correlation energy and potential, and reports what fraction of exact
/// exchange to keep. Passing `None` is ordinary Hartree–Fock, and takes the same
/// arithmetic path it did before this parameter existed — asserted bitwise.
///
/// # Errors
/// As [`run`], plus any error the contribution raises.
pub fn run_with(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    contribution: Option<&dyn FockContribution>,
) -> Result<RhfResult> {
    let ctx = ctx.child("scf");
    let n_occ = mol.n_occupied_closed_shell()?;
    let prep = prepare(&ctx, mol, basis, engine, settings, n_occ)?;
    // The stability analysis this run ends with is admitted whole here, on
    // the quote a planner prices it with: a run that could not analyse what
    // it converged is refused before it converges it, and before it pays for
    // a starting density. The orthogonalizer's columns, known as soon as the
    // preparation returns, are the orbitals the analysis will rotate.
    if contribution.is_none() && settings.stability.mode != StabilityMode::Off {
        stability::admit_analysis(
            &ctx,
            prep.nbf,
            prep.x.cols(),
            stability::Determinant::Restricted { occupied: n_occ },
            settings.stability.classes,
        )?;
    }

    // Seed from the configured guess. Starting from a zero density would make
    // the first Fock build the bare core Hamiltonian, i.e. silently hard-wire
    // `InitialGuess::Core` — which is exactly the choice this parameter exists
    // to let the caller avoid.
    let occ = mol.occupation()?;
    let Guess {
        alpha: p_alpha_guess,
        beta: p_beta_guess,
    } = seed(
        &ctx,
        settings.guess,
        &GuessInputs {
            mol,
            basis,
            engine,
            h_core: &prep.h_core,
            overlap: &prep.overlap,
            x: &prep.x,
            occ,
        },
    )?;
    // RHF works with the spin-summed density, so the two halves recombine here.
    let density = p_alpha_guess.axpy(1.0, &p_beta_guess)?;
    iterate(&ctx, prep, density, n_occ, settings, contribution)
}

// One iteration for both all-electron and model RHF. Preparation and guesses
// own the occupation/physical-charge distinction; loop arithmetic is unchanged.
pub(crate) fn iterate(
    ctx: &Ctx,
    prep: crate::driver::Prepared,
    density: Matrix<f64>,
    n_occ: usize,
    settings: ScfSettings,
    contribution: Option<&dyn FockContribution>,
) -> Result<RhfResult> {
    let mut result = iterate_operators(
        ctx,
        prep.operators(),
        density,
        n_occ,
        settings,
        contribution,
    )?;
    // Only the native owner can export its exact integrals. Move them once,
    // in the storage they were built in, without teaching the shared
    // iteration about Gaussian storage or cloning nbf^4.
    match (prep.eri, prep.fit_root) {
        // The fit, in the storage the Fock builds read, for its gradient.
        (qemicore_ints::Repulsion::FittedPacked(fitted), Some(root)) if settings.keep_fit => {
            result.fit = Some(std::sync::Arc::new(qemicore_ints::df::FitFactors {
                fitted,
                root,
            }));
        }
        (eri, _) if settings.keep_integrals => result.eri = eri.into_exact(),
        _ => {}
    }
    Ok(result)
}

// The SCF cycle is one algorithm: integrals, guess, iterate, converge. Splitting
// it across helpers to satisfy a line count would scatter the loop-carried state
// (density, DIIS history, residual) into argument lists and make the ordering
// constraints — which is what determinism depends on — harder to see,
// not easier.
#[allow(clippy::too_many_lines)]
pub(crate) fn iterate_operators(
    ctx: &Ctx,
    prep: crate::driver::Operators<'_>,
    mut density: Matrix<f64>,
    n_occ: usize,
    settings: ScfSettings,
    contribution: Option<&dyn FockContribution>,
) -> Result<RhfResult> {
    let nbf = prep.nbf;

    let mut diis = Diis::new(settings.diis_space);
    // Density-difference builds on the direct path; the exact builders elsewhere.
    let mut builder = Incremental::new();
    let mut residual = f64::INFINITY;

    // Second-order state. `orbitals` carries the coefficients forward because a
    // Newton step rotates the *previous* orbitals rather than diagonalizing a
    // new Fock matrix — there is nothing to diagonalize until the step is taken.
    let mut orbitals: Option<Matrix<f64>> = None;
    let mut stall = Stall::new(settings.second_order);
    let mut trust = TrustRegion::new(settings.second_order);
    let mut soft = SoftModes::new(settings.soft_modes);
    let mut newton = settings.second_order.mode == SecondOrderMode::Always;
    // Carries a step's prediction to the next iteration, where the energy that
    // tests it finally exists.
    let mut pending: Option<(f64, f64, bool)> = None;
    let mut follows = 0_u32;
    // A Hartree–Fock prelude and a cheaper evaluation of the term before the
    // term itself, when the term offers them (`crate::warmup`).
    let mut stages = crate::warmup::Stages::new(
        contribution,
        settings.warmup,
        settings.carried_start,
        settings.convergence,
    );

    for iteration in 1..=settings.max_iterations {
        ctx.check_cancelled()?;

        let plan = stages.plan();
        // The prelude is Hartree–Fock; every other stage carries the term's
        // exact exchange, which its cheaper evaluation shares.
        let hybrid = if plan == Plan::Prelude {
            1.0
        } else {
            contribution.map_or(1.0, FockContribution::exact_exchange)
        };
        // After the first iteration the density is the occupied orbitals' outer
        // product, and the fitted exchange can take them directly instead of
        // recovering them from the density. The dense path ignores them.
        let occupied = orbitals.as_ref().map(|c| Orbitals {
            coefficients: c,
            occupied: n_occ,
            scale: 2.0,
        });
        let g = if (hybrid - 1.0).abs() < f64::EPSILON {
            // The pure path, untouched. `build_g` accumulates `J − ½K` term by
            // term, which is not bitwise the same as forming them separately and
            // combining, so Hartree–Fock keeps the arithmetic it had. On a
            // direct handle the wrapper builds from the density difference.
            builder.build_g(ctx, prep.eri, &density, occupied)?
        } else if hybrid == 0.0 {
            // A pure functional has no exact exchange, and this branch used to
            // compute the full K anyway and scale it by `-0.0` — half of every
            // ERI sweep spent on a matrix that was multiplied away. `build_j`'s
            // J accumulator is bitwise `build_jk`'s (asserted in its tests);
            // skipping the `axpy(-0.0, K)` is exact because `x + (-0.0 * k)`
            // can differ from `x` only in the sign of a zero, and the A/B
            // matrix in CI pins the energies to the bit anyway.
            builder.build_j(ctx, prep.eri, &density)?
        } else {
            let (j, k) = builder.build_jk(ctx, prep.eri, &density, occupied)?;
            j.axpy(-0.5 * hybrid, &k)?
        };
        let mut fock = prep.h_core.axpy(1.0, &g)?;

        // E = ½ Σ_μν P_μν (H_μν + F_μν), before any extra contribution.
        let mut energy_electronic =
            0.5 * (trace_product(&density, prep.h_core) + trace_product(&density, &fock));
        // Checked every iteration, not only at convergence. `ensure_finite`'s
        // own message promises to intercept divergence, but its only call used
        // to sit inside the converged branch — where the residual has already
        // passed a `<` comparison that NaN fails, so it could never fire. A
        // diverging run ground through every remaining iteration on NaNs and
        // reported SCF_NO_CONV; now it stops at the iteration that produced
        // the first non-finite energy, with the error that names the cause.
        ensure_finite(energy_electronic + prep.e_nuclear, ctx.scope())?;

        // The extra term enters the Fock matrix *after* the energy expression
        // above, because that expression is `½Tr(P(h + F))` for the two-electron
        // part only. An exchange-correlation energy is not `½Tr(P V_xc)` and
        // folding it in that way is a standard and silent error.
        if let Some(term) = contribution {
            let at = FockDensity::Restricted(&density);
            match plan {
                Plan::Prelude => {}
                Plan::Final => {
                    add_term(&mut energy_electronic, &mut fock, &term.evaluate(ctx, &at)?)?;
                }
                Plan::Approximate => {
                    let cheap = crate::warmup::cheap(&stages)?.evaluate(ctx, &at)?;
                    add_term(&mut energy_electronic, &mut fock, &cheap)?;
                }
                Plan::Corrected => {
                    let cheap = crate::warmup::cheap(&stages)?.evaluate(ctx, &at)?;
                    add_term(&mut energy_electronic, &mut fock, &cheap)?;
                    if let Some((energy, extra)) = stages.correction() {
                        energy_electronic += energy;
                        if let Some(extra) = extra {
                            fock = fock.axpy(1.0, extra.alpha())?;
                        }
                    }
                }
                Plan::Refresh => {
                    let cheap = crate::warmup::cheap(&stages)?.evaluate(ctx, &at)?;
                    let exact = term.evaluate(ctx, &at)?;
                    add_term(&mut energy_electronic, &mut fock, &exact)?;
                    stages.refresh(&exact, &cheap)?;
                }
            }
        }

        let error = commutator_error(&fock, &density, prep.overlap)?;
        residual = error.norm();

        // Score the previous Newton step now that its energy is known, and
        // resize the trust region accordingly.
        if let Some((previous_energy, predicted, at_boundary)) = pending.take() {
            let achieved = previous_energy - (energy_electronic + prep.e_nuclear);
            trust.update(achieved, predicted, at_boundary);
            soft.observe(achieved, predicted);
        }

        // The residual is computed just above to test convergence, and used to
        // be discarded here. It is the number a caller watching an SCF actually
        // wants: the energy can look settled for several iterations while the
        // density is still moving.
        ctx.partial(
            Some(u64::from(iteration)),
            Some(energy_electronic + prep.e_nuclear),
            None,
            Detail::ScfIteration {
                energy: energy_electronic + prep.e_nuclear,
                residual,
            },
        );

        if plan.exact() && iteration > 1 && residual < settings.convergence {
            // Diagonalize the *converged* Fock matrix before returning.
            //
            // Without this the orbitals would be whatever the previous
            // iteration's (pre-DIIS, pre-convergence) Fock produced — for a
            // one-cycle case that is the bare core Hamiltonian, whose
            // eigenvalues look plausible and are wrong. The total energy would
            // still be correct, because it comes from P and F rather than from
            // the orbitals, so nothing else would reveal the error.
            ensure_finite(energy_electronic + prep.e_nuclear, ctx.scope())?;
            let (orbital_energies, coefficients) = crate::driver::occupation::diagonalize(
                ctx,
                &fock,
                prep.x,
                crate::driver::occupation::Occupied {
                    overlap: prep.overlap,
                    density: &density,
                    count: n_occ,
                    scale: 2.,
                    convergence: settings.convergence,
                },
            )?;

            // Convergence proves the gradient vanished, not that this is a
            // minimum. Ask before reporting a number as the answer.
            // Declined outright when an exchange-correlation term is present:
            // every stability class here is built from the Hartree–Fock kernel,
            // so on a DFT solution it answers a question about a different
            // energy. It reported a saddle point for *every* converged DFT
            // calculation, and `Follow` then kicked the orbitals along a
            // meaningless direction and failed the run.
            let report = if contribution.is_some() {
                None
            } else {
                analyse_stability(
                    ctx,
                    &fock,
                    &coefficients,
                    n_occ,
                    prep.eri,
                    settings.stability,
                    follows,
                )?
            };
            if let Some(report) = report {
                // Only a real instability can be followed: the others name
                // solutions outside the space this SCF searches.
                if report.is_followable(settings.stability.threshold)
                    && settings.stability.mode == StabilityMode::Follow
                    && follows < settings.stability.max_follows
                {
                    // Leave the saddle along its descent direction and converge
                    // again from there. DIIS history describes the solution
                    // being abandoned, so it goes too.
                    let direction = internal_direction(
                        ctx,
                        &fock,
                        &coefficients,
                        n_occ,
                        prep.eri,
                        settings.stability,
                    )?;
                    let kicked = soscf::rotate(
                        &coefficients,
                        &soscf::scaled(&direction[0], settings.stability.follow_step),
                        n_occ,
                    )?;
                    density = density_from_coefficients(&kicked, n_occ, nbf, 2.0);
                    orbitals = Some(kicked);
                    diis = Diis::new(settings.diis_space);
                    builder.reset();
                    // The whole convergence apparatus restarts with the new
                    // descent, not just DIIS: the stall detector's best
                    // residual and the projection's history describe the
                    // abandoned solution, and carrying them over made the
                    // Newton rescue fire almost immediately on the fresh
                    // surface — the old residuals read as a hopeless slump.
                    stall = Stall::new(settings.second_order);
                    trust = TrustRegion::new(settings.second_order);
                    soft = SoftModes::new(settings.soft_modes);
                    newton = settings.second_order.mode == SecondOrderMode::Always;
                    follows += 1;
                    continue;
                }
            }

            return Ok(finish(
                energy_electronic,
                prep.e_nuclear,
                orbital_energies,
                coefficients,
                density,
                iteration,
                residual,
                n_occ,
                settings,
                report,
                prep.fitting,
            ));
        }

        // The end of a warm-up stage: the next one iterates a different Fock
        // operator, so the history that accelerated this one goes, as it does
        // when a stability instability is followed.
        let restart = stages.record(residual);
        if restart {
            diis = Diis::new(settings.diis_space);
            builder.reset();
            stall = Stall::new(settings.second_order);
            trust = TrustRegion::new(settings.second_order);
            soft = SoftModes::new(settings.soft_modes);
            newton = settings.second_order.mode == SecondOrderMode::Always;
            pending = None;
        }

        if !newton
            && iteration > 1
            && stall.observe(
                residual,
                iteration,
                settings.max_iterations,
                settings.convergence,
            )
        {
            newton = settings.second_order.mode != SecondOrderMode::Off;
        }

        // The Newton branch needs orbitals to rotate, so the first iteration is
        // always a diagonalization regardless of mode.
        let coefficients = if let Some(current) = orbitals.as_ref().filter(|_| newton) {
            {
                let problem =
                    soscf::Rhf::with_exact_exchange(ctx, &fock, current, n_occ, prep.eri, hybrid)?;
                let step = soft.step(
                    ctx,
                    &problem,
                    trust.radius(),
                    settings.second_order.max_micro,
                )?;
                pending = Some((
                    energy_electronic + prep.e_nuclear,
                    step.predicted_decrease,
                    step.at_boundary,
                ));
                soscf::rotate(current, &step.kappa[0], n_occ)?
            }
        } else {
            {
                // Not at a stage boundary: this Fock matrix belongs to the stage
                // just left, and would be the first entry of the new history.
                if iteration > 1 && !restart {
                    fock = diis.extrapolate(fock, &error)?;
                }
                // Half the spin-summed density is the single-spin density the
                // level shift needs to identify the occupied space.
                let half = density.axpy(-0.5, &density)?;
                let (_, coefficients) = diagonalize_shifted(
                    ctx,
                    &fock,
                    prep.x,
                    prep.overlap,
                    &half,
                    settings.level_shift,
                )?;
                coefficients
            }
        };
        density = density_from_coefficients(&coefficients, n_occ, nbf, 2.0);
        orbitals = Some(coefficients);
    }

    Err(QError::ScfNoConvergence {
        iterations: settings.max_iterations,
        residual,
        threshold: settings.convergence,
        stage: ctx.scope().to_string(),
    })
}

/// Add one evaluation of a Fock term to the energy and the closed-shell Fock
/// matrix.
fn add_term(energy: &mut f64, fock: &mut Matrix<f64>, evaluated: &Evaluated) -> Result<()> {
    *energy += evaluated.energy;
    if let Some(extra) = &evaluated.fock {
        *fock = fock.axpy(1.0, extra.alpha())?;
    }
    Ok(())
}

/// Analyse both instability classes an RHF solution can have.
///
/// Returns `None` when analysis is switched off, which is distinct from a report
/// saying "stable" — a caller must not present "we did not look" as "we looked
/// and it was fine".
pub(crate) fn analyse_stability(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    n_occ: usize,
    eri: &dyn qemicore_tensor::mean_field::TwoElectron<Value = f64>,
    settings: StabilitySettings,
    follows: u32,
) -> Result<Option<Report>> {
    if settings.mode == StabilityMode::Off {
        return Ok(None);
    }
    let mut converged = true;
    let mut search = stability::Search::NONE;
    let mut probe = |problem: &dyn soscf::SecondOrder| -> Result<f64> {
        let mode =
            stability::lowest_mode(ctx, problem, settings.max_iterations, settings.tolerance)?;
        converged &= mode.converged;
        search = search.and(mode.search);
        Ok(mode.eigenvalue)
    };

    // An RHF solution has four rotation classes: singlet or triplet, crossed
    // with real or imaginary. The GHF (spin-flip) question needs no separate
    // probe — its spectrum is the union of the two triplet spectra, so the
    // imaginary triplet is exactly the new information it would bring, at half
    // the parameters. See the note on [`soscf::SpinFlip`].
    //
    // When the interaction can hand over its MO blocks `(ai|bj)` and `(ab|ij)`
    // (stored exact integrals, blocks no larger than the integrals), every
    // class is answered from them: the same operators, and a few hundred
    // products at `O(o²v²)` each instead of a pass over the integrals each
    // (see `soscf::MoRhf`). Otherwise the density route.
    let (occupied, virtual_) = soscf::split_blocks(coefficients, n_occ);
    let held = eri.response_blocks(ctx, &occupied, &virtual_)?;
    drop((occupied, virtual_));
    let mut class = |class: soscf::RhfClass| -> Result<f64> {
        if let Some(blocks) = &held {
            return probe(&soscf::MoRhf::new(
                ctx,
                fock,
                coefficients,
                n_occ,
                blocks,
                class,
            )?);
        }
        match class {
            soscf::RhfClass::Singlet => {
                probe(&soscf::Rhf::new(ctx, fock, coefficients, n_occ, eri)?)
            }
            soscf::RhfClass::Triplet => probe(&soscf::RhfTriplet::new(
                ctx,
                fock,
                coefficients,
                n_occ,
                eri,
            )?),
            soscf::RhfClass::SingletImaginary => probe(&soscf::RhfComplex::new(
                ctx,
                fock,
                coefficients,
                n_occ,
                eri,
            )?),
            soscf::RhfClass::TripletImaginary => probe(&soscf::RhfTripletComplex::new(
                ctx,
                fock,
                coefficients,
                n_occ,
                eri,
            )?),
        }
    };
    let internal = class(soscf::RhfClass::Singlet)?;
    let spin = settings
        .classes
        .real
        .then(|| class(soscf::RhfClass::Triplet))
        .transpose()?;
    let complex = settings
        .classes
        .complex
        .then(|| class(soscf::RhfClass::SingletImaginary))
        .transpose()?;
    let spin_flip = settings
        .classes
        .spin_flip
        .then(|| class(soscf::RhfClass::TripletImaginary))
        .transpose()?;
    drop(held);

    Ok(Some(Report {
        internal,
        spin,
        complex,
        spin_flip,
        converged,
        search,
        follows,
    }))
}

/// The descent direction among restricted rotations.
///
/// Recomputed rather than carried out of [`analyse_stability`], because the
/// direction is only needed on the rare unstable branch and holding it for every
/// converged calculation would cost memory proportional to the orbital space for
/// nothing.
fn internal_direction(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    n_occ: usize,
    eri: &dyn qemicore_tensor::mean_field::TwoElectron<Value = f64>,
    settings: StabilitySettings,
) -> Result<soscf::Rotation> {
    let mode = stability::lowest_mode(
        ctx,
        &soscf::Rhf::new(ctx, fock, coefficients, n_occ, eri)?,
        settings.max_iterations,
        settings.tolerance,
    )?;
    Ok(mode.direction)
}

#[allow(clippy::too_many_arguments)]
fn finish(
    energy_electronic: f64,
    energy_nuclear: f64,
    orbital_energies: Vec<f64>,
    coefficients: Matrix<f64>,
    density: Matrix<f64>,
    iterations: u32,
    residual: f64,
    n_occupied: usize,
    settings: ScfSettings,
    stability: Option<Report>,
    fitting: Option<FittingInfo>,
) -> RhfResult {
    // Every approximation emits a typed error term. RHF's
    // *numeric* term is the convergence residue — a rigorous bound, because the
    // iteration stopped with a measured residual. The basis and method terms are
    // owned by other layers and are absent here rather than guessed:
    // an incomplete budget that says so beats a complete-looking one that
    // invents its terms.
    let mut budget = Budget::new();
    budget.push(ErrorTerm {
        kind: TermKind::Numeric,
        minus: residual.max(settings.convergence),
        plus: residual.max(settings.convergence),
        basis: ConfidenceBasis::Bound,
        coverage: None,
        calibration: None,
        source: Some("SCF convergence residue".into()),
    });
    if let Some(fitting) = fitting {
        budget.push(fitting.error_term());
    }

    RhfResult {
        stability,
        energy_total: energy_electronic + energy_nuclear,
        energy_electronic,
        energy_nuclear,
        orbital_energies,
        coefficients,
        density,
        iterations,
        residual,
        n_occupied,
        budget,
        // The native owner attaches its kept integrals in `iterate`.
        eri: None,
        fitting,
        fit: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ints::{Derivative, OneElectronOperator, SOnlyEngine};
    use qemicore_mol::{Atom, Point};

    fn model_fixture() -> (Molecule, BasisSet, qemicore_basis::ecp::SemilocalEcp) {
        use qemicore_basis::{
            Shell,
            ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
        };
        let mol = Molecule::new(
            vec![
                Atom::new("Na", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(1.4, 0.0, 0.0)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        let basis = BasisSet {
            name: "synthetic valence test".into(),
            shells: (0..2)
                .map(|atom| {
                    Shell::new(
                        0,
                        vec![0.8, 0.4],
                        &[0.7, 0.3],
                        mol.atoms[atom].position,
                        atom,
                    )
                    .unwrap()
                })
                .collect(),
        };
        let local = LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap();
        let channels = (0..=2)
            .map(|l| {
                ProjectorChannel::new(
                    l,
                    [-2, -1, 0, 2]
                        .map(|p| GaussianTerm::new(p, 0.6, 0.05).unwrap())
                        .to_vec(),
                )
                .unwrap()
            })
            .collect();
        (mol, basis, SemilocalEcp::new(local, channels).unwrap())
    }

    fn reference_settings() -> ScfSettings {
        let mut settings = ScfSettings {
            guess: crate::guess::InitialGuess::Core,
            ..ScfSettings::default()
        };
        settings.second_order.mode = SecondOrderMode::Off;
        settings.stability.mode = StabilityMode::Off;
        settings
    }

    #[test]
    fn model_empty_assignments_recover_all_electron_rhf() {
        let (mol, basis) = h2(1.4);
        let got = run_model(&Ctx::new(), &mol, &basis, &[], ModelSettings::default()).unwrap();
        let want = run(
            &Ctx::new(),
            &mol,
            &basis,
            &qemicore_ints::MdEngine,
            reference_settings(),
        )
        .unwrap();
        assert!((got.scf.energy_total - want.energy_total).abs() < 1e-12);
        for (x, y) in got
            .scf
            .density
            .as_slice()
            .iter()
            .zip(want.density.as_slice())
        {
            assert!((x - y).abs() < 1e-12);
        }
        assert!(got.model.refinement.is_empty());
        assert_eq!(got.model.hamiltonian.removed_core_electrons, 0);
        assert_eq!(got.scf.budget.basis(), Some(ConfidenceBasis::Heuristic));
        assert!(got.scf.stability.is_none() && got.scf.fitting.is_none() && got.scf.eri.is_none());
    }

    #[test]
    fn model_valence_occupation_uses_effective_charges_without_changing_atoms() {
        use qemicore_basis::ecp::{LocalEcp, SemilocalEcp};
        let (mol, basis, _) = model_fixture();
        let potential = SemilocalEcp::new(LocalEcp::new(11, 10, vec![]).unwrap(), vec![]).unwrap();
        let got = run_model(
            &Ctx::new(),
            &mol,
            &basis,
            &[semilocal::Site {
                atom: 0,
                potential: &potential,
            }],
            ModelSettings::default(),
        )
        .unwrap();
        // Bare Zeff=1 Na core is a synthetic charge identity, not a physical
        // sodium ECP. Compare with a separately constructed H2 reference.
        let reference = Molecule::new(
            mol.atoms
                .iter()
                .map(|a| Atom::new("H", a.position).unwrap())
                .collect(),
            0,
            1,
        )
        .unwrap();
        let want = run(
            &Ctx::new(),
            &reference,
            &basis,
            &qemicore_ints::MdEngine,
            reference_settings(),
        )
        .unwrap();
        assert!((got.scf.energy_total - want.energy_total).abs() < 1e-12);
        assert_eq!(got.scf.n_occupied, 1);
        assert_eq!(got.model.hamiltonian.effective_charges, vec![1, 1]);
        assert_eq!(got.model.hamiltonian.removed_core_electrons, 10);
        assert_eq!(mol.atoms[0].z, 11);
        assert_eq!(mol.charge, 0);
        assert_eq!(mol.n_electrons().unwrap(), 12);
        assert!(
            run(
                &Ctx::new(),
                &mol,
                &basis,
                &qemicore_ints::MdEngine,
                reference_settings()
            )
            .is_err()
        );
    }

    #[test]
    fn model_atomic_energy_matches_closed_form_one_orbital_expression() {
        use qemicore_basis::{
            Shell,
            ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
        };
        let mol = Molecule::new(
            vec![Atom::new("Mg", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
            0,
            1,
        )
        .unwrap();
        let basis = BasisSet {
            name: "synthetic one-orbital Mg core".into(),
            shells: vec![Shell::new(0, vec![0.8], &[1.0], mol.atoms[0].position, 0).unwrap()],
        };
        let potential = SemilocalEcp::new(
            LocalEcp::new(12, 10, vec![GaussianTerm::new(0, 0.5, -0.2).unwrap()]).unwrap(),
            vec![
                ProjectorChannel::new(
                    0,
                    [-2, -1, 0, 2]
                        .map(|p| GaussianTerm::new(p, 0.6, 0.1).unwrap())
                        .to_vec(),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let got = run_model(
            &ctx,
            &mol,
            &basis,
            &[semilocal::Site {
                atom: 0,
                potential: &potential,
            }],
            ModelSettings::default(),
        )
        .unwrap();
        let engine = qemicore_ints::MdEngine;
        let kinetic = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Kinetic,
                Derivative::Value,
            )
            .unwrap();
        let overlap = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .unwrap();
        let exact =
            qemicore_ints::relativistic::ecp::one_center_terms(&ctx, &mol, &basis, &potential)
                .unwrap();
        let eri = engine
            .eri_dense(
                &ctx,
                &basis,
                qemicore_ints::Screening::default(),
                Derivative::Value,
            )
            .unwrap();
        let s = overlap.get(0, 0);
        let expected =
            2.0 * (kinetic.get(0, 0) + exact.attraction.get(0, 0)) / s + eri[0] / (s * s);
        assert!((got.scf.energy_total - expected).abs() < 3e-10);
        assert_eq!(got.scf.n_occupied, 1);
        assert_eq!(got.model.hamiltonian.effective_charges, vec![2]);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_multicentre_state_has_valence_trace_idempotency_and_consistent_energy() {
        let (mol, basis, potential) = model_fixture();
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let got = run_model(
            &ctx,
            &mol,
            &basis,
            &[semilocal::Site {
                atom: 0,
                potential: &potential,
            }],
            ModelSettings {
                convergence: 1e-10,
                ..ModelSettings::default()
            },
        )
        .unwrap();
        let engine = qemicore_ints::MdEngine;
        let overlap = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .unwrap();
        let kinetic = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Kinetic,
                Derivative::Value,
            )
            .unwrap();
        let h = kinetic
            .axpy(1.0, &got.model.hamiltonian.attraction)
            .unwrap();
        let eri = engine
            .eri_dense(
                &ctx,
                &basis,
                qemicore_ints::Screening::default(),
                Derivative::Value,
            )
            .unwrap();
        let p = &got.scf.density;
        assert!((trace_product(p, &overlap) - 2.0).abs() < 1e-10);
        let psp = p.matmul(&overlap).unwrap().matmul(p).unwrap();
        assert!(psp.axpy(-2.0, p).unwrap().norm() < 1e-9);
        let mut energy = got.model.hamiltonian.nuclear_repulsion + trace_product(p, &h);
        let n = basis.n_functions();
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    for d in 0..n {
                        energy += (0.5 * p.get(a, b) * p.get(c, d)
                            - 0.25 * p.get(a, c) * p.get(b, d))
                            * eri[((a * n + b) * n + c) * n + d];
                    }
                }
            }
        }
        assert!((got.scf.energy_total - energy).abs() < 1e-12);
        assert!(got.scf.residual < 1e-10);
        assert_eq!(got.model.refinement.len(), 1);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_scf_site_and_thread_order_are_bitwise_deterministic() {
        use qemicore_basis::ecp::{LocalEcp, SemilocalEcp};
        let (mol, basis, potential) = model_fixture();
        let other = SemilocalEcp::new(LocalEcp::new(1, 0, vec![]).unwrap(), vec![]).unwrap();
        let sites = [
            semilocal::Site {
                atom: 0,
                potential: &potential,
            },
            semilocal::Site {
                atom: 1,
                potential: &other,
            },
        ];
        let reference =
            run_model(&Ctx::new(), &mol, &basis, &sites, ModelSettings::default()).unwrap();
        for threads in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let got = pool.install(|| {
                run_model(
                    &Ctx::new(),
                    &mol,
                    &basis,
                    &[sites[1], sites[0]],
                    ModelSettings::default(),
                )
                .unwrap()
            });
            assert_eq!(
                got.scf.energy_total.to_bits(),
                reference.scf.energy_total.to_bits()
            );
            assert_eq!(got.model.refinement, reference.model.refinement);
            for (x, y) in got
                .scf
                .density
                .as_slice()
                .iter()
                .zip(reference.scf.density.as_slice())
            {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }

    #[test]
    fn model_scf_refuses_invalid_settings_spin_rank_and_resource_failures() {
        let (mol, basis, potential) = model_fixture();
        let sites = [semilocal::Site {
            atom: 0,
            potential: &potential,
        }];
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        for settings in [
            ModelSettings {
                convergence: f64::NAN,
                ..ModelSettings::default()
            },
            ModelSettings {
                max_iterations: 0,
                ..ModelSettings::default()
            },
            ModelSettings {
                diis_space: 17,
                ..ModelSettings::default()
            },
            ModelSettings {
                linear_dependency_threshold: 0.0,
                ..ModelSettings::default()
            },
        ] {
            assert_eq!(
                run_model(&ctx, &mol, &basis, &sites, settings)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let mut open = mol.clone();
        open.multiplicity = 3;
        assert_eq!(
            run_model(&ctx, &open, &basis, &sites, ModelSettings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let mut rank = basis.clone();
        rank.shells[1] = rank.shells[0].clone();
        assert_eq!(
            run_model(&ctx, &mol, &rank, &[], ModelSettings::default())
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(
            run_model(
                &ctx,
                &mol,
                &basis,
                &sites,
                ModelSettings {
                    max_iterations: 1,
                    ..ModelSettings::default()
                }
            )
            .unwrap_err()
            .code(),
            "SCF_NO_CONV"
        );
        assert_eq!(ctx.memory().used(), 0);
        for limit in [1, 16 << 20, 24 << 20] {
            let ctx = Ctx::new().with_memory_limit(limit);
            assert_eq!(
                run_model(&ctx, &mol, &basis, &sites, ModelSettings::default())
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        ctx.cancel_token().cancel();
        assert_eq!(
            run_model(&ctx, &mol, &basis, &sites, ModelSettings::default())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn model_bounded_dense_and_diis_layout_fits_reserved_workspace() {
        let (nbf, history) = (32_usize, 16_usize);
        // Full ERIs, both DIIS histories and a generous 32 live matrix slots;
        // 4 MiB extra covers native s/p/d quartet scratch and small vectors.
        // Model quadrature has a separate temporary reservation.
        let bytes = (nbf.pow(4) + (2 * history + 32) * nbf * nbf) * size_of::<f64>() + (4 << 20);
        assert!(u64::try_from(bytes).unwrap() < MODEL_WORKSPACE_BYTES);
    }

    fn h2(r_bohr: f64) -> (Molecule, BasisSet) {
        let mol = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, r_bohr)).expect("H"),
            ],
            0,
            1,
        )
        .expect("h2");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        (mol, basis)
    }

    #[test]
    fn h2_converges_and_is_variational() {
        let (mol, basis) = h2(1.4);
        let r = run(
            &Ctx::new(),
            &mol,
            &basis,
            &SOnlyEngine::new(),
            ScfSettings::default(),
        )
        .expect("scf");
        assert!(r.iterations > 0 && r.iterations < 60);
        assert!(r.residual < 1e-8);
        // Bound state: below the separated-atom limit of -1 Ha.
        assert!(r.energy_total < -1.0, "E = {}", r.energy_total);
    }

    #[test]
    fn density_is_idempotent_against_the_overlap() {
        // PSP = 2P for a converged closed-shell density.
        let (mol, basis) = h2(1.4);
        let engine = SOnlyEngine::new();
        let ctx = Ctx::new();
        let r = run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("scf");
        let s = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("overlap");
        let psp = r
            .density
            .matmul(&s)
            .expect("ps")
            .matmul(&r.density)
            .expect("psp");
        let two_p = r.density.axpy(1.0, &r.density).expect("2p");
        assert!(
            psp.axpy(-1.0, &two_p).expect("diff").max_abs() < 1e-7,
            "density is not idempotent"
        );
    }

    #[test]
    fn homo_is_bound_and_below_lumo() {
        let (mol, basis) = h2(1.4);
        let r = run(
            &Ctx::new(),
            &mol,
            &basis,
            &SOnlyEngine::new(),
            ScfSettings::default(),
        )
        .expect("scf");
        let homo = r.homo().expect("homo");
        let lumo = r.lumo().expect("lumo");
        assert!(homo < 0.0, "HOMO must be bound, got {homo}");
        assert!(homo < lumo, "HOMO {homo} must lie below LUMO {lumo}");
    }

    /// Orbital energies must come from the **converged** Fock matrix.
    ///
    /// Regression test for a real bug: the driver originally returned the
    /// orbitals from the diagonalization at the *start* of the iteration, so on
    /// convergence it reported the previous Fock's eigenvalues — for H2, which
    /// converges in one cycle, that was the bare core Hamiltonian. The total
    /// energy stayed correct throughout, because it is built from P and F rather
    /// than from the orbitals, so nothing else exposed it. Only pinning the
    /// literature values catches this class of error.
    ///
    /// H2/STO-3G at R = 1.4 bohr: eps = (-0.578, +0.670) Ha.
    #[test]
    fn orbital_energies_match_the_literature() {
        let (mol, basis) = h2(1.4);
        let r = run(
            &Ctx::new(),
            &mol,
            &basis,
            &SOnlyEngine::new(),
            ScfSettings::default(),
        )
        .expect("scf");
        let homo = r.homo().expect("homo");
        let lumo = r.lumo().expect("lumo");
        assert!(
            (homo - -0.578).abs() < 2e-3,
            "HOMO {homo:.6} Ha, expected -0.578 (core-Hamiltonian eigenvalues are ~-1.25: \
             if you see that, the final Fock was not re-diagonalized)"
        );
        assert!(
            (lumo - 0.670).abs() < 2e-3,
            "LUMO {lumo:.6} Ha, expected +0.670"
        );
    }

    /// Koopmans' theorem: for a closed-shell HF wavefunction the HOMO energy
    /// approximates minus the ionization potential. H2's is ~0.58 Ha (15.4 eV
    /// experimentally, 0.567 Ha), so this is an independent sanity bound on the
    /// orbital energies rather than a restatement of the previous test.
    #[test]
    fn homo_is_consistent_with_koopmans() {
        let (mol, basis) = h2(1.4);
        let r = run(
            &Ctx::new(),
            &mol,
            &basis,
            &SOnlyEngine::new(),
            ScfSettings::default(),
        )
        .expect("scf");
        let ionization_potential = -r.homo().expect("homo");
        assert!(
            (0.45..0.70).contains(&ionization_potential),
            "implied IP {ionization_potential:.4} Ha is outside a physical range for H2"
        );
    }

    /// H2 in a minimal basis converges in one cycle: its MOs are fixed by
    /// symmetry alone, so the core guess is already the converged density. That
    /// makes it a poor exercise of the iteration loop, so HeH+ — heteronuclear,
    /// two electrons, both s functions — carries that job.
    #[test]
    fn heteronuclear_system_actually_iterates() {
        let mol = Molecule::new(
            vec![
                Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).expect("He"),
                Atom::new("H", Point::bohr(0.0, 0.0, 1.4632)).expect("H"),
            ],
            1,
            1,
        )
        .expect("HeH+");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let r = run(
            &Ctx::new(),
            &mol,
            &basis,
            &SOnlyEngine::new(),
            ScfSettings::default(),
        )
        .expect("scf");
        assert!(
            r.iterations > 2,
            "HeH+ should need several cycles, took {}",
            r.iterations
        );
        assert!(r.residual < 1e-8);
        // HeH+ / STO-3G is about -2.86 Ha; bound well below the He + H+ limit.
        assert!(
            (-3.0..-2.7).contains(&r.energy_total),
            "HeH+ energy {} Ha is outside the expected range",
            r.energy_total
        );
    }

    /// Every iteration must lower the energy toward the variational minimum.
    /// A driver that oscillates or diverges still "converges" on a residual
    /// check if the residual is computed inconsistently.
    #[test]
    fn energy_decreases_monotonically_to_convergence() {
        let mol = Molecule::new(
            vec![
                Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).expect("He"),
                Atom::new("H", Point::bohr(0.0, 0.0, 1.4632)).expect("H"),
            ],
            1,
            1,
        )
        .expect("HeH+");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let converged = run(
            &Ctx::new(),
            &mol,
            &basis,
            &SOnlyEngine::new(),
            ScfSettings::default(),
        )
        .expect("scf")
        .energy_total;
        // Truncating the iteration count must never give a *lower* energy than
        // the converged one: the SCF energy is variational from above.
        for max_iterations in 2..6 {
            let settings = ScfSettings {
                max_iterations,
                convergence: 1e-14,
                ..Default::default()
            };
            if let Err(QError::ScfNoConvergence { .. }) =
                run(&Ctx::new(), &mol, &basis, &SOnlyEngine::new(), settings)
            {
                continue; // expected: it should not converge that fast
            }
            let partial =
                run(&Ctx::new(), &mol, &basis, &SOnlyEngine::new(), settings).expect("partial");
            assert!(
                partial.energy_total >= converged - 1e-10,
                "energy at {max_iterations} iterations ({}) is below the converged value ({converged})",
                partial.energy_total
            );
        }
    }

    #[test]
    fn stretching_the_bond_raises_the_energy() {
        let e = |r| {
            let (mol, basis) = h2(r);
            run(
                &Ctx::new(),
                &mol,
                &basis,
                &SOnlyEngine::new(),
                ScfSettings::default(),
            )
            .expect("scf")
            .energy_total
        };
        // 1.4 bohr is near the STO-3G minimum; both sides must be higher.
        assert!(e(1.4) < e(1.0), "compressed geometry must cost energy");
        assert!(e(1.4) < e(2.5), "stretched geometry must cost energy");
    }

    #[test]
    fn energy_is_bitwise_identical_across_thread_counts() {
        let (mol, basis) = h2(1.4);
        let energy = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    run(
                        &Ctx::new(),
                        &mol,
                        &basis,
                        &SOnlyEngine::new(),
                        ScfSettings::default(),
                    )
                    .expect("scf")
                    .energy_total
                })
        };
        let reference = energy(1);
        for threads in [2, 4, 8] {
            assert_eq!(
                energy(threads).to_bits(),
                reference.to_bits(),
                "SCF energy is not bitwise reproducible at {threads} threads"
            );
        }
    }

    #[test]
    fn budget_carries_the_convergence_residue() {
        let (mol, basis) = h2(1.4);
        let r = run(
            &Ctx::new(),
            &mol,
            &basis,
            &SOnlyEngine::new(),
            ScfSettings::default(),
        )
        .expect("scf");
        let term = r.budget.dominant().expect("a term");
        assert_eq!(term.kind, TermKind::Numeric);
        assert_eq!(term.basis, ConfidenceBasis::Bound);
    }

    #[test]
    fn hitting_the_iteration_limit_is_a_structured_failure() {
        let (mol, basis) = h2(1.4);
        let settings = ScfSettings {
            max_iterations: 1,
            convergence: 1e-14,
            ..Default::default()
        };
        let err = run(&Ctx::new(), &mol, &basis, &SOnlyEngine::new(), settings)
            .expect_err("must not converge in one iteration");
        assert_eq!(err.code(), "SCF_NO_CONV");
        assert_eq!(err.exit_code(), 10);
    }

    #[test]
    fn cancellation_is_observed() {
        let (mol, basis) = h2(1.4);
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let err = run(
            &ctx,
            &mol,
            &basis,
            &SOnlyEngine::new(),
            ScfSettings::default(),
        )
        .expect_err("must cancel");
        assert_eq!(err.code(), "CANCELLED");
    }
}
