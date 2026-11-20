//! Unrestricted Hartree–Fock.
//!
//! Alpha and beta electrons get independent orbital sets:
//!
//! ```text
//! F_α = H + J(P_α + P_β) − K(P_α)
//! F_β = H + J(P_α + P_β) − K(P_β)
//! E   = ½ [ Tr(P_total H) + Tr(P_α F_α) + Tr(P_β F_β) ]
//! ```
//!
//! Note the asymmetry that makes UHF what it is: Coulomb sees the *total*
//! density because an electron is repelled by every other electron, while
//! exchange is per-spin because it only acts between like spins. A combined
//! closed-shell `G` cannot express that, which is why
//! [`qemicore_ints::two_electron::build_jk`] returns `J` and `K` separately.
//!
//! # What you give up
//!
//! The UHF determinant is not an eigenfunction of `S²`. It is variationally
//! *lower* than ROHF — more freedom — but the state it describes is a mixture of
//! spin states. [`UhfResult::s_squared`] measures how badly, and a large
//! deviation from `S(S+1)` means the number is describing something other than
//! the state that was asked for. That diagnostic is reported, never hidden:
//! silent spin contamination is exactly the kind of plausible-but-wrong result
//! this codebase is built to avoid.

use crate::driver::FittingInfo;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_ints::Orbitals;
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::dense::Matrix;

use crate::diis::Diis;
use crate::driver::{
    ScfSettings, commutator_error, density_from_coefficients, diagonalize_shifted, ensure_finite,
    prepare, trace_product,
};
use crate::fock::{Density as FockDensity, FockContribution};
use crate::guess::{Guess, GuessInputs, seed};
use crate::incremental::Incremental;
use crate::soscf::{self, SecondOrderMode, SoftModes, Stall, TrustRegion};
use crate::stability::{self, Report, StabilityMode};

/// One spin channel of a converged UHF calculation.
#[derive(Debug, Clone)]
pub struct SpinChannel {
    /// Orbital energies, occupied block first and ascending within each block.
    /// A converged non-Aufbau root need not be globally energy ordered.
    pub orbital_energies: Vec<f64>,
    /// Molecular orbital coefficients.
    pub coefficients: Matrix<f64>,
    /// Density `P = Σ_occ C Cᵀ` — no factor of two, unlike the closed-shell case.
    pub density: Matrix<f64>,
    /// Occupied orbital count for this spin.
    pub n_occupied: usize,
}

impl SpinChannel {
    /// Highest occupied orbital energy for this spin.
    #[must_use]
    pub fn homo(&self) -> Option<f64> {
        self.n_occupied
            .checked_sub(1)
            .and_then(|i| self.orbital_energies.get(i))
            .copied()
    }

    /// Lowest unoccupied orbital energy for this spin.
    #[must_use]
    pub fn lumo(&self) -> Option<f64> {
        self.orbital_energies.get(self.n_occupied).copied()
    }
}

/// A converged UHF calculation.
#[derive(Debug, Clone)]
pub struct UhfResult {
    /// Total energy, in Hartree.
    pub energy_total: f64,
    /// Electronic energy, in Hartree.
    pub energy_electronic: f64,
    /// Nuclear repulsion, in Hartree.
    pub energy_nuclear: f64,
    /// Spin-up channel.
    pub alpha: SpinChannel,
    /// Spin-down channel.
    pub beta: SpinChannel,
    /// Iterations performed.
    pub iterations: u32,
    /// Final DIIS error norm.
    pub residual: f64,
    /// `<S²>` of the converged determinant.
    pub s_squared: f64,
    /// `S(S+1)` for the requested multiplicity — what a pure state would give.
    pub s_squared_exact: f64,
    /// Error budget for this result.
    pub budget: Budget,
    /// What stability analysis found, or `None` if it was not run.
    pub stability: Option<Report>,
    /// What density fitting produced, when the Fock builds were fitted
    /// (`ScfSettings::fock`); `None` for the exact dense path.
    pub fitting: Option<FittingInfo>,
}

impl UhfResult {
    /// Spin contamination, `<S²> − S(S+1)`.
    ///
    /// Zero for an uncontaminated state. Values above roughly 0.1 mean the
    /// determinant is substantially a mixture and the energy should be treated
    /// with suspicion.
    #[must_use]
    pub fn spin_contamination(&self) -> f64 {
        self.s_squared - self.s_squared_exact
    }

    /// Highest occupied energy across both spins.
    #[must_use]
    pub fn homo(&self) -> Option<f64> {
        match (self.alpha.homo(), self.beta.homo()) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }

    /// Lowest unoccupied energy across both spins.
    #[must_use]
    pub fn lumo(&self) -> Option<f64> {
        match (self.alpha.lumo(), self.beta.lumo()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Spin density `P_α − P_β`, the excess of spin-up density.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn spin_density(&self) -> Result<Matrix<f64>> {
        self.alpha.density.axpy(-1.0, &self.beta.density)
    }
}

/// Run UHF to convergence.
///
/// # Errors
/// Returns [`QError::ScfNoConvergence`] at the iteration limit,
/// [`QError::Cancelled`] on cancellation, or a propagated integral or linear
/// algebra failure.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
) -> Result<UhfResult> {
    run_with(ctx, mol, basis, engine, settings, None)
}

/// Run UHF with an extra Fock contribution. See [`crate::rhf::run_with`].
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
) -> Result<UhfResult> {
    let ctx = ctx.child("uhf");
    let occ = mol.occupation()?;
    let prep = prepare(&ctx, mol, basis, engine, settings, occ.alpha)?;
    // The stability analysis this run ends with is admitted whole before a
    // starting density is paid for, on the quote a planner prices it with.
    // See `rhf`.
    if contribution.is_none() && settings.stability.mode != StabilityMode::Off {
        stability::admit_analysis(
            &ctx,
            prep.nbf,
            prep.x.cols(),
            stability::Determinant::Unrestricted {
                alpha: occ.alpha,
                beta: occ.beta,
            },
            settings.stability.classes,
        )?;
    }
    // Both spins start from the same guess. They separate only if the SCF finds
    // it favourable — which for a closed-shell system it does not, so UHF
    // reduces to RHF exactly rather than approximately.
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
    iterate(
        &ctx,
        &prep,
        [p_alpha_guess, p_beta_guess],
        occ,
        settings,
        contribution,
        DiisMode::Independent,
    )
}

// Share the spin-general iteration without exposing an ordinary reference for
// a different Hamiltonian. X2C supplies its own core guess and retains its
// Hamiltonian outside this internal state; ordinary entry points are unchanged.
pub(crate) fn iterate(
    ctx: &Ctx,
    prep: &crate::driver::Prepared,
    densities: [Matrix<f64>; 2],
    occ: Occupation,
    settings: ScfSettings,
    contribution: Option<&dyn FockContribution>,
    diis_mode: DiisMode,
) -> Result<UhfResult> {
    iterate_operators(
        ctx,
        prep.operators(),
        densities,
        occ,
        settings,
        contribution,
        diis_mode,
    )
}

// One algorithm, for the reason given on `rhf::iterate_operators`: the
// loop-carried state now includes the second-order solver's trust radius and
// stall counter, which are exactly the things that must not be split away from
// the loop that updates them.
#[allow(clippy::too_many_lines)]
pub(crate) fn iterate_operators(
    ctx: &Ctx,
    prep: crate::driver::Operators<'_>,
    densities: [Matrix<f64>; 2],
    occ: Occupation,
    settings: ScfSettings,
    contribution: Option<&dyn FockContribution>,
    diis_mode: DiisMode,
) -> Result<UhfResult> {
    let nbf = prep.nbf;
    let [mut p_alpha, mut p_beta] = densities;

    let mut diis = SpinDiis::new(settings.diis_space, diis_mode);
    // Density-difference builds on the direct path; the exact builders elsewhere.
    let mut builder = Incremental::new();
    let mut residual = f64::INFINITY;

    // Second-order state. Both channels rotate together — a Newton step that
    // moved alpha while holding beta fixed would ignore the Coulomb coupling
    // between them, which on a radical is the whole difficulty.
    let mut orbitals: Option<[Matrix<f64>; 2]> = None;
    let mut stall = Stall::new(settings.second_order);
    let mut trust = TrustRegion::new(settings.second_order);
    let mut soft = SoftModes::new(settings.soft_modes);
    let mut newton = settings.second_order.mode == SecondOrderMode::Always;
    let mut pending: Option<(f64, f64, bool)> = None;
    let mut follows = 0_u32;

    for iteration in 1..=settings.max_iterations {
        ctx.check_cancelled()?;

        // One ERI traversal rather than two: the paired sweep carries four
        // accumulators over a single pass, and each sees exactly the addition
        // sequence the two separate sweeps gave it, so the fusion is invisible
        // to the numbers (asserted bitwise in `two_electron`'s tests). The ERI
        // array is the traffic that dominates this build; halving the passes
        // is the whole point.
        // With orbitals in hand — every iteration after the first — the fitted
        // exchange takes them directly; the dense path ignores them.
        let (j_alpha, k_alpha, j_beta, k_beta) = builder.build_jk_pair(
            ctx,
            prep.eri,
            &p_alpha,
            &p_beta,
            orbitals.as_ref().map(|[c_alpha, c_beta]| {
                (
                    Orbitals {
                        coefficients: c_alpha,
                        occupied: occ.alpha,
                        scale: 1.0,
                    },
                    Orbitals {
                        coefficients: c_beta,
                        occupied: occ.beta,
                        scale: 1.0,
                    },
                )
            }),
        )?;
        let j_total = j_alpha.axpy(1.0, &j_beta)?;

        let hybrid = contribution.map_or(1.0, FockContribution::exact_exchange);
        let mut fock_alpha = prep.h_core.axpy(1.0, &j_total)?.axpy(-hybrid, &k_alpha)?;
        let mut fock_beta = prep.h_core.axpy(1.0, &j_total)?.axpy(-hybrid, &k_beta)?;

        // E = ½ [ Tr(P_total H) + Tr(P_α F_α) + Tr(P_β F_β) ]
        let p_total = p_alpha.axpy(1.0, &p_beta)?;
        let mut energy_electronic = 0.5
            * (trace_product(&p_total, prep.h_core)
                + trace_product(&p_alpha, &fock_alpha)
                + trace_product(&p_beta, &fock_beta));
        // Every iteration, not only at convergence — see the note in `rhf`.
        ensure_finite(energy_electronic + prep.e_nuclear, ctx.scope())?;

        if let Some(term) = contribution {
            let evaluated = term.evaluate(
                ctx,
                &FockDensity::Unrestricted {
                    alpha: &p_alpha,
                    beta: &p_beta,
                },
            )?;
            energy_electronic += evaluated.energy;
            if let Some(extra) = evaluated.fock {
                fock_alpha = fock_alpha.axpy(1.0, extra.alpha())?;
                fock_beta = fock_beta.axpy(1.0, extra.beta())?;
            }
        }

        let error_alpha = commutator_error(&fock_alpha, &p_alpha, prep.overlap)?;
        let error_beta = commutator_error(&fock_beta, &p_beta, prep.overlap)?;
        // One residual over both channels: convergence means *both* are
        // stationary, so reporting the larger would hide a converged alpha
        // sitting next to a wandering beta.
        residual = error_alpha.norm().hypot(error_beta.norm());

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

        if iteration > 1 && residual < settings.convergence {
            // Diagonalize the converged Fock matrices, as RHF does — the
            // orbitals must come from the final operator, not the previous one.
            ensure_finite(energy_electronic + prep.e_nuclear, ctx.scope())?;
            let final_frame = |fock: &Matrix<f64>, density: &Matrix<f64>, occupied| {
                crate::driver::occupation::diagonalize(
                    ctx,
                    fock,
                    prep.x,
                    crate::driver::occupation::Occupied {
                        overlap: prep.overlap,
                        density,
                        count: occupied,
                        scale: 1.,
                        convergence: settings.convergence,
                    },
                )
            };
            let (e_alpha, c_alpha) = final_frame(&fock_alpha, &p_alpha, occ.alpha)?;
            let (e_beta, c_beta) = final_frame(&fock_beta, &p_beta, occ.beta)?;
            let s_squared = spin_squared(&c_alpha, &c_beta, prep.overlap, occ)?;

            // UHF's own rotations already span the spin-breaking directions, so
            // one analysis covers what RHF needs two for.
            // See the note in `rhf::run_with`: the stability kernel is the
            // Hartree–Fock one, so it is declined when a functional is present.
            let report = if settings.stability.mode == StabilityMode::Off || contribution.is_some()
            {
                None
            } else {
                let problem = soscf::Uhf::new(
                    ctx,
                    [&fock_alpha, &fock_beta],
                    [&c_alpha, &c_beta],
                    [occ.alpha, occ.beta],
                    prep.eri,
                )?;
                let mode = stability::lowest_mode(
                    ctx,
                    &problem,
                    settings.stability.max_iterations,
                    settings.stability.tolerance,
                )?;
                if mode.is_unstable(settings.stability.threshold)
                    && settings.stability.mode == StabilityMode::Follow
                    && follows < settings.stability.max_follows
                {
                    let step = settings.stability.follow_step;
                    let kicked_alpha = soscf::rotate(
                        &c_alpha,
                        &soscf::scaled(&mode.direction[0], step),
                        occ.alpha,
                    )?;
                    let kicked_beta =
                        soscf::rotate(&c_beta, &soscf::scaled(&mode.direction[1], step), occ.beta)?;
                    p_alpha = density_from_coefficients(&kicked_alpha, occ.alpha, nbf, 1.0);
                    p_beta = density_from_coefficients(&kicked_beta, occ.beta, nbf, 1.0);
                    orbitals = Some([kicked_alpha, kicked_beta]);
                    diis = SpinDiis::new(settings.diis_space, diis_mode);
                    builder.reset();
                    // Restart the whole convergence apparatus — see `rhf`.
                    stall = Stall::new(settings.second_order);
                    trust = TrustRegion::new(settings.second_order);
                    soft = SoftModes::new(settings.soft_modes);
                    newton = settings.second_order.mode == SecondOrderMode::Always;
                    follows += 1;
                    continue;
                }
                // UHF's real rotations already span the collinear
                // spin-breaking directions, so `spin` is `None` here. The
                // spin-flip probe is not redundant: those rotations change
                // `S_z`, which no UHF rotation can.
                let mut converged = mode.converged;
                let mut search = mode.search;
                let mut probe = |problem: &dyn soscf::SecondOrder| -> Result<f64> {
                    let found = stability::lowest_mode(
                        ctx,
                        problem,
                        settings.stability.max_iterations,
                        settings.stability.tolerance,
                    )?;
                    converged &= found.converged;
                    search = search.and(found.search);
                    Ok(found.eigenvalue)
                };
                let complex = settings
                    .stability
                    .classes
                    .complex
                    .then(|| {
                        probe(&soscf::UhfComplex::new(
                            ctx,
                            [&fock_alpha, &fock_beta],
                            [&c_alpha, &c_beta],
                            [occ.alpha, occ.beta],
                            prep.eri,
                        )?)
                    })
                    .transpose()?;
                let spin_flip = settings
                    .stability
                    .classes
                    .spin_flip
                    .then(|| {
                        probe(&soscf::SpinFlip::new(
                            ctx,
                            [&fock_alpha, &fock_beta],
                            [&c_alpha, &c_beta],
                            [occ.alpha, occ.beta],
                            prep.eri,
                        )?)
                    })
                    .transpose()?;

                Some(Report {
                    internal: mode.eigenvalue,
                    spin: None,
                    complex,
                    spin_flip,
                    converged,
                    search,
                    follows,
                })
            };

            return Ok(finish(
                energy_electronic,
                prep.e_nuclear,
                SpinChannel {
                    orbital_energies: e_alpha,
                    coefficients: c_alpha,
                    density: p_alpha,
                    n_occupied: occ.alpha,
                },
                SpinChannel {
                    orbital_energies: e_beta,
                    coefficients: c_beta,
                    density: p_beta,
                    n_occupied: occ.beta,
                },
                iteration,
                residual,
                s_squared,
                occ,
                settings,
                report,
                prep.fitting,
            ));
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

        let [c_alpha, c_beta] =
            if let Some([c_prev_alpha, c_prev_beta]) = orbitals.as_ref().filter(|_| newton) {
                {
                    // `hybrid`, not `Uhf::new`'s implicit 1.0: with a functional
                    // present the energy's second derivative carries only that
                    // fraction of exchange, and a Newton step built on the full
                    // operator is taken on the wrong surface. RHF was fixed when
                    // DFT was wired in; this call was missed, and the symptom is
                    // the same — the trust radius collapses to its floor and the
                    // run plateaus rather than failing.
                    //
                    // For the same reason the functional's density kernel,
                    // when the term has one: without it the Hessian is that of
                    // the Hartree–Fock part alone and the step is taken on the
                    // wrong surface. With it, on the LANL2DZ FeCl²⁺ sextet, the
                    // model's predicted decrease matches the achieved one to a
                    // few per cent at every step.
                    let mut problem = soscf::Uhf::with_exact_exchange(
                        ctx,
                        [&fock_alpha, &fock_beta],
                        [c_prev_alpha, c_prev_beta],
                        [occ.alpha, occ.beta],
                        prep.eri,
                        hybrid,
                    )?;
                    if let Some(kernel) = contribution.and_then(FockContribution::density_kernel) {
                        problem = problem.with_kernel(kernel, [p_alpha.clone(), p_beta.clone()]);
                    }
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
                    [
                        soscf::rotate(c_prev_alpha, &step.kappa[0], occ.alpha)?,
                        soscf::rotate(c_prev_beta, &step.kappa[1], occ.beta)?,
                    ]
                }
            } else {
                {
                    if iteration > 1 {
                        [fock_alpha, fock_beta] =
                            diis.extrapolate([fock_alpha, fock_beta], [&error_alpha, &error_beta])?;
                    }
                    let (_, c_alpha) = diagonalize_shifted(
                        ctx,
                        &fock_alpha,
                        prep.x,
                        prep.overlap,
                        &p_alpha,
                        settings.level_shift,
                    )?;
                    let (_, c_beta) = diagonalize_shifted(
                        ctx,
                        &fock_beta,
                        prep.x,
                        prep.overlap,
                        &p_beta,
                        settings.level_shift,
                    )?;
                    [c_alpha, c_beta]
                }
            };
        p_alpha = density_from_coefficients(&c_alpha, occ.alpha, nbf, 1.0);
        p_beta = density_from_coefficients(&c_beta, occ.beta, nbf, 1.0);
        orbitals = Some([c_alpha, c_beta]);
    }

    Err(QError::ScfNoConvergence {
        iterations: settings.max_iterations,
        residual,
        threshold: settings.convergence,
        stage: ctx.scope().to_string(),
    })
}

/// Legacy independent histories remain bitwise unchanged for ordinary UHF.
/// X2C uses one least-squares residual over both spin channels, so the two
/// extrapolated Focks share coefficients and correspond to the same histories.
#[derive(Clone, Copy)]
pub(crate) enum DiisMode {
    Independent,
    Coupled,
}

enum SpinDiis {
    Independent(Diis, Diis),
    Coupled(Diis),
}

impl SpinDiis {
    fn new(depth: usize, mode: DiisMode) -> Self {
        match mode {
            DiisMode::Independent => Self::Independent(Diis::new(depth), Diis::new(depth)),
            DiisMode::Coupled => Self::Coupled(Diis::new(depth)),
        }
    }

    fn extrapolate(
        &mut self,
        [alpha, beta]: [Matrix<f64>; 2],
        [error_alpha, error_beta]: [&Matrix<f64>; 2],
    ) -> Result<[Matrix<f64>; 2]> {
        match self {
            Self::Independent(a, b) => Ok([
                a.extrapolate(alpha, error_alpha)?,
                b.extrapolate(beta, error_beta)?,
            ]),
            Self::Coupled(diis) => {
                let n = alpha.rows();
                // Column-major concatenation keeps each spin's AO block intact.
                let joined = Matrix::from_col_major(
                    n,
                    2 * n,
                    alpha
                        .as_slice()
                        .iter()
                        .chain(beta.as_slice())
                        .copied()
                        .collect(),
                )?;
                let error = Matrix::from_col_major(
                    n,
                    2 * n,
                    error_alpha
                        .as_slice()
                        .iter()
                        .chain(error_beta.as_slice())
                        .copied()
                        .collect(),
                )?;
                let fock = diis.extrapolate(joined, &error)?;
                Ok([
                    Matrix::from_col_major(n, n, fock.as_slice()[..n * n].to_vec())?,
                    Matrix::from_col_major(n, n, fock.as_slice()[n * n..].to_vec())?,
                ])
            }
        }
    }
}

/// `<S²>` of a UHF determinant.
///
/// ```text
/// <S²> = S_z(S_z + 1) + n_β − Σ_{i∈α occ} Σ_{j∈β occ} |<φ_i^α|φ_j^β>|²
/// ```
///
/// The double sum is the overlap between the occupied alpha and beta spaces. If
/// they coincide — as they do for a closed-shell system — it equals `n_β` and
/// the contamination term vanishes exactly.
fn spin_squared(
    c_alpha: &Matrix<f64>,
    c_beta: &Matrix<f64>,
    overlap: &Matrix<f64>,
    occ: Occupation,
) -> Result<f64> {
    let s_ab = c_alpha.transpose().matmul(overlap)?.matmul(c_beta)?;
    let mut overlap_sum = 0.0;
    for i in 0..occ.alpha {
        for j in 0..occ.beta {
            let value = s_ab.get(i, j);
            overlap_sum += value * value;
        }
    }
    Ok(occ.exact_s_squared() + occ.beta as f64 - overlap_sum)
}

#[allow(clippy::too_many_arguments)]
fn finish(
    energy_electronic: f64,
    energy_nuclear: f64,
    alpha: SpinChannel,
    beta: SpinChannel,
    iterations: u32,
    residual: f64,
    s_squared: f64,
    occ: Occupation,
    settings: ScfSettings,
    stability: Option<Report>,
    fitting: Option<FittingInfo>,
) -> UhfResult {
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

    UhfResult {
        stability,
        energy_total: energy_electronic + energy_nuclear,
        energy_electronic,
        energy_nuclear,
        alpha,
        beta,
        iterations,
        residual,
        s_squared,
        s_squared_exact: occ.exact_s_squared(),
        budget,
        fitting,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rhf;
    use qemicore_ints::MdEngine;
    use qemicore_mol::{Atom, Point};

    #[test]
    fn coupled_diis_preserves_spin_blocks_with_shared_history_weights() {
        let mut diis = SpinDiis::new(4, DiisMode::Coupled);
        // Opposite errors give exact cancellation at equal history weights.
        // Spin blocks have different scales so accidental block mixing shows.
        let a = Matrix::from_col_major(1, 1, vec![2.0]).unwrap();
        let b = Matrix::from_col_major(1, 1, vec![20.0]).unwrap();
        let e = Matrix::from_col_major(1, 1, vec![1.0]).unwrap();
        let first = diis.extrapolate([a.clone(), b.clone()], [&e, &e]).unwrap();
        assert_eq!(first, [a, b]);
        let a = Matrix::from_col_major(1, 1, vec![4.0]).unwrap();
        let b = Matrix::from_col_major(1, 1, vec![40.0]).unwrap();
        let e = Matrix::from_col_major(1, 1, vec![-1.0]).unwrap();
        let result = diis.extrapolate([a, b], [&e, &e]).unwrap();
        assert!((result[0].get(0, 0) - 3.0).abs() < 1e-12);
        assert!((result[1].get(0, 0) - 30.0).abs() < 1e-12);
    }

    fn system(atoms: &[(&str, [f64; 3])], charge: i32, mult: u32) -> (Molecule, BasisSet) {
        let mol = Molecule::new(
            atoms
                .iter()
                .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
                .collect(),
            charge,
            mult,
        )
        .expect("molecule");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        (mol, basis)
    }

    fn energy(atoms: &[(&str, [f64; 3])], charge: i32, mult: u32) -> UhfResult {
        let (mol, basis) = system(atoms, charge, mult);
        run(
            &Ctx::new(),
            &mol,
            &basis,
            &MdEngine::new(),
            ScfSettings::default(),
        )
        .expect("uhf")
    }

    /// The load-bearing consistency check: for a closed-shell system the two
    /// spin channels have nothing to gain by differing, so UHF must reproduce
    /// RHF — and not approximately. This is the test that catches a wrong factor
    /// of two in the density, a Coulomb term built from the wrong density, or an
    /// exchange term that is not per-spin.
    #[test]
    fn reduces_to_rhf_on_closed_shell_systems() {
        for atoms in [
            vec![("He", [0.0, 0.0, 0.0])],
            vec![("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])],
            vec![
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, 1.43, 1.1]),
                ("H", [0.0, -1.43, 1.1]),
            ],
        ] {
            let (mol, basis) = system(&atoms, 0, 1);
            let engine = MdEngine::new();
            let u = run(&Ctx::new(), &mol, &basis, &engine, ScfSettings::default()).expect("uhf");
            let r =
                rhf::run(&Ctx::new(), &mol, &basis, &engine, ScfSettings::default()).expect("rhf");
            assert!(
                (u.energy_total - r.energy_total).abs() < 1e-9,
                "{} : UHF {} vs RHF {}",
                mol.formula(),
                u.energy_total,
                r.energy_total
            );
        }
    }

    /// A closed-shell determinant has exactly zero spin contamination, because
    /// the alpha and beta occupied spaces coincide.
    #[test]
    fn closed_shell_has_no_spin_contamination() {
        let r = energy(&[("He", [0.0, 0.0, 0.0])], 0, 1);
        assert!(
            r.spin_contamination().abs() < 1e-10,
            "<S^2> = {} for a singlet",
            r.s_squared
        );
    }

    /// One electron: HF is exact within the basis, and the answer is the
    /// one-electron energy of the STO-3G 1s function. No SCF is really needed,
    /// which makes it a clean check that the machinery does not perturb a
    /// trivial case.
    #[test]
    fn hydrogen_atom_matches_the_one_electron_limit() {
        let r = energy(&[("H", [0.0, 0.0, 0.0])], 0, 2);
        assert!(
            (r.energy_total - -0.466_581_8).abs() < 1e-6,
            "H atom UHF/STO-3G = {}, expected -0.4665818",
            r.energy_total
        );
        // A single electron cannot be spin-contaminated.
        assert!(r.spin_contamination().abs() < 1e-10);
        assert!(
            (r.s_squared - 0.75).abs() < 1e-10,
            "<S^2> = {}",
            r.s_squared
        );
    }

    /// A doublet radical: `<S²>` should sit near 0.75 and the excess is the
    /// contamination. Small for a well-behaved radical, and reported either way.
    #[test]
    fn doublet_reports_its_spin_state() {
        // CH3-like: use CH radical, which is small and unambiguous.
        let r = energy(&[("C", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 2.1])], 0, 2);
        assert!((r.s_squared_exact - 0.75).abs() < 1e-12);
        assert!(
            r.s_squared >= 0.75 - 1e-9,
            "<S^2> = {} must not fall below the pure-state value",
            r.s_squared
        );
        assert!(
            r.spin_contamination() < 0.5,
            "contamination {} is implausibly large for a doublet",
            r.spin_contamination()
        );
    }

    /// The alpha channel holds the unpaired electron, so its density exceeds
    /// beta's by exactly the number of unpaired electrons when traced against
    /// the overlap.
    #[test]
    fn spin_density_integrates_to_the_unpaired_count() {
        let (mol, basis) = system(&[("H", [0.0, 0.0, 0.0])], 0, 2);
        let engine = MdEngine::new();
        let r = run(&Ctx::new(), &mol, &basis, &engine, ScfSettings::default()).expect("uhf");
        let prep = prepare(
            &Ctx::new(),
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            1,
        )
        .expect("prep");
        let spin = r.spin_density().expect("spin density");
        let n_unpaired = trace_product(&spin, &prep.overlap);
        assert!(
            (n_unpaired - 1.0).abs() < 1e-9,
            "spin density integrates to {n_unpaired}, expected 1"
        );
    }

    #[test]
    fn energy_is_bitwise_identical_across_thread_counts() {
        let (mol, basis) = system(&[("C", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 2.1])], 0, 2);
        let at = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    run(
                        &Ctx::new(),
                        &mol,
                        &basis,
                        &MdEngine::new(),
                        ScfSettings::default(),
                    )
                    .expect("uhf")
                    .energy_total
                })
        };
        let reference = at(1);
        for threads in [2, 4, 8] {
            assert_eq!(
                at(threads).to_bits(),
                reference.to_bits(),
                "UHF energy is not bitwise reproducible at {threads} threads"
            );
        }
    }

    #[test]
    fn cancellation_is_observed() {
        let (mol, basis) = system(&[("H", [0.0, 0.0, 0.0])], 0, 2);
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let err = run(&ctx, &mol, &basis, &MdEngine::new(), ScfSettings::default())
            .expect_err("must cancel");
        assert_eq!(err.code(), "CANCELLED");
    }
}
