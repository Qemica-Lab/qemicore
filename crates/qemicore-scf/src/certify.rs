//! Minimum certificates, linearized SCF errors and certified open-shell runs.
//!
//! # Why
//!
//! DIIS fails on hard open-shell cases by converging to the wrong place, not
//! by failing to converge: a saddle, or a higher local minimum, reported with
//! a clean residual. Two things are cheap to say about a converged state once
//! the orbital Hessian can be applied, and this module says them:
//!
//! - **Certificate** ([`certificate`]): the lowest few Hessian eigenvalues,
//!   whether the Davidson solve resolved them and its guards
//!   ([`crate::stability::lowest_modes`]), and so whether the state is a
//!   local minimum *to the evidence of that solve* — a Ritz value is an upper
//!   bound on the lowest eigenvalue, so a negative one proves a saddle and a
//!   positive one proves nothing beyond what [`crate::stability::Search`]
//!   records.
//! - **Linearized SCF error**: `ΔE ≈ ½ gᵀH⁻¹g`, the energy the remaining
//!   orbital gradient `g` would still release under one exact Newton step on
//!   the local quadratic model. Evaluated exactly in the soft subspace (where
//!   it is largest), with the clamped orbital-energy-difference diagonal of
//!   [`crate::soscf::SecondOrder::preconditioner`] on the complement. It is a
//!   *linearization*, not a bound: second order in `g`, asymptotically exact
//!   as `g → 0` on a minimum, meaningless on a saddle (then `None`).
//!
//! # Certified runs
//!
//! [`unrestricted`] is the opt-in certify mode for UHF and UKS (a term with a
//! density kernel). After the ordinary solve it analyses the state, follows a
//! real instability with the trust-region Newton descent (the second-order
//! path from the start, which steps along negative curvature), and, when asked
//! or when the softest mode is below [`CertifySettings::soft_threshold`], runs
//! a deterministic multi-start: each start rotates *every* orbital of both
//! spins — core included — by a seeded random antisymmetric generator, and
//! re-converges. Perturbing only valence orbitals is not enough: for
//! [Fm(NO₃)]²⁺ valence-only perturbations reached the wrong (+3) state in 5
//! of 7 seeds and all-orbital perturbations the +2 ground state in 7 of 7
//! (Slattery et al., PCCP 2024). The lowest-energy solution is kept, with the
//! distinct solutions found, their energies and `⟨S²⟩` — a lower solution is
//! often a more spin-contaminated broken-symmetry one, so the energy alone is
//! not the report.
//!
//! The random generators come from a fixed-seed SplitMix64 stream drawn in a
//! fixed order, one start after another, so the result does not depend on the
//! thread count (the SCF solves themselves are deterministic by contract).
//!
//! Nothing here runs unless called: an ordinary solve is unchanged.

use crate::ScfSettings;
use crate::driver::{Prepared, density_from_coefficients, prepare};
use crate::fock::{Density, FockContribution};
use crate::guess::{Guess, GuessInputs, seed};
use crate::soscf::{self, Rotation, SecondOrder, SecondOrderMode};
use crate::stability::{self, Search, Seed, StabilityMode};
use crate::uhf::{DiisMode, UhfResult};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::IntegralEngine;
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

/// When a certified run restarts from perturbed orbitals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MultiStart {
    /// Never: analyse and follow only.
    Never,
    /// When the softest Hessian eigenvalue of the analysed state is below
    /// [`CertifySettings::soft_threshold`]: a soft mode is where alternative
    /// (broken-symmetry) solutions live. The default.
    #[default]
    WhenSoft,
    /// Always.
    Always,
}

/// Certify-mode controls ([`unrestricted`], [`certificate`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CertifySettings {
    /// Lowest Hessian eigenvalues reported, `1..=`[`stability::FOLLOWED_ROOTS`].
    pub modes: usize,
    /// Davidson residual tolerance, Hartree per squared radian.
    pub tolerance: f64,
    /// Davidson iteration cap.
    pub max_iterations: u32,
    /// Eigenvalue below which the state is a saddle and is followed.
    pub threshold: f64,
    /// Instabilities followed at most.
    pub max_follows: u32,
    /// First rotation along an unstable mode, radians; doubled (to at most
    /// one radian) when the descent returns to the saddle.
    pub follow_step: f64,
    /// When to run the multi-start.
    pub multi_start: MultiStart,
    /// Perturbed restarts.
    pub starts: u32,
    /// Largest element of each start's random antisymmetric generator over
    /// all orbitals, radians.
    pub perturbation: f64,
    /// Seed of the deterministic generator stream.
    pub seed: u64,
    /// Softest eigenvalue below which [`MultiStart::WhenSoft`] restarts,
    /// Hartree per squared radian.
    pub soft_threshold: f64,
    /// Energies closer than this are one solution (with `⟨S²⟩` within 1e-3).
    pub distinct_energy: f64,
}

impl Default for CertifySettings {
    fn default() -> Self {
        Self {
            modes: 2,
            tolerance: 1e-5,
            max_iterations: 60,
            threshold: stability::DEFAULT_THRESHOLD,
            max_follows: 3,
            follow_step: 0.2,
            multi_start: MultiStart::WhenSoft,
            starts: 4,
            perturbation: 0.05,
            seed: 0x5eed_c0de,
            soft_threshold: 1e-2,
            distinct_energy: 1e-6,
        }
    }
}

/// What can be said about a converged state from its orbital Hessian.
#[derive(Debug, Clone, PartialEq)]
pub struct Certificate {
    /// The lowest Ritz values found, lowest first, Hartree per squared radian.
    /// Each is an upper bound on the corresponding eigenvalue.
    pub eigenvalues: Vec<f64>,
    /// Whether the solve resolved them and its guards (see
    /// [`stability::Modes::converged`]).
    pub converged: bool,
    /// What the solve searched; [`Search::exhaustive`] is the only case in
    /// which the lowest value is the Hessian's lowest and not the lowest
    /// found.
    pub search: Search,
    /// Converged, and the lowest value at or above `−threshold`: a local
    /// minimum to the evidence of the solve. False proves nothing when not
    /// converged; a value below `−threshold` proves a saddle.
    pub minimum: bool,
    /// `‖g‖` of the orbital gradient at the state.
    pub gradient_norm: f64,
    /// `½ gᵀH⁻¹g`, Hartree: exact in the soft subspace, diagonal
    /// (orbital-energy differences, clamped as the CG preconditioner is)
    /// elsewhere. A linearization, not a bound; `None` on a saddle.
    pub linearized_error: Option<f64>,
    /// The soft subspace's share of [`Self::linearized_error`].
    pub soft_error: Option<f64>,
}

/// One solution a certified run converged to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solution {
    /// Total energy, Hartree.
    pub energy: f64,
    /// `⟨S²⟩`.
    pub s_squared: f64,
    /// SCF iterations of the solve that reached it.
    pub iterations: u32,
    /// The multi-start index that reached it; `None` for the ordinary solve
    /// and its follows.
    pub start: Option<u32>,
}

/// A certified result: the lowest solution found, its certificate, and the
/// record of the search.
#[derive(Debug, Clone)]
pub struct Certified<T> {
    /// The lowest-energy solution found.
    pub state: T,
    /// The certificate of [`Self::state`].
    pub certificate: Certificate,
    /// Every solve that converged, in the order run (ordinary solve first).
    pub solutions: Vec<Solution>,
    /// Distinct solutions among [`Self::solutions`].
    pub distinct: usize,
    /// Instabilities followed to a lower energy.
    pub follows: u32,
    /// Whether the multi-start ran.
    pub multi_start: bool,
    /// Restarts that did not converge.
    pub failed_starts: u32,
}

/// The certificate of the state `problem` describes.
///
/// # Errors
/// Propagates eigensolver, integral and matrix failures and cancellation.
pub fn certificate(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    settings: CertifySettings,
) -> Result<Certificate> {
    Ok(assess(ctx, problem, settings)?.0)
}

/// The certificate of `problem`'s state and its softest direction (zero
/// when there are no rotations).
fn assess(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    settings: CertifySettings,
) -> Result<(Certificate, Rotation)> {
    let modes = stability::lowest_modes(
        ctx,
        problem,
        settings.modes,
        Seed::Fresh(&[]),
        settings.max_iterations,
        settings.tolerance,
    )?;
    let gradient = problem.gradient()?;
    let lowest = modes.eigenvalues.first().copied().unwrap_or(f64::INFINITY);
    let saddle = lowest < -settings.threshold;
    let (linearized_error, soft_error) = if saddle {
        (None, None)
    } else {
        let (total, soft) = linearized(problem, &gradient, &modes)?;
        (Some(total), Some(soft))
    };
    let direction = modes
        .directions
        .first()
        .cloned()
        .unwrap_or_else(|| soscf::zeros_like(&gradient));
    Ok((
        Certificate {
            eigenvalues: modes.eigenvalues,
            converged: modes.converged,
            search: modes.search,
            minimum: modes.converged && !saddle,
            gradient_norm: soscf::norm(&gradient),
            linearized_error,
            soft_error,
        },
        direction,
    ))
}

/// Smallest diagonal entry used on the complement: the CG preconditioner's
/// clamp (`soscf::MIN_PRECONDITIONER`).
const DIAGONAL_FLOOR: f64 = 0.05;

/// `(½ gᵀH⁻¹g, its soft part)` with the soft modes exact and the diagonal
/// on the complement. Modes at or below 1e-12 are left to the diagonal.
fn linearized(
    problem: &dyn SecondOrder,
    gradient: &Rotation,
    modes: &stability::Modes,
) -> Result<(f64, f64)> {
    let mut rest = gradient.clone();
    let mut soft = 0.0;
    for (theta, direction) in modes.eigenvalues.iter().zip(&modes.directions) {
        if *theta > 1e-12 {
            let along = soscf::dot(gradient, direction);
            soft += 0.5 * along * along / theta;
            rest = soscf::axpy(&rest, -along, direction)?;
        }
    }
    let diagonal = problem.preconditioner();
    let mut hard = 0.0;
    for (block, d) in rest.iter().zip(&diagonal) {
        for (g, h) in block.as_slice().iter().zip(d.as_slice()) {
            hard += 0.5 * g * g / h.abs().max(DIAGONAL_FLOOR);
        }
    }
    Ok((soft + hard, soft))
}

/// A certified unrestricted solve: UHF, or UKS when `contribution` carries a
/// density kernel. See the module documentation.
///
/// `settings.stability` is not read: the inner solves run without their own
/// analysis and this one replaces it (real rotations only).
///
/// # Errors
/// Refuses a contribution without a density kernel (its Hessian is not the
/// one the analysis would use); propagates preparation, SCF, eigensolver and
/// cancellation failures. A restart that does not converge is counted in
/// [`Certified::failed_starts`], not raised.
// The run in the order the module documentation gives it: solve, follow,
// multi-start, keep the lowest.
#[allow(clippy::too_many_lines)]
pub fn unrestricted(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    contribution: Option<&dyn FockContribution>,
    certify: CertifySettings,
) -> Result<Certified<UhfResult>> {
    if let Some(term) = contribution
        && term.density_kernel().is_none()
    {
        return Err(QError::Unsupported {
            what: format!("certified unrestricted run with {}", term.name()),
            hint: Some(
                "the term implements no density kernel, and the Hartree-Fock Hessian is not \
                 the Kohn-Sham one"
                    .into(),
            ),
        });
    }
    let ctx = ctx.child("certify");
    let occ = mol.occupation()?;
    let mut inner = settings;
    inner.stability.mode = StabilityMode::Off;
    let prep = prepare(&ctx, mol, basis, engine, inner, occ.alpha)?;
    let Guess { alpha, beta } = seed(
        &ctx,
        inner.guess,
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
    let solver = Solver {
        prep: &prep,
        occ,
        settings: inner,
        contribution,
        certify,
    };
    let mut state = solver.converge(&ctx, [alpha, beta])?;
    let mut solutions = vec![record(&state, None)];
    let (mut state_certificate, followed) = solver.follow(&ctx, &mut state, &mut solutions)?;
    let mut follows = followed;

    let softest = state_certificate
        .eigenvalues
        .first()
        .copied()
        .unwrap_or(f64::INFINITY);
    let multi_start = match certify.multi_start {
        MultiStart::Never => false,
        MultiStart::Always => true,
        MultiStart::WhenSoft => softest < certify.soft_threshold,
    } && certify.starts > 0;
    let mut failed_starts = 0;
    if multi_start {
        let base = [
            state.alpha.coefficients.clone(),
            state.beta.coefficients.clone(),
        ];
        let mut best: Option<UhfResult> = None;
        for start in 0..certify.starts {
            ctx.check_cancelled()?;
            let rotated = [
                perturbed(&base[0], certify, start, 0)?,
                perturbed(&base[1], certify, start, 1)?,
            ];
            let densities = [
                density_from_coefficients(&rotated[0], occ.alpha, prep.nbf, 1.0),
                density_from_coefficients(&rotated[1], occ.beta, prep.nbf, 1.0),
            ];
            match solver.converge(&ctx, densities) {
                Ok(found) => {
                    solutions.push(record(&found, Some(start)));
                    if best
                        .as_ref()
                        .is_none_or(|b| found.energy_total < b.energy_total)
                    {
                        best = Some(found);
                    }
                }
                Err(QError::ScfNoConvergence { .. }) => failed_starts += 1,
                Err(error) => return Err(error),
            }
        }
        if let Some(mut found) =
            best.filter(|b| b.energy_total < state.energy_total - certify.distinct_energy)
        {
            let (found_certificate, more) = solver.follow(&ctx, &mut found, &mut solutions)?;
            follows += more;
            state = found;
            state_certificate = found_certificate;
        }
    }
    let distinct = distinct(&solutions, certify.distinct_energy);
    Ok(Certified {
        state,
        certificate: state_certificate,
        solutions,
        distinct,
        follows,
        multi_start,
        failed_starts,
    })
}

/// Everything one certified unrestricted run's solves share.
struct Solver<'a> {
    prep: &'a Prepared,
    occ: Occupation,
    settings: ScfSettings,
    contribution: Option<&'a dyn FockContribution>,
    certify: CertifySettings,
}

impl Solver<'_> {
    fn converge(&self, ctx: &Ctx, densities: [Matrix<f64>; 2]) -> Result<UhfResult> {
        self.converge_with(ctx, densities, self.settings)
    }

    fn converge_with(
        &self,
        ctx: &Ctx,
        densities: [Matrix<f64>; 2],
        settings: ScfSettings,
    ) -> Result<UhfResult> {
        crate::uhf::iterate(
            ctx,
            self.prep,
            densities,
            self.occ,
            settings,
            self.contribution,
            DiisMode::Independent,
        )
    }

    /// Certify `state`, and while it is a saddle descend from it with the
    /// trust-region Newton path; returns the final certificate and the
    /// number of descents.
    fn follow(
        &self,
        ctx: &Ctx,
        state: &mut UhfResult,
        solutions: &mut Vec<Solution>,
    ) -> Result<(Certificate, u32)> {
        let mut follows = 0;
        let mut attempts = 0;
        let mut step = self.certify.follow_step;
        loop {
            let (found, direction) = self.analyse(ctx, state)?;
            let saddle = found
                .eigenvalues
                .first()
                .is_some_and(|&v| v < -self.certify.threshold);
            if !saddle || attempts >= self.certify.max_follows {
                return Ok((found, follows));
            }
            attempts += 1;
            let rotated = [
                soscf::rotate(
                    &state.alpha.coefficients,
                    &soscf::scaled(&direction[0], step),
                    self.occ.alpha,
                )?,
                soscf::rotate(
                    &state.beta.coefficients,
                    &soscf::scaled(&direction[1], step),
                    self.occ.beta,
                )?,
            ];
            let mut descent = self.settings;
            descent.second_order.mode = SecondOrderMode::Always;
            let next = self.converge_with(
                ctx,
                [
                    density_from_coefficients(&rotated[0], self.occ.alpha, self.prep.nbf, 1.0),
                    density_from_coefficients(&rotated[1], self.occ.beta, self.prep.nbf, 1.0),
                ],
                descent,
            )?;
            if next.energy_total < state.energy_total - DESCENT {
                solutions.push(record(&next, None));
                *state = next;
                follows += 1;
                step = self.certify.follow_step;
            } else {
                step = (2.0 * step).min(1.0);
            }
        }
    }

    /// The certificate of `state` and its softest direction.
    fn analyse(&self, ctx: &Ctx, state: &UhfResult) -> Result<(Certificate, Rotation)> {
        let (alpha, beta) = (&state.alpha.density, &state.beta.density);
        let eri = &self.prep.eri;
        let (j_alpha, k_alpha) = eri.build_jk(ctx, alpha)?;
        let (j_beta, k_beta) = eri.build_jk(ctx, beta)?;
        let hybrid = self
            .contribution
            .map_or(1.0, FockContribution::exact_exchange);
        let coulomb = self.prep.h_core.axpy(1.0, &j_alpha)?.axpy(1.0, &j_beta)?;
        let mut fock_alpha = coulomb.axpy(-hybrid, &k_alpha)?;
        let mut fock_beta = coulomb.axpy(-hybrid, &k_beta)?;
        if let Some(term) = self.contribution {
            let evaluated = term.evaluate(ctx, &Density::Unrestricted { alpha, beta })?;
            if let Some(potential) = evaluated.fock {
                fock_alpha = fock_alpha.axpy(1.0, potential.alpha())?;
                fock_beta = fock_beta.axpy(1.0, potential.beta())?;
            }
        }
        let frames = [frame(ctx, self.prep, alpha)?, frame(ctx, self.prep, beta)?];
        let mut problem = soscf::Uhf::with_exact_exchange(
            ctx,
            [&fock_alpha, &fock_beta],
            [&frames[0], &frames[1]],
            [self.occ.alpha, self.occ.beta],
            eri,
            hybrid,
        )?;
        if let Some(kernel) = self.contribution.and_then(FockContribution::density_kernel) {
            problem = problem.with_kernel(kernel, [alpha.clone(), beta.clone()]);
        }
        assess(ctx, &problem, self.certify)
    }
}

/// Orbitals whose leading columns span `density` (`P = C_o C_oᵀ`).
///
/// Not the result's coefficients: those diagonalize the last Fock matrix,
/// which was built from `density`, so they are one SCF step ahead of the
/// energy reported and their gradient is zero by construction. The frame
/// is `X U`, with `U` the eigenvectors of `Xᵀ S P S X` (eigenvalues one and
/// zero for the idempotent density of any determinant), largest first.
fn frame(ctx: &Ctx, prep: &Prepared, density: &Matrix<f64>) -> Result<Matrix<f64>> {
    let sx = prep.overlap.matmul(&prep.x)?;
    let projected = sx.transpose().matmul(density)?.matmul(&sx)?;
    let (_, vectors) = linalg::eigh(ctx, &projected)?;
    let n = vectors.cols();
    let mut ordered = Matrix::zeros(vectors.rows(), n);
    for j in 0..n {
        for i in 0..vectors.rows() {
            ordered.set(i, j, vectors.get(i, n - 1 - j));
        }
    }
    prep.x.matmul(&ordered)
}

/// The energy a descent must lose to count, Hartree.
const DESCENT: f64 = 1e-7;

fn record(state: &UhfResult, start: Option<u32>) -> Solution {
    Solution {
        energy: state.energy_total,
        s_squared: state.s_squared,
        iterations: state.iterations,
        start,
    }
}

/// Solutions that differ in energy by more than `tolerance` or in `⟨S²⟩` by
/// more than 1e-3, counted greedily in energy order.
fn distinct(solutions: &[Solution], tolerance: f64) -> usize {
    let mut sorted: Vec<Solution> = solutions.to_vec();
    sorted.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    let mut kept: Vec<Solution> = Vec::new();
    for s in sorted {
        if !kept.iter().any(|k| {
            (k.energy - s.energy).abs() <= tolerance && (k.s_squared - s.s_squared).abs() <= 1e-3
        }) {
            kept.push(s);
        }
    }
    kept.len()
}

/// `C exp(K)` with `K` a random antisymmetric matrix over all orbitals,
/// elements uniform in `[−perturbation, perturbation]`, drawn from the
/// stream of (`seed`, `start`, `spin`) in a fixed order.
fn perturbed(
    coefficients: &Matrix<f64>,
    certify: CertifySettings,
    start: u32,
    spin: u64,
) -> Result<Matrix<f64>> {
    let n = coefficients.cols();
    let mut state = certify.seed
        ^ (u64::from(start).wrapping_add(1)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ spin.wrapping_add(1).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let mut k = Matrix::zeros(n, n);
    for j in 0..n {
        for i in j + 1..n {
            let value = certify.perturbation * (2.0 * uniform(&mut state) - 1.0);
            k.set(i, j, value);
            k.set(j, i, -value);
        }
    }
    coefficients.matmul(&linalg::expm_skew(&k)?)
}

/// SplitMix64, mapped to `[0, 1)` from the top 53 bits.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    #[allow(clippy::cast_precision_loss)]
    let top = (z >> 11) as f64;
    top / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests;
