//! Block (multi-right-hand-side) reduced-space solver for coupled-perturbed
//! equations that share one orbital Hessian.
//!
//! # Why one subspace for all perturbations
//!
//! A nuclear Hessian needs `3N` first-order responses, all against the same
//! orbital Hessian `A`. The per-coordinate path runs one preconditioned
//! conjugate-gradient (or GMRES) solve per Cartesian coordinate, and each
//! solve rebuilds, from nothing, a Krylov space that is mostly the span the
//! previous coordinate already explored: the right-hand sides of nearby atoms
//! differ, but the low-lying part of `A`'s spectrum that slows every solve is
//! the same. This solver keeps one orthonormal expansion space `V` and its
//! image `AV` for all right-hand sides, the reduced-space scheme VeloxChem uses
//! for its multi-right-hand-side CPKS (Andersen et al., JPCA 2026). Each round
//! adds the preconditioned residuals of the still-unconverged columns, after
//! orthogonalising them against `V` and dropping the ones that are already in
//! it, applies `A` to that batch in one call, and solves the small Galerkin
//! problem `(VᵀAV) Y = VᵀB` for every column at once. Columns converge together
//! because each new vector helps every column, and a batch of trial vectors can
//! share one pass over the integrals ([`FockBatch`]).
//!
//! # What the residual means
//!
//! The residual `R = B − AV·Y` is formed from the stored images, not from a
//! recurrence, so it is the true residual of the returned solution up to the
//! rounding of the stored products. It is the same quantity the per-coordinate
//! CG reports (relative to `‖b‖`), so the same tolerance means the same thing.
//! The Galerkin condition is the right one for a symmetric `A` (RHF/UHF and
//! unscreened KS): it minimises the `A`-norm error, and it makes the response
//! contraction stationary — which is what turns the residual into a computable
//! Hessian-error estimate in [`crate::cphf::directional::molecular::hessian::block`].
//! For a mildly nonsymmetric screened KS Jacobian the same projection is the
//! full-orthogonalisation method; convergence is still checked on the true
//! residual, never assumed.
//!
//! The space always starts from the preconditioned right-hand sides. Seeding it
//! with a nearby geometry's subspace or with stability modes was measured and
//! saved at most 5% of the products (H₂CO/6-31G); removed 2026-11-18.

pub mod frequency;

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::Repulsion;
use qemicore_tensor::{
    dense::Matrix,
    gemm::{self, MatMut, MatRef, Mode, Op, Order},
    linalg,
    mean_field::TwoElectron,
    workspace::Reservation,
};
use std::cell::Cell;

use crate::soscf::{self, Rotation};

/// Relative residual at which a column is converged; the per-coordinate value.
pub const TOLERANCE: f64 = super::TOLERANCE;
/// Expansion rounds allowed before the solve is declared stalled.
///
/// Each round adds at most one vector per unconverged column; well-conditioned
/// orbital Hessians in the bases this build vendors converge in ten to twenty.
pub const MAX_ROUNDS: usize = 100;
/// A new trial vector whose norm falls below this fraction of its norm before
/// orthogonalisation is already in the subspace and is dropped.
const DEPENDENCE: f64 = 1e-10;
/// Smallest preconditioner magnitude, as in the restarted GMRES.
const PRECONDITIONER_FLOOR: f64 = 0.05;
/// Largest AO dimension for the dense batched Fock route; above it the
/// permuted integral copy would cost more memory than it saves time.
const DENSE_BATCH_LIMIT: usize = 64;

/// How a nuclear Hessian solves its first-order responses.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Solver {
    /// One preconditioned Krylov solve per Cartesian coordinate. The default,
    /// bit-identical to the path that predates the block solver.
    #[default]
    PerCoordinate,
    /// All coordinates in one shared reduced space.
    Block(BlockSettings),
}

/// Controls of the block solve.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockSettings {
    /// Relative residual at which every column is converged.
    pub tolerance: f64,
    /// Expansion rounds before the solve is declared stalled.
    pub max_rounds: usize,
    /// When to stop: on the residual alone, or on predicted frequency error.
    pub stopping: Stopping,
    /// Subtract the first-order residual estimate from the assembled Hessian.
    ///
    /// The correction equals the Hylleraas (stationary) form of the response
    /// contraction, so the corrected Hessian's error is second order in the
    /// residuals. Off by default: the uncorrected Hessian is what the
    /// per-coordinate path returns, and the estimate is reported either way.
    pub correct: bool,
    /// Keep the relaxed AO density derivatives for property derivatives
    /// (atomic polar tensors) after the Hessian is assembled.
    pub retain_densities: bool,
    /// Lowest orbital-Hessian eigenvalue, if known (for example from a
    /// stability analysis). It turns the second-order remainder of the error
    /// estimate into a bound. Without it only the Ritz estimate is reported.
    pub lowest_eigenvalue: Option<f64>,
}

impl Default for BlockSettings {
    fn default() -> Self {
        Self {
            tolerance: TOLERANCE,
            max_rounds: MAX_ROUNDS,
            stopping: Stopping::Residual,
            correct: false,
            retain_densities: false,
            lowest_eigenvalue: None,
        }
    }
}

/// Stopping rule of the block solve.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Stopping {
    /// Every column below [`BlockSettings::tolerance`].
    #[default]
    Residual,
    /// Stop as soon as the predicted largest harmonic-frequency error, mapped
    /// from the residual Hessian-error estimate and its second-order
    /// remainder ([`frequency_figure`]), is below a target.
    Frequency(FrequencyTarget),
}

/// Target of the adaptive (frequency) stopping rule.
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyTarget {
    /// Largest admitted `|δω_k|`, in cm⁻¹.
    pub tolerance_cm: f64,
    /// Atomic masses in u; tabulated most-abundant isotopes when absent.
    pub masses_u: Option<Vec<f64>>,
    /// Modes with `|ω|` below this (cm⁻¹) are excluded from the test: their
    /// first-order error `δλ/(2ω)` diverges and they are not vibrations at a
    /// stationary point (translations and rotations are projected anyway).
    pub floor_cm: f64,
    /// The rule is consulted only once every column's relative residual is
    /// below this ceiling, so the first-order estimate it relies on is in its
    /// linear regime.
    pub residual_ceiling: f64,
}

impl Default for FrequencyTarget {
    fn default() -> Self {
        Self {
            tolerance_cm: 0.1,
            masses_u: None,
            floor_cm: 50.0,
            residual_ceiling: 1e-3,
        }
    }
}

/// A linear operator applied to a batch of orbital-rotation vectors.
pub trait Batch {
    /// `A v` for every `v`; one Fock-response build per vector, shared passes
    /// where the integral representation allows.
    ///
    /// # Errors
    /// Propagates integral, kernel, shape and cancellation failures.
    fn apply(&self, vectors: &[Rotation]) -> Result<Vec<Rotation>>;

    /// Diagonal approximation used as the preconditioner.
    fn diagonal(&self) -> Rotation;
}

/// One round's state, handed to a stopping monitor.
#[derive(Debug)]
pub struct Progress<'s> {
    /// Completed rounds, starting at one.
    pub round: usize,
    /// Current solutions `x_k`.
    pub solutions: &'s [Rotation],
    /// Current residuals `b_k − A x_k` in the solver's scaling.
    pub residuals: &'s [Rotation],
    /// Relative residuals `‖r_k‖/‖b_k‖` (zero for a zero right-hand side).
    pub relative: &'s [f64],
    /// The projected operator `VᵀAV` of this round, for [`Self::ritz_lowest`].
    projected: &'s [Vec<f64>],
}

impl Progress<'_> {
    /// Smallest Ritz value of this round's subspace (symmetric part): an
    /// upper bound on the operator's lowest eigenvalue, computed on demand
    /// because a large subspace makes it worth not paying every round.
    ///
    /// # Errors
    /// Propagates eigensolver failures and cancellation.
    pub fn ritz_lowest(&self, ctx: &Ctx) -> Result<f64> {
        ritz_lowest(ctx, self.projected)
    }
}

/// The largest predicted harmonic-frequency error (cm⁻¹) a frequency
/// stopping rule tests against its target, from the affine Hessian `current`
/// and the first-order estimate `delta` of this round.
///
/// The first-order estimate alone is not enough: in a shared Galerkin
/// subspace its `κ_Aᵀ r_B` part vanishes identically (and for ROHF, with no
/// metric term, so does the whole estimate), while the true error keeps the
/// second-order `r_Aᵀ A⁻¹ r_B`. Each mode's figure therefore adds the
/// first-order image of the remainder bound `‖r_A‖‖r_B‖/λ`, with `λ` the
/// supplied lowest orbital-Hessian eigenvalue or, failing that, this round's
/// lowest Ritz value — an upper bound on `λ_min`, so then an estimate rather
/// than a bound. When that value is not positive the operator is indefinite
/// (an orbital-unstable reference: the ROHF ²Π radicals reach this) and no
/// eigenvalue bounds `r_Aᵀ A⁻¹ r_B`; the figure is then infinite, so the rule
/// never stops early and the solve runs to the residual tolerance.
///
/// # Errors
/// Propagates those of [`frequency::predicted_errors_with_remainder`] and of
/// [`Progress::ritz_lowest`].
pub fn frequency_figure(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    current: &Matrix<f64>,
    delta: &Matrix<f64>,
    progress: &Progress<'_>,
    lowest_eigenvalue: Option<f64>,
    target: &FrequencyTarget,
) -> Result<f64> {
    let lambda = match lowest_eigenvalue {
        Some(lambda) => lambda,
        None => progress.ritz_lowest(ctx)?,
    };
    if !(lambda.is_finite() && lambda > 0.0) {
        return Ok(f64::INFINITY);
    }
    let norms: Vec<f64> = progress.residuals.iter().map(soscf::norm).collect();
    let modes = frequency::predicted_errors_with_remainder(
        ctx,
        mol,
        current,
        delta,
        Some((norms.as_slice(), lambda)),
        target.masses_u.as_deref(),
    )?;
    Ok(frequency::largest(&modes, target.floor_cm))
}

/// Converged block solve and what it cost.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Solutions, one per right-hand side.
    pub solutions: Vec<Rotation>,
    /// Final residuals `b_k − A x_k`, in the solver's scaling.
    pub residuals: Vec<Rotation>,
    /// Final relative residuals.
    pub relative: Vec<f64>,
    /// Expansion rounds taken.
    pub rounds: usize,
    /// Operator products (Fock-response builds) spent.
    pub products: usize,
    /// Largest relative residual after each round.
    pub history: Vec<f64>,
    /// Whether the solve stopped on the monitor rather than the residual.
    pub stopped_early: bool,
    /// Smallest eigenvalue of the symmetric part of the projected operator.
    /// A Rayleigh–Ritz value: an upper bound on the true lowest eigenvalue,
    /// and therefore only an estimate where a lower bound is needed.
    pub ritz_lowest: f64,
}

/// Solve `A x_k = b_k` for all right-hand sides in one shared subspace.
///
/// The monitor is called after every round with the current solutions and may
/// end the solve early by returning `true`.
///
/// # Errors
/// Refuses mismatched shapes and nonfinite data, a singular projected problem,
/// a stalled expansion (every new vector already in the space) and exhausting
/// `max_rounds`; propagates operator failures and cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "one solver loop: expansion, projection, convergence and monitor"
)]
pub fn solve(
    ctx: &Ctx,
    operator: &dyn Batch,
    rhs: &[Rotation],
    tolerance: f64,
    max_rounds: usize,
    monitor: &mut dyn FnMut(&Progress<'_>) -> Result<bool>,
) -> Result<Solution> {
    ctx.check_cancelled()?;
    if !(tolerance.is_finite() && tolerance > 0.0) || max_rounds == 0 {
        return Err(invalid(
            "block tolerance must be positive and rounds nonzero",
        ));
    }
    let diagonal = operator.diagonal();
    let norms: Vec<f64> = rhs.iter().map(soscf::norm).collect();
    if norms.iter().any(|n| !n.is_finite()) {
        return Err(numeric("nonfinite right-hand side"));
    }
    let zero = soscf::zeros_like(&diagonal);
    let mut solutions = vec![zero.clone(); rhs.len()];
    let mut residuals: Vec<Rotation> = rhs.to_vec();
    let mut relative = vec![0.0; rhs.len()];
    if norms.iter().all(|&n| n == 0.0) {
        return Ok(Solution {
            solutions,
            residuals,
            relative,
            rounds: 0,
            products: 0,
            history: Vec::new(),
            stopped_early: false,
            ritz_lowest: f64::NAN,
        });
    }
    let mut basis: Vec<Rotation> = Vec::new();
    let mut images: Vec<Rotation> = Vec::new();
    let mut projected: Vec<Vec<f64>> = Vec::new();
    let mut trials: Vec<Rotation> = rhs
        .iter()
        .zip(&norms)
        .filter(|&(_, &n)| n > 0.0)
        .map(|(b, _)| precondition(b, &diagonal))
        .collect();
    let mut products = 0;
    let mut history = Vec::new();
    for round in 1..=max_rounds {
        ctx.check_cancelled()?;
        let fresh = orthonormalize(ctx, trials, &basis)?;
        if fresh.is_empty() {
            return Err(numeric(&format!(
                "block expansion stalled after {} rounds with relative residual {:.3e}",
                round - 1,
                history.last().copied().unwrap_or(f64::NAN)
            )));
        }
        let fresh_images = operator.apply(&fresh)?;
        if fresh_images.len() != fresh.len() {
            return Err(numeric("operator returned the wrong number of images"));
        }
        products += fresh.len();
        for image in &fresh_images {
            check(ctx, image, &diagonal)?;
        }
        let old = basis.len();
        basis.extend(fresh);
        images.extend(fresh_images);
        // Grow G = VᵀAV by the new rows and columns only.
        for row in &mut projected {
            row.resize(basis.len(), 0.0);
        }
        projected.resize(basis.len(), vec![0.0; basis.len()]);
        for i in 0..basis.len() {
            for j in 0..basis.len() {
                if i >= old || j >= old {
                    projected[i][j] = soscf::dot(&basis[i], &images[j]);
                }
            }
        }
        let factor = Lu::new(&projected)?;
        let mut worst = 0.0_f64;
        for (k, b) in rhs.iter().enumerate() {
            if norms[k] == 0.0 {
                continue;
            }
            let coefficients: Vec<f64> = basis.iter().map(|v| soscf::dot(v, b)).collect();
            let y = factor.solve(&coefficients)?;
            let mut x = zero.clone();
            let mut r = b.clone();
            for (i, &weight) in y.iter().enumerate() {
                x = soscf::axpy(&x, weight, &basis[i])?;
                r = soscf::axpy(&r, -weight, &images[i])?;
            }
            relative[k] = soscf::norm(&r) / norms[k];
            if !relative[k].is_finite() {
                return Err(numeric("nonfinite block residual"));
            }
            worst = worst.max(relative[k]);
            solutions[k] = x;
            residuals[k] = r;
        }
        history.push(worst);
        let converged = worst <= tolerance;
        let stop = !converged
            && monitor(&Progress {
                round,
                solutions: &solutions,
                residuals: &residuals,
                relative: &relative,
                projected: &projected,
            })?;
        if converged || stop {
            let ritz_lowest = ritz_lowest(ctx, &projected)?;
            return Ok(Solution {
                solutions,
                residuals,
                relative,
                rounds: round,
                products,
                history,
                stopped_early: stop,
                ritz_lowest,
            });
        }
        trials = residuals
            .iter()
            .zip(&relative)
            .filter(|&(_, &rel)| rel > tolerance)
            .map(|(r, _)| precondition(r, &diagonal))
            .collect();
    }
    Err(numeric(&format!(
        "block response did not converge in {max_rounds} rounds; largest relative residual \
         {:.3e} against {tolerance:.1e}",
        history.last().copied().unwrap_or(f64::NAN)
    )))
}

fn ritz_lowest(ctx: &Ctx, projected: &[Vec<f64>]) -> Result<f64> {
    let m = projected.len();
    let mut symmetric = Matrix::zeros(m, m);
    for (i, row) in projected.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            symmetric.set(i, j, 0.5 * (value + projected[j][i]));
        }
    }
    Ok(linalg::eigvalsh(ctx, &symmetric)?
        .first()
        .copied()
        .unwrap_or(f64::NAN))
}

/// Two-pass modified Gram–Schmidt of `trials` against `basis` and each other.
fn orthonormalize(ctx: &Ctx, trials: Vec<Rotation>, basis: &[Rotation]) -> Result<Vec<Rotation>> {
    let mut accepted: Vec<Rotation> = Vec::new();
    for mut v in trials {
        ctx.check_cancelled()?;
        let before = soscf::norm(&v);
        if !before.is_finite() {
            return Err(numeric("nonfinite trial vector"));
        }
        if before == 0.0 {
            continue;
        }
        for _ in 0..2 {
            for q in basis.iter().chain(&accepted) {
                let c = soscf::dot(q, &v);
                v = soscf::axpy(&v, -c, q)?;
            }
        }
        let after = soscf::norm(&v);
        if after > DEPENDENCE * before {
            accepted.push(v.iter().map(|m| soscf::scaled(m, 1.0 / after)).collect());
        }
    }
    Ok(accepted)
}

/// `M⁻¹ v` with the floored diagonal, sign kept, as in the restarted GMRES.
pub(crate) fn precondition(vector: &Rotation, diagonal: &Rotation) -> Rotation {
    vector
        .iter()
        .zip(diagonal)
        .map(|(v, d)| {
            let mut out = Matrix::zeros(v.rows(), v.cols());
            for i in 0..v.rows() {
                for j in 0..v.cols() {
                    let d = d.get(i, j);
                    let denominator = if d < 0.0 {
                        -d.abs().max(PRECONDITIONER_FLOOR)
                    } else {
                        d.max(PRECONDITIONER_FLOOR)
                    };
                    out.set(i, j, v.get(i, j) / denominator);
                }
            }
            out
        })
        .collect()
}

fn check(ctx: &Ctx, vector: &Rotation, shape: &Rotation) -> Result<()> {
    ctx.check_cancelled()?;
    if vector.len() != shape.len()
        || vector
            .iter()
            .zip(shape)
            .any(|(v, s)| v.rows() != s.rows() || v.cols() != s.cols() || !v.all_finite())
    {
        return Err(numeric("operator image is malformed or nonfinite"));
    }
    Ok(())
}

/// Dense LU with partial pivoting of the small projected matrix.
///
/// A pivot below `1e-14` of the largest entry marks a direction the operator
/// does not see (an exactly flat orbital rotation, such as the rotation
/// between the degenerate π components of a ²Π radical). Its coefficient is
/// set to zero — the minimum-norm choice along that direction — instead of
/// being amplified by rounding. A right-hand side with a component along such
/// a direction is not solvable at all, and the residual check reports it.
struct Lu {
    m: usize,
    factors: Vec<f64>,
    pivots: Vec<usize>,
    deficient: Vec<bool>,
}

impl Lu {
    fn new(a: &[Vec<f64>]) -> Result<Self> {
        let m = a.len();
        let mut lu: Vec<f64> = a.iter().flat_map(|row| row.iter().copied()).collect();
        let scale = lu.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
        if !scale.is_finite() || scale == 0.0 {
            return Err(numeric("singular projected response problem"));
        }
        let mut pivots = vec![0; m];
        let mut deficient = vec![false; m];
        for k in 0..m {
            let (p, best) = (k..m)
                .map(|i| (i, lu[i * m + k].abs()))
                .fold((k, -1.0), |acc, x| if x.1 > acc.1 { x } else { acc });
            pivots[k] = p;
            if best <= 1e-14 * scale {
                deficient[k] = true;
                if p != k {
                    for j in 0..m {
                        lu.swap(k * m + j, p * m + j);
                    }
                }
                // Every entry left in this column is at rounding size: no
                // elimination, zero multipliers.
                for i in k + 1..m {
                    lu[i * m + k] = 0.0;
                }
                continue;
            }
            if p != k {
                for j in 0..m {
                    lu.swap(k * m + j, p * m + j);
                }
            }
            let pivot = lu[k * m + k];
            for i in k + 1..m {
                let factor = lu[i * m + k] / pivot;
                lu[i * m + k] = factor;
                for j in k + 1..m {
                    lu[i * m + j] -= factor * lu[k * m + j];
                }
            }
        }
        Ok(Self {
            m,
            factors: lu,
            pivots,
            deficient,
        })
    }

    fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let m = self.m;
        let mut x = b.to_vec();
        for k in 0..m {
            x.swap(k, self.pivots[k]);
        }
        for i in 0..m {
            for j in 0..i {
                x[i] -= self.factors[i * m + j] * x[j];
            }
        }
        for i in (0..m).rev() {
            if self.deficient[i] {
                x[i] = 0.0;
                continue;
            }
            for j in i + 1..m {
                x[i] -= self.factors[i * m + j] * x[j];
            }
            x[i] /= self.factors[i * m + i];
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(numeric("nonfinite projected solution"));
        }
        Ok(x)
    }
}

/// Coulomb and exchange builds for a batch of densities.
///
/// With the exact integrals stored densely and at most
/// 64 AOs, all densities share two matrix products over the `n² × n²`
/// integral matrix (one in `(μν|λσ)` order for J, one in `(μλ|νσ)` order for
/// K), so a batch costs one pass instead of one per density. Any other
/// representation (packed beyond the limit, fitted, direct) falls back to the
/// provider's own build, one density at a time; the result is the same
/// operator, summed in a different order.
pub struct FockBatch<'a> {
    ctx: &'a Ctx,
    eri: &'a dyn TwoElectron<Value = f64>,
    n: usize,
    dense: Option<(&'a [f64], Vec<f64>)>,
    builds: Cell<usize>,
    _memory: Option<Reservation<'a>>,
}

impl<'a> FockBatch<'a> {
    /// Prepare batched builds on `eri` for an `n`-function basis.
    ///
    /// # Errors
    /// Refuses memory for the permuted integral copy; propagates cancellation.
    pub fn new(ctx: &'a Ctx, eri: &'a Repulsion, n: usize) -> Result<Self> {
        Self::with_operator(ctx, eri, eri.as_dense(), n)
    }

    /// Batched builds of `operator`, using `dense` (the same interaction's
    /// exact integrals, when stored) for the shared-pass route. A screened
    /// or linearised operator must only be paired with integrals it equals.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn with_operator(
        ctx: &'a Ctx,
        operator: &'a dyn TwoElectron<Value = f64>,
        dense: Option<&'a [f64]>,
        n: usize,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let eri = operator;
        let dense = match dense {
            Some(values) if n <= DENSE_BATCH_LIMIT && values.len() == n.pow(4) => Some(values),
            _ => None,
        };
        let (memory, dense) = if let Some(values) = dense {
            let bytes = u64::try_from(values.len() * 8).map_err(|_| invalid("size overflow"))?;
            let memory = Reservation::new(ctx, bytes)?;
            let n2 = n * n;
            let mut permuted = vec![0.0; values.len()];
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        for l in 0..n {
                            permuted[(i * n + k) * n2 + j * n + l] =
                                values[((i * n + j) * n + k) * n + l];
                        }
                    }
                }
            }
            (Some(memory), Some((values, permuted)))
        } else {
            (None, None)
        };
        Ok(Self {
            ctx,
            eri,
            n,
            dense,
            builds: Cell::new(0),
            _memory: memory,
        })
    }

    /// Density builds performed so far (one per density, J and K together).
    #[must_use]
    pub fn builds(&self) -> usize {
        self.builds.get()
    }

    /// `(J(P_d), K(P_d))` for every symmetric density.
    ///
    /// # Errors
    /// Propagates shape, provider and cancellation failures.
    pub fn jk(&self, densities: &[Matrix<f64>]) -> Result<Vec<(Matrix<f64>, Matrix<f64>)>> {
        self.ctx.check_cancelled()?;
        let n = self.n;
        if densities.iter().any(|p| p.rows() != n || p.cols() != n) {
            return Err(invalid("batched density shape does not match the basis"));
        }
        self.builds.set(self.builds.get() + densities.len());
        let Some((values, permuted)) = &self.dense else {
            return densities
                .iter()
                .map(|p| self.eri.build_jk(self.ctx, p))
                .collect();
        };
        let m = densities.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let n2 = n * n;
        let mut stacked = vec![0.0; n2 * m];
        for (d, p) in densities.iter().enumerate() {
            for k in 0..n {
                for l in 0..n {
                    stacked[(k * n + l) * m + d] = p.get(k, l);
                }
            }
        }
        let mut coulomb = vec![0.0; n2 * m];
        let mut exchange = vec![0.0; n2 * m];
        let b = MatRef::new(&stacked, n2, m, m)?;
        gemm::gemm_par(
            Order::Fused,
            Mode::Overwrite,
            Op::N,
            MatRef::new(values, n2, n2, n2)?,
            Op::N,
            b,
            MatMut::new(&mut coulomb, n2, m, m)?,
        )?;
        gemm::gemm_par(
            Order::Fused,
            Mode::Overwrite,
            Op::N,
            MatRef::new(permuted, n2, n2, n2)?,
            Op::N,
            b,
            MatMut::new(&mut exchange, n2, m, m)?,
        )?;
        self.ctx.check_cancelled()?;
        (0..m)
            .map(|d| {
                let mut j = Matrix::zeros(n, n);
                let mut k = Matrix::zeros(n, n);
                for mu in 0..n {
                    for nu in 0..n {
                        // Symmetrise: the exact maps are symmetric for a
                        // symmetric density, and the products round each
                        // triangle separately.
                        let jv =
                            0.5 * (coulomb[(mu * n + nu) * m + d] + coulomb[(nu * n + mu) * m + d]);
                        let kv = 0.5
                            * (exchange[(mu * n + nu) * m + d] + exchange[(nu * n + mu) * m + d]);
                        j.set(mu, nu, jv);
                        k.set(mu, nu, kv);
                    }
                }
                if !j.all_finite() || !k.all_finite() {
                    return Err(numeric("nonfinite batched Fock build"));
                }
                Ok((j, k))
            })
            .collect()
    }

    /// Restricted `G = J − (x/2) K` for every density, `x` the exact-exchange fraction.
    ///
    /// # Errors
    /// As [`Self::jk`].
    pub fn g(&self, densities: &[Matrix<f64>], exchange: f64) -> Result<Vec<Matrix<f64>>> {
        self.jk(densities)?
            .into_iter()
            .map(|(j, k)| j.axpy(-0.5 * exchange, &k))
            .collect()
    }
}

/// The closed-shell orbital Hessian of [`crate::soscf::Rhf`], applied to a batch.
///
/// `A κ = 4[(F_vv κ − κ F_oo) + C_vᵀ G(δP) C_o]` with `δP = 2(C_v κ C_oᵀ + h.c.)`,
/// the same operator and the same factor of four as the second-order SCF; only
/// the two-electron part is built for the whole batch at once.
pub struct RhfBatch<'a> {
    fock: FockBatch<'a>,
    occupied: Matrix<f64>,
    virtual_: Matrix<f64>,
    oo: Matrix<f64>,
    vv: Matrix<f64>,
    exchange: f64,
}

impl<'a> RhfBatch<'a> {
    /// Build the batched operator at a converged closed-shell reference.
    ///
    /// # Errors
    /// Propagates matrix and memory failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: &Matrix<f64>,
        coefficients: &Matrix<f64>,
        occupied: usize,
        eri: &'a Repulsion,
        exchange: f64,
    ) -> Result<Self> {
        let (o, v) = soscf::split_blocks(coefficients, occupied);
        let oo = o.transpose().matmul(&fock.matmul(&o)?)?;
        let vv = v.transpose().matmul(&fock.matmul(&v)?)?;
        Ok(Self {
            fock: FockBatch::new(ctx, eri, coefficients.rows())?,
            occupied: o,
            virtual_: v,
            oo,
            vv,
            exchange,
        })
    }

    /// The batched Fock builder this operator uses (and its build count).
    #[must_use]
    pub fn fock(&self) -> &FockBatch<'a> {
        &self.fock
    }
}

impl Batch for RhfBatch<'_> {
    fn apply(&self, vectors: &[Rotation]) -> Result<Vec<Rotation>> {
        let mut densities = Vec::with_capacity(vectors.len());
        for kappa in vectors {
            let [kappa] = kappa.as_slice() else {
                return Err(numeric("restricted rotation needs one block"));
            };
            densities.push(soscf::scaled(
                &soscf::response_density(&self.occupied, &self.virtual_, kappa)?,
                2.0,
            ));
        }
        let g = self.fock.g(&densities, self.exchange)?;
        vectors
            .iter()
            .zip(&g)
            .map(|(kappa, g)| {
                let kappa = &kappa[0];
                let coupling = self
                    .virtual_
                    .transpose()
                    .matmul(g)?
                    .matmul(&self.occupied)?;
                let total = self
                    .vv
                    .matmul(kappa)?
                    .axpy(-1.0, &kappa.matmul(&self.oo)?)?
                    .axpy(1.0, &coupling)?;
                Ok(vec![soscf::scaled(&total, 4.0)])
            })
            .collect()
    }

    fn diagonal(&self) -> Rotation {
        let mut d = Matrix::zeros(self.vv.rows(), self.oo.rows());
        for a in 0..self.vv.rows() {
            for i in 0..self.oo.rows() {
                d.set(a, i, 4.0 * (self.vv.get(a, a) - self.oo.get(i, i)));
            }
        }
        vec![d]
    }
}

/// Solver cost and diagnostics of one block Hessian.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Expansion rounds of the block solve.
    pub rounds: usize,
    /// Operator products inside the solve (one Fock-response build each).
    pub products: usize,
    /// All Fock-response builds: right-hand sides, solve and finishing.
    pub fock_builds: usize,
    /// Largest relative residual after each round.
    pub history: Vec<f64>,
    /// Whether the frequency rule stopped the solve before the residual target.
    pub stopped_early: bool,
    /// Predicted largest `|δω|` (cm⁻¹) at the last frequency check, if any:
    /// the first-order estimate plus the image of the second-order remainder
    /// ([`frequency_figure`]); infinite when no positive eigenvalue was
    /// available to bound the remainder.
    pub predicted_frequency_error_cm: Option<f64>,
    /// Largest `|H_full − H_linear|` between the final assembly and the affine
    /// response formula the stopping rule uses (Ha/Bohr²). Rounding-sized when
    /// the residual error estimate's derivation holds.
    pub linear_consistency: f64,
    /// Wall time of the response solve alone (seconds), excluding integrals.
    pub solve_seconds: f64,
}

/// Residual-derived Hessian error, in Ha/Bohr².
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseError {
    /// First-order estimate of computed minus exact, symmetric
    /// ([`first_order_error`]). Already subtracted from the matrix when
    /// [`Self::corrected`] is true.
    pub first_order: Matrix<f64>,
    /// Elementwise bound `‖r_A‖‖r_B‖/λ_min` on what the first-order estimate
    /// misses (and on the whole error of a corrected Hessian), when a lowest
    /// orbital-Hessian eigenvalue was supplied.
    pub remainder: Option<Matrix<f64>>,
    /// The supplied lowest eigenvalue behind [`Self::remainder`].
    pub lowest_eigenvalue: Option<f64>,
    /// Smallest Ritz value of the block subspace: an upper bound on the true
    /// lowest eigenvalue, so only an estimate for the remainder.
    pub ritz_lowest: f64,
    /// Absolute residual norms per coordinate, in the solver's scaling.
    pub residual_norms: Vec<f64>,
    /// Whether the first-order estimate was subtracted from the Hessian.
    pub corrected: bool,
}

/// `H(κ) = sym[H(0) − b_Aᵀκ_B + ½ s^A_voᵀ(b_B − r_B)]`, the affine relaxed
/// Hessian of [`crate::cphf::directional::molecular::hessian::block`], using
/// `A κ_B = b_B − r_B`. `base` is the assembled Hessian at zero orbital
/// rotation (metric transport only), unsymmetrised, row `A` column `B`.
///
/// # Errors
/// Propagates shape mismatches.
pub fn affine_hessian(
    base: &Matrix<f64>,
    rhs: &[Rotation],
    metric_vo: &[Rotation],
    solutions: &[Rotation],
    residuals: &[Rotation],
) -> Result<Matrix<f64>> {
    let count = rhs.len();
    let mut raw = Matrix::square(count);
    for b in 0..count {
        let image = soscf::axpy(&rhs[b], -1., &residuals[b])?;
        for a in 0..count {
            raw.set(
                a,
                b,
                base.get(a, b) - soscf::dot(&rhs[a], &solutions[b])
                    + 0.5 * soscf::dot(&metric_vo[a], &image),
            );
        }
    }
    let mut symmetric = Matrix::square(count);
    for a in 0..count {
        for b in 0..count {
            symmetric.set(a, b, 0.5 * (raw.get(a, b) + raw.get(b, a)));
        }
    }
    Ok(symmetric)
}

/// Largest elementwise `|a − b|` of two same-shaped matrices.
#[must_use]
pub fn max_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

/// First-order Hessian error `δH_AB ≈ (κ_A − s^A_vo/2)·r_B`, symmetrised.
///
/// `solutions[A]` is the approximate response `κ_A`, `residuals[B]` the
/// solver residual `b_B − A κ_B` (both in the solver's own scaling), and
/// `metric[A]` the virtual–occupied block of `Cᵀ S_A C` per spin channel. The
/// returned matrix estimates *computed minus exact* for a Hessian assembled
/// with the relaxed density and energy-weighted density derivatives, as all
/// native molecular HF/KS Hessians here are; the derivation is in the
/// [`crate::cphf::directional::molecular::hessian::block`] documentation. Its
/// own error is second order, `|r_Aᵀ A⁻¹ r_B| ≤ ‖r_A‖‖r_B‖/λ_min`.
///
/// # Errors
/// Refuses mismatched lengths.
pub fn first_order_error(
    solutions: &[Rotation],
    residuals: &[Rotation],
    metric: &[Rotation],
) -> Result<Matrix<f64>> {
    let count = solutions.len();
    if residuals.len() != count || metric.len() != count {
        return Err(invalid("error estimate inputs differ in length"));
    }
    let mut raw = Matrix::zeros(count, count);
    for (a, (solution, metric)) in solutions.iter().zip(metric).enumerate() {
        let weight = soscf::axpy(solution, -0.5, metric)?;
        for (b, residual) in residuals.iter().enumerate() {
            raw.set(a, b, soscf::dot(&weight, residual));
        }
    }
    let mut symmetric = Matrix::zeros(count, count);
    for a in 0..count {
        for b in 0..count {
            symmetric.set(a, b, 0.5 * (raw.get(a, b) + raw.get(b, a)));
        }
    }
    Ok(symmetric)
}

/// Second-order remainder bound `‖r_A‖‖r_B‖/λ_min` of [`first_order_error`].
///
/// # Errors
/// Refuses a nonpositive or nonfinite eigenvalue.
pub fn remainder_bound(residuals: &[Rotation], lowest_eigenvalue: f64) -> Result<Matrix<f64>> {
    if !(lowest_eigenvalue.is_finite() && lowest_eigenvalue > 0.0) {
        return Err(invalid(
            "the remainder bound needs a positive lowest eigenvalue",
        ));
    }
    let norms: Vec<f64> = residuals.iter().map(soscf::norm).collect();
    let mut bound = Matrix::zeros(norms.len(), norms.len());
    for (a, na) in norms.iter().enumerate() {
        for (b, nb) in norms.iter().enumerate() {
            bound.set(a, b, na * nb / lowest_eigenvalue);
        }
    }
    Ok(bound)
}

/// Largest absolute Cartesian translation row sum of a nuclear Hessian.
///
/// # Errors
/// Refuses a nonfinite sum.
pub fn translation_residual(matrix: &Matrix<f64>, atoms: usize) -> Result<f64> {
    let mut largest = 0.0_f64;
    for row in 0..matrix.rows() {
        for axis in 0..3 {
            let terms: Vec<f64> = (0..atoms)
                .map(|atom| matrix.get(row, 3 * atom + axis))
                .collect();
            let residual = qemicore_tensor::reduce::sum(&terms).abs();
            if !residual.is_finite() {
                return Err(numeric("nonfinite Hessian translation sum"));
            }
            largest = largest.max(residual);
        }
    }
    Ok(largest)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cphf.block".into(),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "cphf.block".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
