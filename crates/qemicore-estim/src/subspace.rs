//! The generalised Hermitian eigenproblem of a subspace method, with the
//! regularisation and its effect written out.
//!
//! # The problem
//!
//! A subspace method measures `H_jk = ⟨φ_j|H|φ_k⟩` and `S_jk = ⟨φ_j|φ_k⟩`
//! for vectors that are not orthogonal and solves `H c = E S c`. The overlap
//! matrix is typically close to singular — Krylov vectors are nearly
//! dependent by construction, and an excitation manifold on a correlated
//! reference holds redundant operators — and with measured matrices its
//! small eigenvalues are noise.
//!
//! # Canonical orthogonalisation with an explicit threshold
//!
//! `S = V Λ V†`. The eigenvalues `λ_i > threshold · λ_max` are kept, and
//! with `X = V_kept Λ_kept^{-1/2}` the problem becomes the ordinary one
//! `X†HX y = E y`, `c = X y`. This is the thresholding analysed by Epperly,
//! Lin and Nakatsukasa (2022); nothing of their error theorem is asserted
//! here beyond what is derived below.
//!
//! Nothing about the cut is hidden. [`Solved`] lists every eigenvalue of
//! `S`, those dropped, the condition numbers before and after, and a
//! **ladder**: the lowest Ritz value for *every* truncation rank, so the
//! dependence of the answer on the threshold is data and not a remark. With
//! exact matrices each kept direction can only lower the Ritz value
//! (Cauchy interlacing: rank `r` is a principal block of rank `r + 1`), so
//! the ladder descends; with noisy matrices it falls through the true energy
//! once the kept eigenvalues reach the noise, which is what the threshold is
//! for. `regularisation_shift` is the energy at the chosen rank minus the
//! energy with every positive eigenvalue kept.
//!
//! # First-order sensitivity
//!
//! For a simple eigenpair normalised `c†Sc = 1`, a perturbation of the
//! matrices moves the eigenvalue by `δE = c†(δH − E δS)c` to first order.
//! If the elements carry standard deviations `σ^H_jk`, `σ^S_jk` then by
//! Minkowski's inequality, whatever their correlations,
//!
//! ```text
//! sd(δE) ≤ Σ_jk |c_j| |c_k| (σ^H_jk + |E| σ^S_jk)
//! ```
//!
//! which [`Solved::first_order_error`] evaluates. Since `‖c‖² ≤ 1/λ_min,kept`
//! the bound grows as the threshold falls — the trade the ladder shows. It
//! is first order in the noise and ignores the change of the kept subspace:
//! an estimate, and labelled so by the solvers that report it.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;

/// Largest subspace solved: the ladder costs one eigenproblem per rank.
pub const MAX_DIMENSION: usize = 64;

/// Default relative threshold on the eigenvalues of the overlap matrix,
/// suited to matrices exact to rounding. Measured matrices need one near
/// their noise level, which the caller knows and this module does not.
pub const DEFAULT_THRESHOLD: f64 = 1e-10;

/// Largest relative deviation from Hermiticity accepted as rounding.
pub const HERMITICITY_TOLERANCE: f64 = 1e-9;

/// The lowest Ritz value at one truncation rank.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rung {
    /// Number of overlap eigenvalues kept, largest first.
    pub kept: usize,
    /// The smallest of them.
    pub smallest_kept: f64,
    /// The lowest eigenvalue of the projected problem.
    pub energy: f64,
}

/// The solution of one thresholded generalised eigenproblem.
#[derive(Debug, Clone, PartialEq)]
pub struct Solved {
    /// Ritz values at the chosen threshold, ascending; `kept` of them.
    pub energies: Vec<f64>,
    /// Coefficient vectors in the measured basis, one per column, normalised
    /// `c†Sc = 1`.
    pub vectors: Matrix<Complex>,
    /// Every eigenvalue of the overlap matrix, ascending.
    pub overlap_eigenvalues: Vec<f64>,
    /// Number of eigenvalues kept.
    pub kept: usize,
    /// The eigenvalues discarded, ascending.
    pub dropped: Vec<f64>,
    /// The absolute cut: the relative threshold times the largest eigenvalue.
    pub cut: f64,
    /// `λ_max/λ_min` of the whole overlap matrix; infinite when `λ_min ≤ 0`.
    pub condition: f64,
    /// `λ_max/λ_min` over the kept eigenvalues.
    pub kept_condition: f64,
    /// The lowest Ritz value at every rank from one to the number of
    /// positive overlap eigenvalues.
    pub ladder: Vec<Rung>,
    /// Lowest energy at the chosen rank minus the lowest energy with every
    /// positive eigenvalue kept: what the threshold did to the answer.
    pub regularisation_shift: f64,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "subspace".into(),
        message,
    }
}

/// The exactly Hermitian part of `m`, refused when `m` is further from it
/// than [`HERMITICITY_TOLERANCE`] of its largest entry.
fn hermitian_part(name: &str, m: &Matrix<Complex>) -> Result<Matrix<Complex>> {
    let n = m.rows();
    let scale = m.as_slice().iter().fold(0.0f64, |s, z| s.max(z.abs()));
    if !scale.is_finite() {
        return Err(invalid(format!("the {name} matrix is not finite")));
    }
    let mut out = Matrix::zeros(n, n);
    for j in 0..n {
        for i in 0..=j {
            let (a, b) = (m.get(i, j), m.get(j, i).conj());
            if (a - b).abs() > HERMITICITY_TOLERANCE * scale {
                return Err(invalid(format!(
                    "the {name} matrix is not Hermitian: elements ({i},{j}) and ({j},{i}) \
                     differ by {:e}",
                    (a - b).abs()
                )));
            }
            let mean = (a + b).scale(0.5);
            if i == j {
                out.set(i, i, Complex::real(mean.re));
            } else {
                out.set(i, j, mean);
                out.set(j, i, mean.conj());
            }
        }
    }
    Ok(out)
}

/// The leading `rank × rank` block of `g`.
fn leading(g: &Matrix<Complex>, rank: usize) -> Matrix<Complex> {
    let mut block = Matrix::zeros(rank, rank);
    for j in 0..rank {
        for i in 0..rank {
            block.set(i, j, g.get(i, j));
        }
    }
    block
}

/// Solve `H c = E S c` keeping the overlap eigenvalues above
/// `relative_threshold · λ_max`.
///
/// # Errors
/// [`QError::InvalidInput`] for matrices that are not square, of one size,
/// finite and Hermitian to [`HERMITICITY_TOLERANCE`], or a threshold outside
/// `[0, 1)`; [`QError::Unsupported`] above [`MAX_DIMENSION`];
/// [`QError::Numeric`] when no eigenvalue of the overlap matrix survives the
/// threshold — the subspace is then empty, and no energy is returned;
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn solve(
    ctx: &Ctx,
    h: &Matrix<Complex>,
    s: &Matrix<Complex>,
    relative_threshold: f64,
) -> Result<Solved> {
    let n = h.rows();
    if n == 0 || h.cols() != n || s.rows() != n || s.cols() != n {
        return Err(invalid(format!(
            "H is {}×{} and S is {}×{}; both must be square, non-empty and of one size",
            h.rows(),
            h.cols(),
            s.rows(),
            s.cols()
        )));
    }
    if n > MAX_DIMENSION {
        return Err(QError::Unsupported {
            what: format!("a subspace of dimension {n}"),
            hint: Some(format!("subspace problems stop at {MAX_DIMENSION} vectors")),
        });
    }
    if !(0.0..1.0).contains(&relative_threshold) {
        return Err(invalid(format!(
            "a relative threshold of {relative_threshold} is not in [0, 1)"
        )));
    }
    let h = hermitian_part("Hamiltonian", h)?;
    let s = hermitian_part("overlap", s)?;
    let (ascending, v) = hermitian::eigh(ctx, &s)?;
    let largest = ascending[n - 1];
    if largest.is_nan() || largest <= 0.0 {
        return Err(QError::Numeric {
            operation: "subspace::solve".into(),
            message: format!("the largest overlap eigenvalue is {largest:e}; no direction is kept"),
        });
    }
    let cut = relative_threshold * largest;
    // Descending order: index r of `order` is the (r+1)-th largest eigenvalue.
    let order: Vec<usize> = (0..n).rev().collect();
    let positive = order.iter().take_while(|&&i| ascending[i] > 0.0).count();
    let kept = order.iter().take_while(|&&i| ascending[i] > cut).count();
    if kept == 0 {
        return Err(QError::Numeric {
            operation: "subspace::solve".into(),
            message: format!("no overlap eigenvalue exceeds the cut {cut:e}"),
        });
    }
    // X = V Λ^{-1/2} over the positive eigenvalues, largest first, and
    // G = X† H X. Rank r of the ladder is the leading r × r block of G.
    let mut x = Matrix::zeros(n, positive);
    for (column, &i) in order.iter().take(positive).enumerate() {
        let scale = 1.0 / ascending[i].sqrt();
        for row in 0..n {
            x.set(row, column, v.get(row, i).scale(scale));
        }
    }
    let g = hermitian::congruence(ctx, &h, &x)?;
    let mut ladder = Vec::with_capacity(positive);
    let mut chosen = None;
    for rank in 1..=positive {
        ctx.check_cancelled()?;
        let (values, y) = hermitian::eigh(ctx, &leading(&g, rank))?;
        ladder.push(Rung {
            kept: rank,
            smallest_kept: ascending[order[rank - 1]],
            energy: values[0],
        });
        if rank == kept {
            chosen = Some((values, y));
        }
    }
    let (energies, y) = chosen.ok_or_else(|| QError::Internal {
        location: "qemicore_estim::subspace".into(),
        message: "the chosen rank is not on the ladder".into(),
    })?;
    let mut vectors = Matrix::zeros(n, kept);
    for state in 0..kept {
        for row in 0..n {
            let value = (0..kept).fold(Complex::ZERO, |acc, r| {
                acc + x.get(row, r) * y.get(r, state)
            });
            vectors.set(row, state, value);
        }
    }
    let smallest = ascending[0];
    let smallest_kept = ascending[order[kept - 1]];
    Ok(Solved {
        regularisation_shift: energies[0] - ladder[positive - 1].energy,
        energies,
        vectors,
        kept,
        dropped: ascending[..n - kept].to_vec(),
        cut,
        condition: if smallest > 0.0 {
            largest / smallest
        } else {
            f64::INFINITY
        },
        kept_condition: largest / smallest_kept,
        overlap_eigenvalues: ascending,
        ladder,
    })
}

impl Solved {
    /// `‖c‖²` of Ritz vector `state`: at most the reciprocal of the smallest
    /// kept overlap eigenvalue, and the factor by which element noise is
    /// amplified.
    ///
    /// # Panics
    /// If `state` is not below [`Self::kept`].
    #[must_use]
    pub fn coefficient_norm_squared(&self, state: usize) -> f64 {
        self.vectors
            .column(state)
            .iter()
            .fold(0.0, |acc, c| acc + c.norm_sqr())
    }

    /// The first-order bound `Σ_jk |c_j||c_k|(σ^H_jk + |E| σ^S_jk)` on the
    /// standard deviation of Ritz value `state`, from element standard
    /// deviations.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a state outside the kept ones or sigma
    /// matrices of the wrong shape.
    pub fn first_order_error(
        &self,
        state: usize,
        sigma_h: &Matrix<f64>,
        sigma_s: &Matrix<f64>,
    ) -> Result<f64> {
        let n = self.vectors.rows();
        let square = |m: &Matrix<f64>| m.rows() == n && m.cols() == n;
        if state >= self.kept || !square(sigma_h) || !square(sigma_s) {
            return Err(invalid(format!(
                "state {state} of {} with sigma matrices {}×{} and {}×{} for dimension {n}",
                self.kept,
                sigma_h.rows(),
                sigma_h.cols(),
                sigma_s.rows(),
                sigma_s.cols()
            )));
        }
        let c = self.vectors.column(state);
        let energy = self.energies[state].abs();
        let mut total = 0.0;
        for j in 0..n {
            for k in 0..n {
                total +=
                    c[j].abs() * c[k].abs() * energy.mul_add(sigma_s.get(j, k), sigma_h.get(j, k));
            }
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(n: usize, entries: &[f64]) -> Matrix<Complex> {
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                m.set(i, j, Complex::real(entries[i * n + j]));
            }
        }
        m
    }

    /// Two vectors at angle θ in a plane where `H = diag(−1, 1)`:
    /// `φ₀ = e₀`, `φ₁ = cos θ e₀ + sin θ e₁`. The pencil has eigenvalues
    /// ±1 whatever θ, and `S` has eigenvalues `1 ± cos θ`.
    #[test]
    fn a_two_vector_pencil_and_its_threshold() {
        let ctx = Ctx::new();
        let (sin, cos) = 0.3f64.sin_cos();
        let s = matrix(2, &[1.0, cos, cos, 1.0]);
        let h = matrix(2, &[-1.0, -cos, -cos, sin.mul_add(sin, -cos * cos)]);
        let full = solve(&ctx, &h, &s, DEFAULT_THRESHOLD).unwrap();
        assert_eq!(full.kept, 2);
        assert!((full.energies[0] + 1.0).abs() < 1e-12);
        assert!((full.energies[1] - 1.0).abs() < 1e-12);
        assert!((full.overlap_eigenvalues[0] - (1.0 - cos)).abs() < 1e-12);
        assert!((full.condition - (1.0 + cos) / (1.0 - cos)).abs() < 1e-9);
        assert!(full.regularisation_shift.abs() < 1e-12);
        assert!(full.coefficient_norm_squared(0) <= 1.0 / (1.0 - cos) + 1e-9);
        // Cutting the small direction leaves the symmetric combination
        // (φ₀ + φ₁)/√(2 + 2cos θ), whose energy is −cos θ... computed directly:
        // ⟨H⟩ = (H₀₀ + 2H₀₁ + H₁₁)/(2 + 2cos θ).
        let cutoff = solve(&ctx, &h, &s, 0.5).unwrap();
        assert_eq!(cutoff.kept, 1);
        let expected = (-1.0 - 2.0 * cos + sin.mul_add(sin, -cos * cos)) / 2.0f64.mul_add(cos, 2.0);
        assert!((cutoff.energies[0] - expected).abs() < 1e-12);
        assert_eq!(cutoff.dropped.len(), 1);
        assert!((cutoff.regularisation_shift - (expected + 1.0)).abs() < 1e-12);
        assert_eq!(cutoff.ladder.len(), 2);
        assert!(cutoff.ladder[1].energy <= cutoff.ladder[0].energy);
        // First-order error: the sum of |c_j||c_k|σ with σ = 1 everywhere is
        // (Σ|c_j|)² (1 + |E|).
        let ones = Matrix::from_col_major(2, 2, vec![1.0; 4]).unwrap();
        let l1: f64 = full.vectors.column(0).iter().map(|c| c.abs()).sum();
        let bound = full.first_order_error(0, &ones, &ones).unwrap();
        assert!((bound - l1 * l1 * 2.0).abs() < 1e-9);
    }

    #[test]
    fn malformed_pencils_are_refused() {
        let ctx = Ctx::new();
        let identity = matrix(2, &[1.0, 0.0, 0.0, 1.0]);
        let skew = matrix(2, &[0.0, 1.0, -1.0, 0.0]);
        assert!(solve(&ctx, &skew, &identity, 0.0).is_err());
        assert!(solve(&ctx, &identity, &identity, 1.0).is_err());
        assert!(solve(&ctx, &identity, &matrix(1, &[1.0]), 0.0).is_err());
        let negative = matrix(2, &[-1.0, 0.0, 0.0, -2.0]);
        assert!(matches!(
            solve(&ctx, &identity, &negative, 0.0),
            Err(QError::Numeric { .. })
        ));
        let big = Matrix::zeros(MAX_DIMENSION + 1, MAX_DIMENSION + 1);
        assert!(matches!(
            solve(&ctx, &big, &big, 0.0),
            Err(QError::Unsupported { .. })
        ));
    }
}
