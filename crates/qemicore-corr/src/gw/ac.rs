//! The G₀W₀ self-energy on the imaginary axis and its analytic continuation
//! to the real axis by a Padé approximant.
//!
//! # The imaginary-axis self-energy
//!
//! On the imaginary axis both `G₀` and `W` are smooth, so the frequency
//! convolution is an ordinary quadrature. With `z = ε_F + iω` measured from
//! the Fermi level `ε_F` (midway between HOMO and LUMO) and the symmetry
//! `W(iν) = W(−iν)` folding the integral onto `ν ≥ 0`,
//!
//! ```text
//! Σ^c_nn(z) = −(1/π) ∫₀^∞ dν Σ_m  W^c_nm(iν) · (z − ε_m) / ((z − ε_m)² + ν²)
//! W^c_nm(iν) = Σ_PQ B^P_nm [(1 − Π(iν))⁻¹ − 1]_PQ B^Q_nm
//! ```
//!
//! with `Π` of [`super::screening`] (Ren et al. 2012; Zhu and Chan 2021, as
//! PySCF's `gw_ac.py` implements them). The integral runs on Gauss–Legendre
//! nodes `t ∈ (−1, 1)` mapped by `ν = x₀(1 + t)/(1 − t)`, weight
//! `w · 2x₀/(1 − t)²`, and `Σ` is evaluated at `ω = 0` and at the same nodes.
//! Cost per node: `O(N_aux² · ov)` for `Π`, `O(N_aux³)` for the inverse and
//! `O(N_aux² · nmo)` per requested orbital — fourth power overall, against the
//! sixth of [`super::exact`].
//!
//! # The continuation
//!
//! A Padé approximant in Thiele's continued-fraction form interpolates the
//! imaginary-axis values at a subset of the points (Vidberg and Serene 1977):
//!
//! ```text
//! C(z) = a₀ / (1 + a₁(z − z₀) / (1 + a₂(z − z₁) / (1 + … a_{N−1}(z − z_{N−2}))))
//! ```
//!
//! with the coefficients from the reciprocal-difference recursion
//! `g₀(z_k) = f(z_k)`, `g_i(z_k) = (g_{i−1}(z_{i−1}) − g_{i−1}(z_k)) /
//! ((z_k − z_{i−1}) g_{i−1}(z_k))`, `a_i = g_i(z_i)`. It is evaluated on the
//! real axis, where `Re C(ω)` is the self-energy of the quasiparticle
//! equation; its derivative is carried through the same continued fraction.
//!
//! The subset is the one PySCF 2.13 chooses (`gw/utils/ac_grid.py`,
//! `_get_ac_idx`): among the evaluation points below `fit_cutoff`, `N` indices
//! from the second point on with steps falling linearly to `step_ratio` of
//! the first. Unlike that implementation, the evaluation here is the standard
//! continued fraction, which interpolates every fitted point;
//! `pade_thiele_ndarray` repeats the last level once more, so the two differ
//! by a little at real frequencies (the card records how much).
//!
//! # What the continuation costs in accuracy
//!
//! Nothing guarantees a Padé approximant is close to `Σ` on the real axis:
//! it is an extrapolation off the data, good for valence states near `ε_F`
//! and poor for core states far from it, where `Σ` has dense poles. The
//! module therefore refits with two fewer points and reports the change of
//! the quasiparticle energy as the frequency-integration term of the budget —
//! an internal estimate, not a bound.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::complex::Complex;
use qemicore_tensor::quadrature::gauss_legendre;

use super::Continuation;
use super::mo::MoTensor;
use super::screening;

/// `a / b` for complex scalars.
fn div(a: Complex, b: Complex) -> Complex {
    let d = b.norm_sqr();
    let n = a * b.conj();
    Complex::new(n.re / d, n.im / d)
}

/// Imaginary frequencies and weights on `[0, ∞)`, ascending.
#[must_use]
pub fn grid(points: usize, scale: f64) -> (Vec<f64>, Vec<f64>) {
    let (t, w) = gauss_legendre(points);
    let nodes = t.iter().map(|t| scale * (1.0 + t) / (1.0 - t)).collect();
    let weights = t
        .iter()
        .zip(&w)
        .map(|(t, w)| w * 2.0 * scale / ((1.0 - t) * (1.0 - t)))
        .collect();
    (nodes, weights)
}

/// The indices of the points fitted, PySCF's rule: `count` points from
/// index one, steps falling linearly from one to `ratio` (relative), scaled
/// to span `available` points and rounded.
///
/// # Errors
/// [`QError::InvalidInput`] if fewer than `count + 1` points are available
/// or the rule produces a repeated or out-of-range index.
pub fn selection(available: usize, count: usize, ratio: f64) -> Result<Vec<usize>> {
    if available <= count {
        return Err(QError::InvalidInput {
            field: "gw.frequency.pade_points".into(),
            message: format!(
                "{count} Padé points requested from {available} imaginary frequencies below \
                 the fit cutoff"
            ),
        });
    }
    let steps: Vec<f64> = (0..count)
        .map(|k| {
            if count == 1 {
                1.0
            } else {
                1.0 + (ratio - 1.0) * k as f64 / (count - 1) as f64
            }
        })
        .collect();
    let total: f64 = steps.iter().sum();
    let mut running = 0.0;
    let cumulative: Vec<f64> = steps
        .iter()
        .map(|s| {
            running += s / total * available as f64;
            running
        })
        .collect();
    let shift = 1.0 - cumulative[0];
    let mut out = Vec::with_capacity(count);
    for c in cumulative {
        let index = (c + shift).round();
        if !(index >= 0.0 && index < available as f64) {
            return Err(QError::InvalidInput {
                field: "gw.frequency".into(),
                message: format!("the Padé point rule gives index {index} of {available}"),
            });
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a rounded value checked to lie in [0, available) just above"
        )]
        let index = index as usize;
        if out.last().is_some_and(|&last| last >= index) {
            return Err(QError::InvalidInput {
                field: "gw.frequency.step_ratio".into(),
                message: format!(
                    "the Padé point rule repeats index {index}: too many points for the grid"
                ),
            });
        }
        out.push(index);
    }
    Ok(out)
}

/// A Padé approximant in Thiele form.
#[derive(Debug, Clone)]
pub struct Pade {
    /// Interpolation points `z_k`.
    pub points: Vec<Complex>,
    /// Coefficients `a_k`.
    pub coefficients: Vec<Complex>,
}

impl Pade {
    /// Fit `values` at `points` by reciprocal differences.
    ///
    /// # Errors
    /// [`QError::Numeric`] if a reciprocal difference divides by zero or
    /// comes out non-finite (two equal values where the recursion needs them
    /// distinct): the data do not determine an approximant of this order.
    pub fn fit(points: &[Complex], values: &[Complex]) -> Result<Self> {
        let n = points.len();
        let mut g = values.to_vec();
        for i in 1..n {
            let previous = g[i - 1];
            for k in i..n {
                let denominator = (points[k] - points[i - 1]) * g[k];
                if denominator.norm_sqr() == 0.0 {
                    return Err(QError::Numeric {
                        operation: "gw pade".into(),
                        message: format!("reciprocal difference {i} at point {k} divides by zero"),
                    });
                }
                g[k] = div(previous - g[k], denominator);
            }
        }
        if g.iter().any(|c| !(c.re.is_finite() && c.im.is_finite())) {
            return Err(QError::Numeric {
                operation: "gw pade".into(),
                message: "a Thiele coefficient is not finite".into(),
            });
        }
        Ok(Self {
            points: points.to_vec(),
            coefficients: g,
        })
    }

    /// `C(z)` and `dC/dz`.
    #[must_use]
    pub fn evaluate(&self, z: Complex) -> (Complex, Complex) {
        let n = self.coefficients.len();
        if n == 1 {
            return (self.coefficients[0], Complex::ZERO);
        }
        // Tail first: X = a_{n−1}(z − z_{n−2}), then X ← a_k(z − z_{k−1})/(1 + X).
        let mut x = self.coefficients[n - 1] * (z - self.points[n - 2]);
        let mut dx = self.coefficients[n - 1];
        for k in (1..n - 1).rev() {
            let a = self.coefficients[k];
            let one_plus = Complex::ONE + x;
            let numerator = a * (z - self.points[k - 1]);
            let value = div(numerator, one_plus);
            // d/dz [a(z − z_{k−1}) / (1 + X)] = a/(1+X) − a(z − z_{k−1}) X' / (1+X)²
            let slope = div(a, one_plus) - div(numerator * dx, one_plus * one_plus);
            x = value;
            dx = slope;
        }
        let one_plus = Complex::ONE + x;
        let a0 = self.coefficients[0];
        let value = div(a0, one_plus);
        let slope = -div(a0 * dx, one_plus * one_plus);
        (value, slope)
    }
}

/// `Σ^c_nn` on the imaginary axis for the requested orbitals, at
/// `ε_F + iω` for every `ω` in `evaluation`.
///
/// Returned as one vector per orbital, in the order of `orbitals`.
///
/// # Errors
/// [`QError::InvalidInput`] for a pair gap that is not positive;
/// [`QError::Numeric`] for a non-positive pivot of `1 − Π`; memory and
/// cancellation errors.
#[allow(clippy::too_many_arguments)]
pub fn imaginary_axis(
    ctx: &Ctx,
    mo: &MoTensor,
    energies: &[f64],
    first: usize,
    occupied: usize,
    orbitals: &[usize],
    fermi: f64,
    evaluation: &[f64],
    settings: &Continuation,
) -> Result<Vec<Vec<Complex>>> {
    let naux = mo.naux;
    let gaps = screening::gaps(energies, first, occupied)?;
    let ov = mo.occupied_virtual(first, occupied);
    let (nodes, weights) = grid(settings.quadrature, settings.scale);
    let width = mo.nmo - first;
    let rows: Vec<Vec<f64>> = orbitals.iter().map(|&n| mo.row(n, first)).collect();
    let mut sigma = vec![vec![Complex::ZERO; evaluation.len()]; orbitals.len()];
    for (nu, weight) in nodes.iter().zip(&weights) {
        ctx.check_cancelled()?;
        let mut wc = screening::screened(ctx, &ov, naux, &gaps, *nu)?;
        for p in 0..naux {
            wc[p * naux + p] -= 1.0;
        }
        for (row, out) in rows.iter().zip(sigma.iter_mut()) {
            // W^c_nm = Σ_PQ B^P_nm Wc_PQ B^Q_nm, all m at once.
            let mut screened = vec![0.0; width];
            for p in 0..naux {
                let bp = &row[p * width..(p + 1) * width];
                let mut q_row = vec![0.0; width];
                for q in 0..naux {
                    let w = wc[p * naux + q];
                    if w != 0.0 {
                        for (acc, b) in q_row.iter_mut().zip(&row[q * width..(q + 1) * width]) {
                            *acc += w * b;
                        }
                    }
                }
                for ((acc, a), b) in screened.iter_mut().zip(bp).zip(&q_row) {
                    *acc += a * b;
                }
            }
            for (slot, omega) in out.iter_mut().zip(evaluation) {
                let mut sum = Complex::ZERO;
                for (k, w) in screened.iter().enumerate() {
                    let shifted = Complex::new(fermi - energies[first + k], *omega);
                    let denominator = shifted * shifted + Complex::real(nu * nu);
                    sum += div(shifted, denominator).scale(*w);
                }
                *slot += sum.scale(-weight / std::f64::consts::PI);
            }
        }
    }
    Ok(sigma)
}
