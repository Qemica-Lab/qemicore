//! The RPA polarisability and the screened interaction in the auxiliary
//! basis, at an imaginary frequency.
//!
//! With `L^P_ia = B^P_ia` over the occupied–virtual pairs of the reference
//! and `Δ_ia = ε_a − ε_i > 0`, the independent-particle response of a closed
//! shell in the symmetrically fitted auxiliary basis is
//!
//! ```text
//! Π_PQ(iν) = −Σ_ia L^P_ia L^Q_ia · 4Δ_ia / (ν² + Δ_ia²)
//! ```
//!
//! (two spins, and the resonant and antiresonant halves; Ren et al. 2012,
//! eq. 58). It is real, symmetric and negative semidefinite at every `ν`, so
//! `1 − Π` is symmetric positive definite with every eigenvalue at least one
//! and is inverted here by a Cholesky factorisation that cannot meet a
//! singular pivot. The screened interaction is `W = v^{1/2}(1 − Π)^{-1}v^{1/2}`
//! in the fitted representation, and its correlation part
//! `W_c = v^{1/2}[(1 − Π)^{-1} − 1]v^{1/2}`; the self-energy reads the
//! bracketed matrices and contracts them with `B^P_nm` on both sides.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use super::mo::{MoTensor, admit};

/// `Π(iν)` as a row-major `naux × naux` array from the occupied–virtual
/// block `ov` (`naux × pairs`, row-major) and the pair gaps.
///
/// # Errors
/// Memory and cancellation errors.
pub(crate) fn polarisability(
    ctx: &Ctx,
    ov: &[f64],
    naux: usize,
    gaps: &[f64],
    nu: f64,
) -> Result<Vec<f64>> {
    let pairs = gaps.len();
    let weights: Vec<f64> = gaps.iter().map(|&d| -4.0 * d / (nu * nu + d * d)).collect();
    admit(ctx, 2 * naux * naux.max(pairs))?;
    let mut pi = vec![0.0; naux * naux];
    pi.par_chunks_mut(naux)
        .enumerate()
        .try_for_each(|(p, row)| -> Result<()> {
            ctx.check_cancelled()?;
            let lp = &ov[p * pairs..(p + 1) * pairs];
            let scaled: Vec<f64> = lp.iter().zip(&weights).map(|(l, w)| l * w).collect();
            for (q, out) in row.iter_mut().enumerate() {
                let lq = &ov[q * pairs..(q + 1) * pairs];
                *out = scaled.iter().zip(lq).map(|(a, b)| a * b).sum();
            }
            Ok(())
        })?;
    Ok(pi)
}

/// Lower Cholesky factor of a symmetric positive definite row-major `n × n`
/// array, in place below the diagonal (the upper triangle is zeroed).
///
/// # Errors
/// [`QError::Numeric`] at a pivot that is not positive and finite.
pub(crate) fn cholesky(n: usize, a: &mut [f64], operation: &str) -> Result<()> {
    for j in 0..n {
        let mut diagonal = a[j * n + j];
        for k in 0..j {
            diagonal -= a[j * n + k] * a[j * n + k];
        }
        if !(diagonal.is_finite() && diagonal > 0.0) {
            return Err(QError::Numeric {
                operation: operation.into(),
                message: format!(
                    "pivot {j} of a matrix that must be positive definite is {diagonal:.3e}"
                ),
            });
        }
        let root = diagonal.sqrt();
        a[j * n + j] = root;
        for i in j + 1..n {
            let mut value = a[i * n + j];
            for k in 0..j {
                value -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = value / root;
        }
        for k in j + 1..n {
            a[j * n + k] = 0.0;
        }
    }
    Ok(())
}

/// The inverse of a symmetric positive definite row-major `n × n` array,
/// through its Cholesky factor.
///
/// # Errors
/// As [`cholesky`].
pub(crate) fn spd_inverse(n: usize, mut a: Vec<f64>, operation: &str) -> Result<Vec<f64>> {
    cholesky(n, &mut a, operation)?;
    // L⁻¹ by forward substitution, column by column.
    let mut inv_l = vec![0.0; n * n];
    for col in 0..n {
        for i in col..n {
            let mut value = if i == col { 1.0 } else { 0.0 };
            for k in col..i {
                value -= a[i * n + k] * inv_l[k * n + col];
            }
            inv_l[i * n + col] = value / a[i * n + i];
        }
    }
    // A⁻¹ = L⁻ᵀ L⁻¹.
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in i..n {
                sum += inv_l[k * n + i] * inv_l[k * n + j];
            }
            out[i * n + j] = sum;
            out[j * n + i] = sum;
        }
    }
    Ok(out)
}

/// `(1 − Π(iν))⁻¹`, row-major `naux × naux`.
///
/// # Errors
/// As [`polarisability`]; a non-positive pivot (impossible for a reference
/// with positive gaps, short of rounding) is [`QError::Numeric`].
pub(crate) fn screened(
    ctx: &Ctx,
    ov: &[f64],
    naux: usize,
    gaps: &[f64],
    nu: f64,
) -> Result<Vec<f64>> {
    let mut m = polarisability(ctx, ov, naux, gaps, nu)?;
    for (k, value) in m.iter_mut().enumerate() {
        let identity = if k / naux == k % naux { 1.0 } else { 0.0 };
        *value = identity - *value;
    }
    spd_inverse(naux, m, "gw screening (1 - Pi)")
}

/// The occupied–virtual gaps `ε_a − ε_i` of the pairs `i ∈ [first,
/// occupied)`, `a ∈ [occupied, nmo)`, in the pair order of
/// [`MoTensor::occupied_virtual`].
///
/// # Errors
/// [`QError::InvalidInput`] for a gap that is not positive and finite: the
/// reference is not a closed-shell ground state with a gap, and the
/// polarisability of this module does not describe it.
pub(crate) fn gaps(energies: &[f64], first: usize, occupied: usize) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity((occupied - first) * (energies.len() - occupied));
    for i in first..occupied {
        for a in occupied..energies.len() {
            let gap = energies[a] - energies[i];
            if !(gap.is_finite() && gap > 0.0) {
                return Err(QError::InvalidInput {
                    field: "gw.reference.orbital_energies".into(),
                    message: format!(
                        "orbital {a} lies at or below occupied orbital {i} (gap {gap:.3e} Ha); \
                         the reference is not a gapped closed-shell ground state"
                    ),
                });
            }
            out.push(gap);
        }
    }
    Ok(out)
}

/// The statically screened interaction `(1 − Π(0))⁻¹` of the reference in
/// the auxiliary basis, with the polarisability over the orbitals from
/// `first` up: what the Bethe–Salpeter kernel of [`crate::bse`] is built
/// from, exposed so a caller can inspect it.
///
/// # Errors
/// [`QError::InvalidInput`] for a pair gap that is not positive;
/// [`QError::Numeric`] for a non-positive pivot of `1 − Π`; memory and
/// cancellation errors.
pub fn static_screening(
    ctx: &Ctx,
    mo: &MoTensor,
    energies: &[f64],
    first: usize,
    occupied: usize,
) -> Result<Matrix<f64>> {
    let gaps = gaps(energies, first, occupied)?;
    let ov = mo.occupied_virtual(first, occupied);
    let w = screened(ctx, &ov, mo.naux, &gaps, 0.0)?;
    // Symmetric, so row-major and column-major coincide.
    Matrix::from_col_major(mo.naux, mo.naux, w)
}
