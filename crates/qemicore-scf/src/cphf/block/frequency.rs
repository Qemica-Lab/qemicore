//! First-order map from a Cartesian Hessian error to harmonic-frequency errors.
//!
//! The block solver needs this map only to decide when to stop: given the
//! current approximate Hessian `H` and a symmetric error estimate `δH`, the
//! first-order change of the mass-weighted eigenvalue `λ_k = ω_k²` is
//! `δλ_k = u_kᵀ δH_mw u_k`, hence `δω_k = δλ_k/(2ω_k)`. That is textbook
//! perturbation theory, not a method of its own. The fuller uncertainty
//! propagation (to thermochemistry, with isotopes and projections chosen by the
//! job) belongs to the vibrational-analysis layer; this module keeps the one
//! number a stopping rule needs and refuses nothing it does not have to.
//!
//! Translations and rotations are projected out (Eckart, about the centre of
//! mass) before diagonalising, so they do not enter the maximum even at a
//! nonstationary geometry where the rotational block is not zero.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    units::{ELECTRON_MASSES_PER_U, WAVENUMBERS_PER_HARTREE},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, linalg};

/// One vibrational mode of the projected Hessian and its predicted error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModeError {
    /// Harmonic frequency in cm⁻¹; negative for an imaginary mode.
    pub frequency_cm: f64,
    /// First-order `δω = u_kᵀ δH_mw u_k/(2|ω_k|)`, in cm⁻¹, signed: the
    /// estimate of computed minus exact.
    pub error_cm: f64,
    /// First-order image (cm⁻¹, nonnegative) of an elementwise bound on what
    /// `δH` misses; zero when none was supplied.
    pub remainder_cm: f64,
}

/// Predicted per-mode frequency errors of `hessian` under the error `delta`.
///
/// `masses_u` are atomic masses in u (tabulated isotopes when `None`). Modes
/// are returned in ascending eigenvalue order, translations and rotations
/// removed. Near-zero modes get an unbounded error by construction (`δλ/2ω`);
/// a caller excludes them with its own floor.
///
/// # Errors
/// Refuses shape mismatches, invalid masses and nonfinite input; propagates
/// eigensolver failures and cancellation.
pub fn predicted_errors(
    ctx: &Ctx,
    mol: &Molecule,
    hessian: &Matrix<f64>,
    delta: &Matrix<f64>,
    masses_u: Option<&[f64]>,
) -> Result<Vec<ModeError>> {
    predicted_errors_with_remainder(ctx, mol, hessian, delta, None, masses_u)
}

/// [`predicted_errors`] plus the image of a rank-one remainder bound
/// `|R_AB| ≤ ρ_A ρ_B / λ` (the second-order residual term of
/// [`crate::cphf::block::remainder_bound`], `ρ` the residual norms):
/// `|u_kᵀ R_mw u_k| ≤ (Σ_A |u_kA| ρ_A/√m_A)² / λ`, mapped like the shift.
///
/// # Errors
/// As [`predicted_errors`], plus refusal of a remainder of the wrong length,
/// a negative or nonfinite norm, or a nonpositive `λ`.
pub fn predicted_errors_with_remainder(
    ctx: &Ctx,
    mol: &Molecule,
    hessian: &Matrix<f64>,
    delta: &Matrix<f64>,
    remainder: Option<(&[f64], f64)>,
    masses_u: Option<&[f64]>,
) -> Result<Vec<ModeError>> {
    let count = 3 * mol.len();
    if let Some((norms, lambda)) = remainder
        && (norms.len() != count
            || norms.iter().any(|r| !(r.is_finite() && *r >= 0.0))
            || !(lambda.is_finite() && lambda > 0.0))
    {
        return Err(invalid(
            "the remainder needs 3N nonnegative residual norms and a positive eigenvalue",
        ));
    }
    for m in [hessian, delta] {
        if m.rows() != count || m.cols() != count || !m.all_finite() {
            return Err(invalid(
                "Hessian and error must be finite 3N by 3N matrices",
            ));
        }
    }
    let masses: Vec<f64> = qemicore_mol::molecule::masses_u(mol, masses_u)?
        .into_iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect();
    let root: Vec<f64> = (0..count).map(|c| masses[c / 3].sqrt()).collect();
    let weigh = |m: &Matrix<f64>| {
        let mut out = Matrix::zeros(count, count);
        for i in 0..count {
            for j in 0..count {
                out.set(i, j, m.get(i, j) / (root[i] * root[j]));
            }
        }
        out
    };
    let complement = vibrational_complement(ctx, mol, &masses)?;
    let project = |m: &Matrix<f64>| {
        complement
            .transpose()
            .matmul(&weigh(m).matmul(&complement)?)
    };
    let hessian = project(hessian)?;
    let delta = project(delta)?;
    let (values, vectors) = linalg::eigh(ctx, &hessian)?;
    let mut modes = Vec::with_capacity(values.len());
    for (k, &lambda) in values.iter().enumerate() {
        let mut shift = 0.0;
        for i in 0..vectors.rows() {
            for j in 0..vectors.rows() {
                shift += vectors.get(i, k) * delta.get(i, j) * vectors.get(j, k);
            }
        }
        let omega = lambda.abs().sqrt();
        // The mode in Cartesian-row weights: |v_i| / √m_i with v = complement·y.
        let missed = remainder.map_or(0.0, |(norms, eigenvalue)| {
            let weighted: f64 = (0..count)
                .map(|i| {
                    let v: f64 = (0..vectors.rows())
                        .map(|c| complement.get(i, c) * vectors.get(c, k))
                        .sum();
                    v.abs() / root[i] * norms[i]
                })
                .sum();
            weighted * weighted / eigenvalue
        });
        modes.push(ModeError {
            frequency_cm: lambda.signum() * omega * WAVENUMBERS_PER_HARTREE,
            error_cm: shift / (2.0 * omega) * WAVENUMBERS_PER_HARTREE,
            remainder_cm: missed / (2.0 * omega) * WAVENUMBERS_PER_HARTREE,
        });
    }
    Ok(modes)
}

/// Largest `|δω| + remainder` over modes with `|ω|` at or above `floor_cm`.
#[must_use]
pub fn largest(modes: &[ModeError], floor_cm: f64) -> f64 {
    modes
        .iter()
        .filter(|m| m.frequency_cm.abs() >= floor_cm)
        .fold(0.0, |worst, m| worst.max(m.error_cm.abs() + m.remainder_cm))
}

/// Orthonormal basis of the mass-weighted space orthogonal to rigid motions.
fn vibrational_complement(ctx: &Ctx, mol: &Molecule, masses: &[f64]) -> Result<Matrix<f64>> {
    let count = 3 * mol.len();
    let total: f64 = masses.iter().sum();
    let mut centre = [0.0; 3];
    for (atom, m) in mol.atoms.iter().zip(masses) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            centre[k] += m * r[k] / total;
        }
    }
    let mut rigid: Vec<Vec<f64>> = Vec::with_capacity(6);
    for axis in 0..3 {
        let mut t = vec![0.0; count];
        for (a, m) in masses.iter().enumerate() {
            t[3 * a + axis] = m.sqrt();
        }
        rigid.push(t);
        let mut r = vec![0.0; count];
        for (a, (atom, m)) in mol.atoms.iter().zip(masses).enumerate() {
            let d = [
                atom.position.x - centre[0],
                atom.position.y - centre[1],
                atom.position.z - centre[2],
            ];
            // e_axis × d
            let cross = match axis {
                0 => [0.0, -d[2], d[1]],
                1 => [d[2], 0.0, -d[0]],
                _ => [-d[1], d[0], 0.0],
            };
            for k in 0..3 {
                r[3 * a + k] = m.sqrt() * cross[k];
            }
        }
        rigid.push(r);
    }
    let mut accepted: Vec<Vec<f64>> = Vec::new();
    for mut v in rigid {
        let before = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for q in &accepted {
            let c: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
            for (x, y) in v.iter_mut().zip(q) {
                *x -= c * y;
            }
        }
        let after = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if after > 1e-6 * before.max(1e-300) {
            accepted.push(v.into_iter().map(|x| x / after).collect());
        }
    }
    let mut projector = Matrix::zeros(count, count);
    for i in 0..count {
        for j in 0..count {
            let rigid: f64 = accepted.iter().map(|q| q[i] * q[j]).sum();
            projector.set(i, j, f64::from(u8::from(i == j)) - rigid);
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &projector)?;
    let keep: Vec<usize> = (0..count).filter(|&k| values[k] > 0.5).collect();
    let mut complement = Matrix::zeros(count, keep.len());
    for (c, &k) in keep.iter().enumerate() {
        for i in 0..count {
            complement.set(i, c, vectors.get(i, k));
        }
    }
    Ok(complement)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cphf.block.frequency".into(),
        message: message.into(),
    }
}
