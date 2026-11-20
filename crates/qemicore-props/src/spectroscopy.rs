//! What the magnetic-resonance properties share: physical constants, the
//! nuclear `g`-factor table, the per-property error budget and the reduction
//! of a 3×3 tensor to the numbers spectroscopists quote.
//!
//! The three properties are [`crate::hyperfine`] (EPR hyperfine coupling),
//! [`crate::nmr`] (NMR shielding) and [`crate::gtensor`] (EPR `g`-shift,
//! partial). Each is a typed, serde-stable structure carrying a
//! [`PropertyBudget`].
//!
//! # Constants
//!
//! CODATA 2018 (NIST, `allascii_2018.txt`), the edition the rest of
//! [`qemicore_common::units`] uses; the fine-structure constant is taken from
//! there as `1 / SPEED_OF_LIGHT_AU` so that the two cannot drift apart.

pub mod isotopes;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Budget;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};

/// Magnitude of the free-electron `g`-factor, `|g_e|` (CODATA 2018:
/// `g_e = −2.002 319 304 362 56`). The sign of the electron's moment is
/// carried by the spin-Hamiltonian convention, in which `g_e` and the
/// hyperfine couplings of a positive-`g_N` nucleus are positive.
pub const G_ELECTRON: f64 = 2.002_319_304_362_56;

/// Proton-to-electron mass ratio `m_p / m_e` (CODATA 2018). The nuclear
/// magneton in atomic units is `μ_N = 1 / (2 m_p/m_e)` (`μ_B = ½`).
pub const PROTON_ELECTRON_MASS_RATIO: f64 = 1_836.152_673_43;

/// The hartree–hertz relationship `E_h / h` in MHz (CODATA 2018:
/// `6.579 683 920 502 × 10¹⁵ Hz`).
pub const HARTREE_MHZ: f64 = 6.579_683_920_502e9;

/// The fine-structure constant `α`, from [`qemicore_common::units`].
pub const FINE_STRUCTURE: f64 = 1.0 / qemicore_common::units::SPEED_OF_LIGHT_AU;

/// The nuclear magneton in atomic units, `μ_N = μ_B m_e/m_p` with `μ_B = ½`.
pub const NUCLEAR_MAGNETON_AU: f64 = 0.5 / PROTON_ELECTRON_MASS_RATIO;

/// A property's error budget, with the unit its terms are in.
///
/// [`Budget`]'s terms are documented in atomic units because every budget
/// before these was an energy's. A shielding is dimensionless and a coupling a
/// frequency, so the unit is recorded beside the budget rather than assumed:
/// these terms must never be summed with an energy budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropertyBudget {
    /// The unit of every term's `minus` and `plus`: `"ppm"`, `"MHz"` or
    /// `"ppt"` (parts per thousand of `g`).
    pub unit: String,
    /// Terms and named omissions. A budget naming an omission has no total
    /// ([`Budget::total`]), which is the honest state of every property here.
    pub budget: Budget,
}

/// A 3×3 tensor reduced to its isotropic part and the principal values of its
/// symmetric part.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Principal {
    /// `tr T / 3`.
    pub isotropic: f64,
    /// Eigenvalues of `(T + Tᵀ)/2`, ascending.
    pub values: [f64; 3],
    /// `t₃ − (t₁ + t₂)/2` over the ascending principal values: the
    /// anisotropy of a shielding (`Δσ`) in the convention that orders by
    /// value.
    pub anisotropy: f64,
    /// Largest `|T_kl − T_lk|`: zero for a symmetric tensor. Shielding and
    /// `g` tensors are not symmetric in general; the antisymmetric part does
    /// not enter the principal values and is reported, not dropped silently.
    pub antisymmetry: f64,
}

/// Reduce `tensor` (rows and columns `x y z`).
///
/// # Errors
/// [`QError::Numeric`] for a non-finite tensor; cancellation.
pub fn principal(ctx: &Ctx, tensor: &[[f64; 3]; 3]) -> Result<Principal> {
    if tensor.iter().flatten().any(|v| !v.is_finite()) {
        return Err(QError::Numeric {
            operation: "spectroscopy.principal".into(),
            message: "non-finite tensor".into(),
        });
    }
    let mut sym = Matrix::zeros(3, 3);
    let mut antisymmetry = 0.0_f64;
    for (k, row) in tensor.iter().enumerate() {
        for (l, &value) in row.iter().enumerate() {
            sym.set(k, l, 0.5 * (value + tensor[l][k]));
            antisymmetry = antisymmetry.max((value - tensor[l][k]).abs());
        }
    }
    let (values, _) = qemicore_tensor::linalg::eigh(ctx, &sym)?;
    let mut v = [values[0], values[1], values[2]];
    v.sort_by(f64::total_cmp);
    Ok(Principal {
        isotropic: (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0,
        values: v,
        anisotropy: v[2] - 0.5 * (v[0] + v[1]),
        antisymmetry,
    })
}

/// `Σ_μν A_μν B_μν`.
pub(crate) fn contract(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut acc = 0.0;
    for j in 0..a.cols() {
        for i in 0..a.rows() {
            acc += a.get(i, j) * b.get(i, j);
        }
    }
    acc
}

/// Refuse a matrix that is not `n × n` and finite.
pub(crate) fn square(field: &str, m: &Matrix<f64>, n: usize) -> Result<()> {
    if m.rows() != n || m.cols() != n {
        return Err(QError::InvalidInput {
            field: field.into(),
            message: format!("is {}x{}; the basis has {n} functions", m.rows(), m.cols()),
        });
    }
    if !m.all_finite() {
        return Err(QError::InvalidInput {
            field: field.into(),
            message: "has a non-finite element".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn principal_values_of_a_diagonal_tensor() {
        let ctx = Ctx::new();
        let p = principal(&ctx, &[[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]).unwrap();
        for (got, want) in p.values.iter().zip([1.0, 2.0, 3.0]) {
            assert!((got - want).abs() < 1e-14);
        }
        assert!((p.isotropic - 2.0).abs() < 1e-15);
        assert!((p.anisotropy - 1.5).abs() < 1e-15);
        assert!(p.antisymmetry.abs() < f64::MIN_POSITIVE);
        assert!(principal(&ctx, &[[f64::NAN; 3]; 3]).is_err());
    }

    #[test]
    fn the_nuclear_magneton_is_the_bohr_magneton_over_the_mass_ratio() {
        // μ_N / μ_B from the SI values of CODATA 2018 (J/T):
        // 5.050 783 7461e-27 / 9.274 010 0783e-24.
        let si = 5.050_783_746_1e-27 / 9.274_010_078_3e-24;
        assert!((2.0 * NUCLEAR_MAGNETON_AU / si - 1.0).abs() < 1e-9);
        // E_h/h from the hartree energy and the Planck constant.
        let hz = qemicore_common::units::JOULES_PER_HARTREE / 6.626_070_15e-34;
        assert!((HARTREE_MHZ * 1e6 / hz - 1.0).abs() < 1e-12);
    }
}
