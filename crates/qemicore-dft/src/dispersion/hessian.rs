//! The nuclear Hessian of a dispersion correction: central differences of
//! its analytic gradient.
//!
//! ```text
//! H[3a+x][·] = (g(R + h e_ax) − g(R − h e_ax)) / 2h,   H ← ½ (H + Hᵀ)
//! ```
//!
//! The analytic gradients of [`super::d3`] and [`super::d4`] are exact
//! derivatives of their energies (the tests hold them to finite differences
//! of the energy to `1e-10`), so a difference of two of them is a second
//! derivative with only the stencil's `O(h²)` truncation and the gradient's
//! round-off divided by `2h`. An analytic second derivative was not written:
//! the coordination-number and, for D4, the EEQ-charge chains make it a long
//! expression, while this costs `6N` gradient evaluations — each a few
//! `O(N²)` sums, or `O(N³)` with the three-body term — which is negligible
//! beside the electronic Hessian it is added to. The upstream libraries
//! (simple-dftd3, dftd4) offer no Hessian either.
//!
//! # The step, and the error it leaves
//!
//! [`STEP`] is `1e-4` Bohr. Truncation scales as `h²` and round-off as
//! `ε |g| / h`; at this step the measured disagreement with a Richardson
//! extrapolation of the `h` and `h/2` stencils is at most `3.6e-11`
//! Hartree/Bohr² in any element on water, the water dimer and benzene
//! (B3LYP-D3(BJ)-ATM and B3LYP-D4, `tests/dispersion_hessian.rs`, asserted
//! below `2e-10`), against largest elements of `3e-5` to `7e-4` — a relative
//! `5e-8` or better, far below what any frequency reports. The diagonal
//! agrees with second differences of the energy to `4.5e-10`, the energy
//! route's own error. The largest `|H_ij − H_ji|` before symmetrising is
//! returned as [`Hessian::asymmetry`] (at most `2.4e-11` on those systems).

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Atom;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

/// The central-difference step on the analytic gradient, Bohr.
pub const STEP: f64 = 1e-4;

/// A dispersion Hessian.
#[derive(Debug, Clone)]
pub struct Hessian {
    /// `3N × 3N`, symmetrised, Hartree per Bohr², rows and columns in atom
    /// order with `x, y, z` innermost.
    pub matrix: Matrix<f64>,
    /// The displacement used, Bohr.
    pub step: f64,
    /// Largest `|H_ij − H_ji|` before symmetrising.
    pub asymmetry: f64,
    /// Gradient evaluations taken: `6N`.
    pub gradient_evaluations: usize,
}

/// Bytes the difference holds beyond one gradient evaluation: the raw and
/// the symmetrised `3N × 3N` matrices.
#[must_use]
pub fn workspace_bytes(atoms: usize) -> u64 {
    let n = 3 * atoms as u64;
    2 * 8 * n * n
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "dispersion.hessian".into(),
        message: message.into(),
    }
}

/// The central-difference Hessian of `gradient` at `atoms`, displacing each
/// Cartesian coordinate by `±step` Bohr.
///
/// # Errors
/// [`QError::InvalidInput`] for no atoms, a step that is not positive and
/// finite, or a gradient of the wrong length; [`QError::Numeric`] for a
/// non-finite element; [`QError::MemoryExceeded`] and [`QError::Cancelled`]
/// from the context; and whatever `gradient` returns.
pub fn finite_difference<F>(
    ctx: &Ctx,
    atoms: &[Atom],
    step: f64,
    mut gradient: F,
) -> Result<Hessian>
where
    F: FnMut(&Ctx, &[Atom]) -> Result<Vec<[f64; 3]>>,
{
    ctx.check_cancelled()?;
    if atoms.is_empty() {
        return Err(invalid("no atoms"));
    }
    if !(step.is_finite() && step > 0.0) {
        return Err(invalid("the step must be positive and finite"));
    }
    let bytes = workspace_bytes(atoms.len());
    ctx.memory().check(bytes)?;
    let _memory = Reservation::new(ctx, bytes)?;
    let n = 3 * atoms.len();
    let mut displaced = atoms.to_vec();
    let mut raw = Matrix::zeros(n, n);
    let mut evaluate = |displaced: &[Atom]| -> Result<Vec<[f64; 3]>> {
        let g = gradient(ctx, displaced)?;
        if g.len() != atoms.len() {
            return Err(invalid("the gradient has the wrong number of atoms"));
        }
        Ok(g)
    };
    for coordinate in 0..n {
        ctx.check_cancelled()?;
        let (atom, axis) = (coordinate / 3, coordinate % 3);
        let shift = |atoms: &mut [Atom], by: f64| {
            let p = &mut atoms[atom].position;
            match axis {
                0 => p.x += by,
                1 => p.y += by,
                _ => p.z += by,
            }
        };
        let origin = displaced[atom].position;
        shift(&mut displaced, step);
        let forward = evaluate(&displaced)?;
        displaced[atom].position = origin;
        shift(&mut displaced, -step);
        let backward = evaluate(&displaced)?;
        displaced[atom].position = origin;
        for (b, (plus, minus)) in forward.iter().zip(&backward).enumerate() {
            for c in 0..3 {
                raw.set(coordinate, 3 * b + c, (plus[c] - minus[c]) / (2.0 * step));
            }
        }
    }
    let mut asymmetry = 0.0_f64;
    let mut matrix = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let (a, b) = (raw.get(i, j), raw.get(j, i));
            if !(a.is_finite() && b.is_finite()) {
                return Err(QError::Numeric {
                    operation: "dispersion.hessian".into(),
                    message: "non-finite second derivative".into(),
                });
            }
            asymmetry = asymmetry.max((a - b).abs());
            // `0.5 * (a + b)` is the same bits for (i, j) and (j, i): the
            // matrix is exactly symmetric.
            matrix.set(i, j, 0.5 * (a + b));
        }
    }
    ctx.check_cancelled()?;
    Ok(Hessian {
        matrix,
        step,
        asymmetry,
        gradient_evaluations: 2 * n,
    })
}

impl Hessian {
    /// `electronic + self`, element by element: the Hessian of the corrected
    /// surface. The sum of two exactly symmetric matrices is exactly
    /// symmetric.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the dimensions differ.
    pub fn add_to(&self, electronic: &Matrix<f64>) -> Result<Matrix<f64>> {
        let n = self.matrix.rows();
        if electronic.rows() != n || electronic.cols() != n {
            return Err(invalid(&format!(
                "a {}x{} electronic Hessian against the dispersion's {n}x{n}",
                electronic.rows(),
                electronic.cols()
            )));
        }
        let mut sum = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                sum.set(i, j, electronic.get(i, j) + self.matrix.get(i, j));
            }
        }
        Ok(sum)
    }
}
