//! Relaxed analytic RHF nuclear Hessian on the native molecular reference.
//!
//! Differentiating g_A = E_nuc,A + P:h_A + P:G_A(P)/2 - W:S_A gives
//! H_AB = L_AB|P,W + P_B:F_exp,A - W_B:S_A. Only first orbital response
//! is needed. W = 2 C_occ Fmo_oo C_occ^T is differentiated in the transported
//! orbital gauge, including the complete occupied Fock block, not canonical
//! orbital-energy derivatives. This avoids occupied degeneracy denominators.

use super::{Reference, invalid};
use qemicore_common::Result;
use qemicore_tensor::{dense::Matrix, reduce::sum, workspace::Reservation};

/// Retained Cartesian Hessian, gradient and per-direction diagnostics (N<=32).
pub const OUTPUT_BYTES: u64 = 1 << 20;
/// Compact first responses and matrix scratch for at most 96 directions/32 AOs.
pub const WORKSPACE_BYTES: u64 = 8 << 20;

/// An analytic energy Hessian, not a vibrational or stability classification.
#[derive(Debug)]
pub struct Hessian<'a> {
    /// Symmetric Cartesian matrix, atom-major x/y/z, in Ha/Bohr².
    pub matrix: Matrix<f64>,
    /// Gradient at the same unscreened reference, in Ha/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Largest |H_AB-H_BA| before averaging; a diagnostic, not an error bound.
    pub asymmetry: f64,
    /// Largest absolute Cartesian translation row sum after averaging.
    pub translational_residual: f64,
    /// CPHF iterations in atom-major Cartesian order (one solve per coordinate).
    pub iterations: Vec<usize>,
    /// Corresponding CPHF residual norms; not a global stability certificate.
    pub residuals: Vec<f64>,
    _memory: Reservation<'a>,
}

struct Direction {
    overlap: Matrix<f64>,
    explicit_fock: Matrix<f64>,
    density: Matrix<f64>,
    weighted_density: Matrix<f64>,
}

impl<'a> Reference<'a> {
    /// Build the analytic nuclear Hessian, reusing this reference's single SCF.
    ///
    /// Solves 3N first-order CPHF systems and streams native hyper-dual integral
    /// contractions for each unordered Cartesian pair. No geometry displacement
    /// or second orbital response is used. Before averaging, both ordered
    /// response contractions are measured independently. Diagnostics are not
    /// calibrated uncertainty or guarantees of root continuity/stability.
    ///
    /// # Errors
    /// Inherits this reference's bounded all-electron/full-rank RHF domain and
    /// CPHF failures. Output and compact response storage are reserved before
    /// work, in addition to each derivative kernel's scratch. Cancellation or
    /// nonfinite intermediates return no partial Hessian and release storage.
    #[allow(clippy::too_many_lines)]
    pub fn hessian(&self) -> Result<Hessian<'a>> {
        self.ctx.check_cancelled()?;
        let memory = Reservation::new(self.ctx, OUTPUT_BYTES)?;
        let _workspace = Reservation::new(self.ctx, WORKSPACE_BYTES)?;
        // Fail before solving any response when the later mixed kernel cannot
        // fit. Its actual reservation remains local to each contraction.
        self.ctx
            .memory()
            .check(qemicore_ints::autodiff::second::WORKSPACE_BYTES)?;
        let count = 3 * self.mol.len();
        let c = &self.state.coefficients;
        let fmo = c.transpose().matmul(&self.fock)?.matmul(c)?;
        let zero = Matrix::square(c.rows());
        let (w, _) = weighted(c, &zero, &fmo, &zero, self.state.n_occupied);
        let mut gradient = vec![[0.; 3]; self.mol.len()];
        let mut iterations = Vec::with_capacity(count);
        let mut residuals = Vec::with_capacity(count);
        let mut directions = Vec::with_capacity(count);
        for a in 0..count {
            self.ctx.check_cancelled()?;
            let response = self.directional(&seed(self.mol.len(), a))?;
            let (_, dw) = weighted(
                c,
                &response.relaxed.coefficients,
                &fmo,
                &response.relaxed.mo_fock,
                self.state.n_occupied,
            );
            let trace = crate::driver::trace_product;
            gradient[a / 3][a % 3] = response.explicit.nuclear.derivative
                + 0.5
                    * (trace(&self.state.density, &response.explicit.core_derivative)
                        + trace(&self.state.density, &response.explicit.fock_derivative))
                - trace(&w, &response.explicit.overlap_derivative);
            iterations.push(response.relaxed.iterations);
            residuals.push(response.relaxed.residual);
            directions.push(Direction {
                overlap: response.explicit.overlap_derivative,
                explicit_fock: response.explicit.fock_derivative,
                density: response.relaxed.density,
                weighted_density: dw,
            });
            self.ctx
                .child("analytic-hessian-response")
                .progress(Some(a as u64 + 1), None, None);
        }
        let mut matrix = Matrix::square(count);
        let mut asymmetry = 0.0_f64;
        for a in 0..count {
            for b in 0..=a {
                self.ctx.check_cancelled()?;
                let explicit = qemicore_ints::autodiff::second::rhf_lagrangian(
                    self.ctx,
                    self.mol,
                    self.basis,
                    &self.state.density,
                    &w,
                    &seed(self.mol.len(), a),
                    &seed(self.mol.len(), b),
                )?
                .derivative
                .derivative;
                let ab = explicit + relaxation(&directions[a], &directions[b]);
                let ba = explicit + relaxation(&directions[b], &directions[a]);
                if !ab.is_finite() || !ba.is_finite() {
                    return Err(invalid("nonfinite analytic nuclear Hessian"));
                }
                asymmetry = asymmetry.max((ab - ba).abs());
                let average = 0.5 * ab + 0.5 * ba;
                matrix.set(a, b, average);
                matrix.set(b, a, average);
            }
            self.ctx
                .child("analytic-hessian-integrals")
                .progress(Some(a as u64 + 1), None, None);
        }
        let mut translational_residual = 0.0_f64;
        for row in 0..count {
            for axis in 0..3 {
                let terms: Vec<_> = (0..self.mol.len())
                    .map(|atom| matrix.get(row, 3 * atom + axis))
                    .collect();
                let residual = sum(&terms).abs();
                if !residual.is_finite() {
                    return Err(invalid("nonfinite analytic Hessian translation sum"));
                }
                translational_residual = translational_residual.max(residual);
            }
        }
        self.ctx.check_cancelled()?;
        if !asymmetry.is_finite()
            || !translational_residual.is_finite()
            || gradient.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(invalid("nonfinite analytic Hessian diagnostics"));
        }
        Ok(Hessian {
            matrix,
            gradient,
            asymmetry,
            translational_residual,
            iterations,
            residuals,
            _memory: memory,
        })
    }
}

fn seed(atoms: usize, coordinate: usize) -> Vec<[f64; 3]> {
    let mut direction = vec![[0.; 3]; atoms];
    direction[coordinate / 3][coordinate % 3] = 1.;
    direction
}

fn relaxation(a: &Direction, b: &Direction) -> f64 {
    let trace = crate::driver::trace_product;
    trace(&b.density, &a.explicit_fock) - trace(&b.weighted_density, &a.overlap)
}

// Work with the complete occupied Fock block: invariant under occupied gauge
// rotations, even when its eigenvalues coincide. Fixed index order reductions.
pub(crate) fn weighted(
    c: &Matrix<f64>,
    dc: &Matrix<f64>,
    f: &Matrix<f64>,
    df: &Matrix<f64>,
    occupied: usize,
) -> (Matrix<f64>, Matrix<f64>) {
    let n = c.rows();
    let mut w = Matrix::square(n);
    let mut dw = Matrix::square(n);
    let mut terms = Vec::with_capacity(occupied * occupied);
    let mut derivatives = Vec::with_capacity(occupied * occupied);
    for a in 0..n {
        for b in 0..=a {
            terms.clear();
            derivatives.clear();
            for i in 0..occupied {
                for j in 0..occupied {
                    // The transported Fock and its tangent are symmetric to
                    // rounding; project both explicitly in fixed order.
                    let fij = 0.5 * f.get(i, j) + 0.5 * f.get(j, i);
                    let dfij = 0.5 * df.get(i, j) + 0.5 * df.get(j, i);
                    terms.push(2. * c.get(a, i) * fij * c.get(b, j));
                    derivatives.push(
                        2. * ((dc.get(a, i) * c.get(b, j) + c.get(a, i) * dc.get(b, j)) * fij
                            + c.get(a, i) * dfij * c.get(b, j)),
                    );
                }
            }
            let value = sum(&terms);
            let derivative = sum(&derivatives);
            w.set(a, b, value);
            w.set(b, a, value);
            dw.set(a, b, derivative);
            dw.set(b, a, derivative);
        }
    }
    (w, dw)
}

pub mod block;

#[cfg(test)]
mod tests;
