//! Relaxed analytic UHF nuclear Hessian on the native molecular reference.
//!
//! H_AB = L_AB|P,W + sum_s P_s,B:F_s,explicit,A - W_B:S_A.
//! W = sum_s P_s F_s P_s, differentiated using total AO density/Fock response.
//! This form needs neither canonical energy derivatives nor a choice of gauge
//! within occupied/virtual degeneracies. Only first orbital response is needed.

use super::{Reference, invalid};
use qemicore_common::Result;
use qemicore_tensor::{dense::Matrix, reduce::sum, workspace::Reservation};

/// Retained Hessian, gradient and per-coordinate diagnostics for at most 32 atoms.
pub const OUTPUT_BYTES: u64 = 1 << 20;
/// Compact two-spin responses and matrix scratch for at most 96 directions/32 AOs.
pub const WORKSPACE_BYTES: u64 = 16 << 20;

/// Relaxed energy Hessian; diagnostics are not a physical-accuracy certificate.
#[derive(Debug)]
pub struct Hessian<'a> {
    /// Symmetric Cartesian matrix, atom-major x/y/z order, in Ha/Bohr².
    pub matrix: Matrix<f64>,
    /// Nuclear gradient at the same unscreened reference, in Ha/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Largest ordered-response asymmetry before averaging.
    pub asymmetry: f64,
    /// Largest absolute Cartesian translation row sum after averaging.
    pub translational_residual: f64,
    /// Iterations of each coupled-spin solve, in atom-major Cartesian order.
    pub iterations: Vec<usize>,
    /// Corresponding CG recurrence residuals, not global stability tests.
    pub residuals: Vec<f64>,
    _memory: Reservation<'a>,
}

struct Direction {
    overlap: Matrix<f64>,
    explicit_fock: [Matrix<f64>; 2],
    density: [Matrix<f64>; 2],
    weighted_density: Matrix<f64>,
}

impl<'a> Reference<'a> {
    /// Reuse this reference for a relaxed analytic nuclear Hessian.
    ///
    /// Solves 3N coupled-spin first-response systems, then streams mixed native
    /// hyper-dual integral contractions for each unordered Cartesian pair. Both
    /// ordered relaxation contractions are evaluated before symmetrization.
    /// No finite differences, second orbital response or extra SCF is used.
    /// Smooth fixed-occupation/full-rank stationary roots remain an assumption.
    /// This bounded Rust API does not enable analytic UHF frequency jobs.
    ///
    /// # Errors
    /// Inherits this reference's all-electron, zero-field, 32-atom/AO s/p/d
    /// domain and coupled-response failures. Reserves 1 MiB retained output and
    /// 16 MiB temporary response storage, plus each kernel's scratch; the 32 MiB
    /// mixed-kernel requirement is admitted before any response solve. All
    /// temporary/output storage is released on cancellation or failure.
    #[allow(clippy::too_many_lines)]
    pub fn hessian(&self) -> Result<Hessian<'a>> {
        self.ctx.check_cancelled()?;
        let memory = Reservation::new(self.ctx, OUTPUT_BYTES)?;
        let _workspace = Reservation::new(self.ctx, WORKSPACE_BYTES)?;
        self.ctx
            .memory()
            .check(qemicore_ints::autodiff::second::WORKSPACE_BYTES)?;
        let count = 3 * self.mol.len();
        let densities = [&self.state.alpha.density, &self.state.beta.density];
        let w = weighted(densities[0], &self.fock[0])?
            .axpy(1., &weighted(densities[1], &self.fock[1])?)?;
        let mut gradient = vec![[0.; 3]; self.mol.len()];
        let mut iterations = Vec::with_capacity(count);
        let mut residuals = Vec::with_capacity(count);
        let mut directions = Vec::with_capacity(count);
        for a in 0..count {
            self.ctx.check_cancelled()?;
            let response = self.directional(&seed(self.mol.len(), a))?;
            let dw = weighted_derivative(
                densities[0],
                &self.fock[0],
                &response.relaxed.spin[0].density,
                &response.relaxed.spin[0].fock,
            )?
            .axpy(
                1.,
                &weighted_derivative(
                    densities[1],
                    &self.fock[1],
                    &response.relaxed.spin[1].density,
                    &response.relaxed.spin[1].fock,
                )?,
            )?;
            gradient[a / 3][a % 3] = response.energy_derivative;
            iterations.push(response.relaxed.iterations);
            residuals.push(response.relaxed.residual);
            directions.push(Direction {
                overlap: response.explicit.overlap_derivative,
                explicit_fock: response.explicit.fock_derivative,
                density: response.relaxed.spin.map(|s| s.density),
                weighted_density: dw,
            });
            self.ctx.child("analytic-uhf-hessian-response").progress(
                Some(a as u64 + 1),
                None,
                None,
            );
        }
        let mut matrix = Matrix::square(count);
        let mut asymmetry = 0.0_f64;
        for a in 0..count {
            for b in 0..=a {
                self.ctx.check_cancelled()?;
                let explicit = qemicore_ints::autodiff::second::uhf_lagrangian(
                    self.ctx,
                    self.mol,
                    self.basis,
                    densities,
                    &w,
                    &seed(self.mol.len(), a),
                    &seed(self.mol.len(), b),
                )?
                .derivative
                .derivative;
                let ab = explicit + relaxation(&directions[a], &directions[b]);
                let ba = explicit + relaxation(&directions[b], &directions[a]);
                if !ab.is_finite() || !ba.is_finite() {
                    return Err(invalid("nonfinite analytic UHF nuclear Hessian"));
                }
                asymmetry = asymmetry.max((ab - ba).abs());
                let average = 0.5 * ab + 0.5 * ba;
                matrix.set(a, b, average);
                matrix.set(b, a, average);
            }
            self.ctx.child("analytic-uhf-hessian-integrals").progress(
                Some(a as u64 + 1),
                None,
                None,
            );
        }
        let translational_residual = translation_residual(&matrix, self.mol.len())?;
        self.ctx.check_cancelled()?;
        if !asymmetry.is_finite()
            || gradient.iter().flatten().any(|x| !x.is_finite())
            || residuals.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("nonfinite analytic UHF Hessian diagnostics"));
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

fn weighted(p: &Matrix<f64>, f: &Matrix<f64>) -> Result<Matrix<f64>> {
    p.matmul(f)?.matmul(p)
}

pub(crate) fn weighted_derivative(
    p: &Matrix<f64>,
    f: &Matrix<f64>,
    dp: &Matrix<f64>,
    df: &Matrix<f64>,
) -> Result<Matrix<f64>> {
    dp.matmul(f)?
        .matmul(p)?
        .axpy(1., &p.matmul(df)?.matmul(p)?)?
        .axpy(1., &p.matmul(f)?.matmul(dp)?)
}

fn relaxation(a: &Direction, b: &Direction) -> f64 {
    let trace = crate::driver::trace_product;
    trace(&b.density[0], &a.explicit_fock[0]) + trace(&b.density[1], &a.explicit_fock[1])
        - trace(&b.weighted_density, &a.overlap)
}

fn translation_residual(matrix: &Matrix<f64>, atoms: usize) -> Result<f64> {
    let mut largest = 0.0_f64;
    for row in 0..matrix.rows() {
        for axis in 0..3 {
            let terms: Vec<_> = (0..atoms)
                .map(|atom| matrix.get(row, 3 * atom + axis))
                .collect();
            let residual = sum(&terms).abs();
            if !residual.is_finite() {
                return Err(invalid("nonfinite UHF Hessian translation sum"));
            }
            largest = largest.max(residual);
        }
    }
    Ok(largest)
}

pub mod block;

#[cfg(test)]
mod tests;
