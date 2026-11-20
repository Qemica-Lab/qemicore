//! Relaxed native RKS/UKS nuclear Hessians on one actual-functional reference.
//!
//! H_AB = L_AB|P,W + E_xc,AB|P + sum_s P_s,B:F_s,explicit,A - W_B:S_A,
//! with W=sum_s P_s F_s P_s using the full physical Focks. The XC curvature
//! includes all fixed-density basis/grid terms; density relaxation is added
//! exactly once via the coupled first response. Only affine nuclear inputs
//! and smooth full-rank fixed-occupation roots are supported.

use super::{Prepared, Reference, invalid};
use qemicore_common::{QError, Result, units::Length};
use qemicore_tensor::{dense::Matrix, reduce::sum, workspace::Reservation};

/// Retained Cartesian Hessian, gradient and solver diagnostics in the proof domain.
pub const OUTPUT_BYTES: u64 = 1 << 20;
/// Compact 3N spin-density/Fock/metric responses and contraction scratch.
pub const WORKSPACE_BYTES: u64 = 16 << 20;

/// Relaxed Cartesian curvature; diagnostics are not physical error bounds.
#[derive(Debug)]
pub struct Hessian<'a> {
    /// Symmetric Cartesian Hessian in atom-major x/y/z order, Ha/Bohr².
    pub matrix: Matrix<f64>,
    /// Gradient on this same unscreened reference, Ha/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Largest difference between the two ordered responses before averaging.
    pub asymmetry: f64,
    /// Largest absolute translation row sum of the symmetric Hessian.
    pub translational_residual: f64,
    /// Arnoldi iteration count for each Cartesian first-response solve.
    pub iterations: Vec<usize>,
    /// True relative GMRES orbital-equation residual per Cartesian direction.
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
    fn second_order(&self) -> Result<&crate::xc::geometry::second::Integrator<'a>> {
        match &self.xc {
            Prepared::Second(second) => Ok(second),
            Prepared::First(_) => Err(QError::Unsupported {
                what: "KS Hessian on a first-order-only reference".into(),
                hint: Some("construct Reference::new_second_order explicitly".into()),
            }),
        }
    }

    /// Peak additional admission beyond the live second-order reference.
    /// Includes retained output, compact directional responses and the largest
    /// of first-response, mixed-integral and mixed-XC temporary requirements.
    /// # Errors
    /// Refuses first-order-only references and checked-size overflow.
    pub fn hessian_workspace_bytes(&self) -> Result<u64> {
        let xc = self.second_order()?;
        (OUTPUT_BYTES + WORKSPACE_BYTES)
            .checked_add(
                self.workspace_bytes()?
                    .max(qemicore_ints::autodiff::second::WORKSPACE_BYTES)
                    .max(xc.workspace_bytes()?),
            )
            .ok_or_else(|| invalid("KS Hessian workspace overflow"))
    }

    /// Form a relaxed analytic nuclear Hessian without reconverging SCF.
    /// Solves 3N coupled first responses and streams the mixed integral/XC
    /// contractions. Both ordered XC and relaxation contractions are retained
    /// in the pre-averaging asymmetry diagnostic. Exact exchange, functional
    /// coefficients, grid topology, cutoffs and basis contractions stay fixed.
    ///
    /// # Errors
    /// Requires [`Self::new_second_order`] and its bounded all-electron,
    /// zero-field, full-rank 32-atom/AO s/p/d domain. Refuses failed response,
    /// nonfinite arithmetic, insufficient combined memory and cancellation,
    /// without partial output. No stability, root continuity or accuracy
    /// certificate is implied, and ordinary frequency jobs are unchanged.
    pub fn hessian(&self) -> Result<Hessian<'a>> {
        self.ctx.check_cancelled()?;
        self.ctx.memory().check(self.hessian_workspace_bytes()?)?;
        let memory = Reservation::new(self.ctx, OUTPUT_BYTES)?;
        let _workspace = Reservation::new(self.ctx, WORKSPACE_BYTES)?;
        let stage = self.ctx.stage("analytic-ks-hessian");
        stage.check_cancelled()?;
        let channels = self.scf.channels();
        let densities = channels.map(|s| &s.density);
        let focks = self.scf.response_reference().fock;
        let w = weighted(densities[0], focks[0])?.axpy(1., &weighted(densities[1], focks[1])?)?;
        let count = 3 * self.mol.len();
        let mut gradient = vec![[0.; 3]; self.mol.len()];
        let mut iterations = Vec::with_capacity(count);
        let mut residuals = Vec::with_capacity(count);
        let mut directions = Vec::with_capacity(count);
        for a in 0..count {
            stage.check_cancelled()?;
            let response = self.directional(&seed(self.mol.len(), a))?;
            let dw = weighted_derivative(
                densities[0],
                focks[0],
                &response.relaxed.spin[0].density,
                &response.relaxed.spin[0].fock,
            )?
            .axpy(
                1.,
                &weighted_derivative(
                    densities[1],
                    focks[1],
                    &response.relaxed.spin[1].density,
                    &response.relaxed.spin[1].fock,
                )?,
            )?;
            gradient[a / 3][a % 3] = response.energy_derivative;
            iterations.push(response.relaxed.iterations);
            residuals.push(response.relaxed.residual);
            directions.push(Direction {
                overlap: response.integrals.overlap_derivative,
                explicit_fock: response.fock_explicit,
                density: response.relaxed.spin.map(|s| s.density),
                weighted_density: dw,
            });
            self.ctx
                .child("analytic-ks-hessian-response")
                .progress(Some(a as u64 + 1), None, None);
        }
        let (matrix, asymmetry) = self.mixed(densities, &w, &directions)?;
        let translational_residual = translation_residual(&matrix, self.mol.len())?;
        stage.check_cancelled()?;
        if !asymmetry.is_finite()
            || gradient.iter().flatten().any(|x| !x.is_finite())
            || residuals.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("nonfinite analytic KS Hessian diagnostics"));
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

    fn mixed(
        &self,
        densities: [&Matrix<f64>; 2],
        w: &Matrix<f64>,
        directions: &[Direction],
    ) -> Result<(Matrix<f64>, f64)> {
        let xc = self.second_order()?;
        let mut matrix = Matrix::square(directions.len());
        let mut asymmetry = 0_f64;
        for a in 0..directions.len() {
            let first = seed(self.mol.len(), a);
            let u: Vec<_> = first.iter().map(|v| v.map(Length::bohr)).collect();
            for b in 0..=a {
                self.ctx.check_cancelled()?;
                let second = seed(self.mol.len(), b);
                let v: Vec<_> = second.iter().map(|v| v.map(Length::bohr)).collect();
                let integral = qemicore_ints::autodiff::second::hybrid_lagrangian(
                    self.ctx,
                    self.mol,
                    self.basis,
                    densities,
                    w,
                    &first,
                    &second,
                    self.scf.exact_exchange(),
                )?
                .derivative
                .derivative;
                let xc_ab = xc
                    .energy(self.ctx, densities, &u, &v)?
                    .derivative
                    .derivative;
                let xc_ba = if a == b {
                    xc_ab
                } else {
                    xc.energy(self.ctx, densities, &v, &u)?
                        .derivative
                        .derivative
                };
                let ab = integral + xc_ab + relaxation(&directions[a], &directions[b]);
                let ba = integral + xc_ba + relaxation(&directions[b], &directions[a]);
                if !ab.is_finite() || !ba.is_finite() {
                    return Err(invalid("nonfinite analytic KS nuclear Hessian"));
                }
                asymmetry = asymmetry.max((ab - ba).abs());
                let average = 0.5 * ab + 0.5 * ba;
                matrix.set(a, b, average);
                matrix.set(b, a, average);
            }
            self.ctx
                .child("analytic-ks-hessian-mixed")
                .progress(Some(a as u64 + 1), None, None);
        }
        Ok((matrix, asymmetry))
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
    let trace = qemicore_scf::driver::trace_product;
    trace(&b.density[0], &a.explicit_fock[0]) + trace(&b.density[1], &a.explicit_fock[1])
        - trace(&b.weighted_density, &a.overlap)
}
fn translation_residual(matrix: &Matrix<f64>, atoms: usize) -> Result<f64> {
    let mut largest = 0_f64;
    for row in 0..matrix.rows() {
        for axis in 0..3 {
            let terms: Vec<_> = (0..atoms)
                .map(|atom| matrix.get(row, 3 * atom + axis))
                .collect();
            let residual = sum(&terms).abs();
            if !residual.is_finite() {
                return Err(invalid("nonfinite KS Hessian translation sum"));
            }
            largest = largest.max(residual);
        }
    }
    Ok(largest)
}

pub mod block;

#[cfg(test)]
mod tests;
