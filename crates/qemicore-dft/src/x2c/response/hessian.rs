//! Relaxed native X2C KS Cartesian curvature on one actual-functional reference.
//! H_AB = L_AB|P,W + E_xc,AB|P + sum_s P_s,B:F_s,exp,A - W_B:S_A,
//! with W=sum_s P_s F_s P_s using full physical Focks. Native mixed X2C
//! core/nuclear pair and fixed-fraction hybrid ERI/Pulay terms supply L_AB.
//! Density relaxation enters once through the retained first CPKS response.

use super::{Prepared, Reference, invalid, sum};
use crate::molecular::hessian::weighted_derivative;
use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_ints::{
    autodiff::stationary::{self, Weights},
    relativistic::x2c::response::{MOLECULAR_MIXED_BYTES, Molecular},
};
use qemicore_scf::driver::trace_product;
use qemicore_tensor::{
    dense::Matrix,
    dual::{Dual, HyperDual},
    workspace::Reservation,
};

/// Retained Cartesian Hessian, gradient and diagnostics, up to 32 atoms.
pub const OUTPUT_BYTES: u64 = 1 << 20;
/// Compact 3N first spin responses and ordinary matrix/seed scratch.
pub const WORKSPACE_BYTES: u64 = 16 << 20;

/// Relaxed Cartesian Hessian; diagnostics do not certify a minimum or stability.
#[derive(Debug)]
pub struct Hessian<'a> {
    /// Symmetric atom-major Cartesian Hessian in Ha/Bohr².
    pub matrix: Matrix<f64>,
    /// Gradient on this same unscreened KS reference, Ha/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Largest ordered-pair disagreement before averaging, Ha/Bohr².
    pub asymmetry: f64,
    /// Largest absolute Cartesian translation row sum, Ha/Bohr².
    pub translational_residual: f64,
    /// Largest reconstructed stationary total-energy discrepancy, Ha.
    pub energy_consistency: f64,
    /// Largest first/mixed primitive lifted-metric defect, not physical error.
    pub metric_residual: f64,
    /// CPKS Arnoldi iteration counts in Cartesian coordinate order.
    pub iterations: Vec<usize>,
    /// Corresponding true relative GMRES residual norms.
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
                what: "X2C KS Hessian on a first-order-only reference".into(),
                hint: Some("construct Reference::new_second_order explicitly".into()),
            }),
        }
    }

    /// Peak additional Hessian admission beyond the live second-order reference.
    /// Includes output/compact responses and the larger of first-response work
    /// or mixed work with its 9 MiB molecular reference. Native mixed X2C work
    /// (168 MiB) bounds preparation and the subsequent 4 MiB result + 16 MiB
    /// stationary contraction. That result is dropped before mixed XC work.
    /// The minimum peak is 194 MiB; actual XC/first-response needs can raise it.
    /// # Errors
    /// Refuses first-order-only references and checked-size overflow.
    pub fn hessian_workspace_bytes(&self) -> Result<u64> {
        let xc = self.second_order()?;
        let mixed = sum(9 << 20, MOLECULAR_MIXED_BYTES.max(xc.workspace_bytes()?))?;
        sum(
            OUTPUT_BYTES + WORKSPACE_BYTES,
            self.workspace_bytes()?.max(mixed),
        )
    }

    /// Assemble the relaxed Cartesian Hessian without another SCF solve.
    ///
    /// Solves 3N coupled first CPKS systems and streams complete native mixed
    /// X2C, stationary hybrid and actual XC geometry contractions. Both ordered
    /// XC and relaxation terms enter the pre-averaging asymmetry diagnostic.
    /// Differentiates W using both total spin-density and Fock responses.
    /// Exponents, contractions, nuclear radii, grid topology, cutoff branches,
    /// exact-exchange fraction and functional coefficients remain fixed.
    ///
    /// # Errors
    /// Requires [`Self::new_second_order`] and its bounded full-rank domain.
    /// Refuses failed response, nonfinite values, stationary energy discrepancy
    /// above 1e-7 Ha, insufficient combined memory or cancellation. No partial
    /// Hessian is returned; output owns its reservation independently. Does not
    /// certify root continuity, electronic stability or physical accuracy, or
    /// enable public frequency/minimum jobs. The XC density model is unchanged.
    #[allow(clippy::too_many_lines)]
    pub fn hessian<'out>(&self, ctx: &'out Ctx) -> Result<Hessian<'out>> {
        ctx.check_cancelled()?;
        self.check_exchange()?;
        ctx.memory().check(self.hessian_workspace_bytes()?)?;
        let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
        let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
        let stage = ctx.stage("x2c/ks-hessian");
        ctx.check_cancelled()?;
        let xc = self.second_order()?;
        let densities = [&self.state.alpha().density, &self.state.beta().density];
        let w = densities[0]
            .matmul(&self.fock[0])?
            .matmul(densities[0])?
            .axpy(
                1.,
                &densities[1].matmul(&self.fock[1])?.matmul(densities[1])?,
            )?;
        let weights = Weights {
            alpha: densities[0],
            beta: densities[1],
            weighted: &w,
        };
        let multiplier_trace = trace_product(&w, &self.state.hamiltonian.overlap);
        let count = 3 * self.mol.len();
        let mut gradient = vec![[0.; 3]; self.mol.len()];
        let mut iterations = Vec::with_capacity(count);
        let mut residuals = Vec::with_capacity(count);
        let mut directions = Vec::with_capacity(count);
        let mut metric_residual = 0.0_f64;
        for a in 0..count {
            let response = self.directional(ctx, &seed(self.mol.len(), a))?;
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
            metric_residual = metric_residual.max(response.metric_residual);
            directions.push(Direction {
                overlap: response.integrals.overlap_derivative,
                explicit_fock: response.fock_explicit,
                density: response.relaxed.spin.map(|s| s.density),
                weighted_density: dw,
            });
            ctx.child("x2c/ks-hessian-response")
                .progress(Some(a as u64 + 1), None, None);
        }
        let reference = Molecular::new(ctx, self.mol, &self.state.hamiltonian)?;
        let zero = vec![[0.; 3]; self.mol.len()];
        let mut matrix = Matrix::square(count);
        let mut asymmetry = 0.0_f64;
        let mut energy_consistency = 0.0_f64;
        for a in 0..count {
            let da = seed(self.mol.len(), a);
            let u: Vec<_> = da.iter().map(|v| v.map(Length::bohr)).collect();
            for b in 0..=a {
                ctx.check_cancelled()?;
                let db = seed(self.mol.len(), b);
                let v: Vec<_> = db.iter().map(|v| v.map(Length::bohr)).collect();
                let integral = {
                    let terms = reference.mixed(ctx, &da, &db, &zero)?;
                    let positions: Vec<[HyperDual; 3]> = self
                        .mol
                        .atoms
                        .iter()
                        .enumerate()
                        .map(|(i, atom)| {
                            let p = [atom.position.x, atom.position.y, atom.position.z];
                            std::array::from_fn(|k| Dual {
                                value: Dual {
                                    value: p[k],
                                    derivative: da[i][k],
                                },
                                derivative: Dual {
                                    value: db[i][k],
                                    derivative: 0.,
                                },
                            })
                        })
                        .collect();
                    let value = stationary::hybrid_lagrangian(
                        ctx,
                        self.mol,
                        self.basis,
                        &weights,
                        &terms.hcore,
                        terms.nuclear,
                        &positions,
                        self.state.exact_exchange,
                    )?;
                    for residual in terms.metric_residuals {
                        metric_residual = metric_residual.max(residual);
                    }
                    value
                };
                let xc_ab = xc.energy(ctx, densities, &u, &v)?;
                let xc_ba = if a == b {
                    xc_ab
                } else {
                    xc.energy(ctx, densities, &v, &u)?
                };
                for value in [xc_ab.value.value, xc_ba.value.value] {
                    let error = (integral.value.value + value + multiplier_trace
                        - self.state.energy_total())
                    .abs();
                    if !error.is_finite() || error > 1e-7 {
                        return Err(invalid(
                            "X2C KS Hessian stationary energy reconstruction exceeds 1e-7 Ha",
                        ));
                    }
                    energy_consistency = energy_consistency.max(error);
                }
                let ab = integral.derivative.derivative
                    + xc_ab.derivative.derivative
                    + relaxation(&directions[a], &directions[b]);
                let ba = integral.derivative.derivative
                    + xc_ba.derivative.derivative
                    + relaxation(&directions[b], &directions[a]);
                if !ab.is_finite() || !ba.is_finite() {
                    return Err(invalid("nonfinite relaxed X2C KS Hessian"));
                }
                asymmetry = asymmetry.max((ab - ba).abs());
                let average = 0.5 * ab + 0.5 * ba;
                matrix.set(a, b, average);
                matrix.set(b, a, average);
            }
            ctx.child("x2c/ks-hessian-integrals")
                .progress(Some(a as u64 + 1), None, None);
        }
        let translational_residual = translation_residual(&matrix, self.mol.len())?;
        if !metric_residual.is_finite()
            || !asymmetry.is_finite()
            || gradient
                .iter()
                .flatten()
                .chain(&residuals)
                .any(|v| !v.is_finite())
        {
            return Err(invalid("nonfinite X2C KS Hessian diagnostics"));
        }
        self.check_exchange()?;
        drop(stage);
        ctx.check_cancelled()?;
        Ok(Hessian {
            matrix,
            gradient,
            asymmetry,
            translational_residual,
            energy_consistency,
            metric_residual,
            iterations,
            residuals,
            _memory: memory,
        })
    }
}

fn seed(atoms: usize, coordinate: usize) -> Vec<[f64; 3]> {
    let mut d = vec![[0.; 3]; atoms];
    d[coordinate / 3][coordinate % 3] = 1.;
    d
}
fn relaxation(a: &Direction, b: &Direction) -> f64 {
    trace_product(&b.density[0], &a.explicit_fock[0])
        + trace_product(&b.density[1], &a.explicit_fock[1])
        - trace_product(&b.weighted_density, &a.overlap)
}
fn translation_residual(matrix: &Matrix<f64>, atoms: usize) -> Result<f64> {
    let mut largest = 0.0_f64;
    for row in 0..matrix.rows() {
        for axis in 0..3 {
            let terms: Vec<_> = (0..atoms)
                .map(|atom| matrix.get(row, 3 * atom + axis))
                .collect();
            let residual = qemicore_tensor::reduce::sum(&terms).abs();
            if !residual.is_finite() {
                return Err(invalid("nonfinite X2C KS Hessian translation sum"));
            }
            largest = largest.max(residual);
        }
    }
    Ok(largest)
}
