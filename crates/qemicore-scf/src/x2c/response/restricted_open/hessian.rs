//! Relaxed scalar-X2C ROHF Cartesian Hessian on one unscreened reference.
//! H_AB = L_AB at fixed P,W + sum_s P_s,B:F_s,exp,A - W_B:S_A. Mixed X2C core,
//! physical nuclear pair and ordinary ERI/Pulay derivatives enter L_AB;
//! only first orbital response is needed. No displaced production evaluations.
use super::{Reference, invalid};
use crate::cphf::directional::restricted_open::molecular::hessian::{
    mo_multiplier, weighted_derivative,
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::{
    autodiff::stationary::{self, Weights},
    relativistic::x2c::response::{MOLECULAR_MIXED_BYTES, Molecular},
};
use qemicore_tensor::{
    dense::Matrix,
    dual::{Dual, HyperDual},
    reduce::sum,
    workspace::Reservation,
};

/// Retained Cartesian Hessian, gradient and diagnostics, up to 32 atoms.
pub const OUTPUT_BYTES: u64 = 1 << 20;
/// Compact first responses and all ordinary matrix/seed scratch.
pub const WORKSPACE_BYTES: u64 = 16 << 20;
/// Complete peak excluding the supplied live X2C ROHF reference (194 MiB).
/// Includes 9 MiB retained mixed-response reference and 168 MiB mixed work.
pub const PEAK_BYTES: u64 = OUTPUT_BYTES + WORKSPACE_BYTES + (9 << 20) + MOLECULAR_MIXED_BYTES;

/// An analytic scalar-X2C ROHF Hessian, not a minimum or stability certificate.
#[derive(Debug)]
pub struct Hessian<'a> {
    /// Symmetric atom-major Cartesian Hessian in Ha/Bohr².
    pub matrix: Matrix<f64>,
    /// Same-reference gradient, Ha/Bohr in atom order.
    pub gradient: Vec<[f64; 3]>,
    /// Largest ordered-pair disagreement before averaging, Ha/Bohr².
    pub asymmetry: f64,
    /// Largest absolute Cartesian translation row sum, Ha/Bohr².
    pub translational_residual: f64,
    /// Largest stationary energy reconstruction discrepancy, Ha.
    pub energy_consistency: f64,
    /// Largest first/mixed primitive X2C lifted-metric defect.
    pub metric_residual: f64,
    /// First-order CPHF iteration counts in Cartesian coordinate order.
    pub iterations: Vec<usize>,
    /// Corresponding residual norms, not global stability certificates.
    pub residuals: Vec<f64>,
    _memory: Reservation<'a>,
}

struct Direction {
    overlap: Matrix<f64>,
    explicit_fock: [Matrix<f64>; 2],
    density: [Matrix<f64>; 2],
    weighted_density: Matrix<f64>,
}

impl Reference<'_> {
    /// Assemble the relaxed Cartesian Hessian without another SCF solve.
    ///
    /// Solves 3N first CPHF systems and streams hyperdual stationary integrals
    /// for each unordered pair. Uses full X2C mixed decoupling and physical
    /// point/Gaussian pair response at fixed primitive sharing, contractions,
    /// exponents and nuclear RMS radii. W = C sym(sum_s F_s,MO n_s) C^T
    /// includes physical closed/open cross terms; both shared-frame and
    /// transported Fock responses are differentiated. Effective orbital
    /// energies never enter the multiplier. Both ordered
    /// relaxation contractions are measured before symmetrization.
    ///
    /// # Errors
    /// Inherits the native reference's full-rank 32-atom/AO s/p/d domain and
    /// CPHF failures. Admits [`PEAK_BYTES`] before response work; retains
    /// [`OUTPUT_BYTES`] independently of the reference. Refuses nonfinite
    /// arithmetic, energy reconstruction discrepancy above 1e-7 Ha, memory
    /// exhaustion and cancellation without returning a partial Hessian.
    /// Diagnostics do not certify root continuity, stability or physical error.
    #[allow(clippy::too_many_lines)]
    pub fn hessian<'out>(&self, ctx: &'out Ctx) -> Result<Hessian<'out>> {
        ctx.check_cancelled()?;
        ctx.memory().check(PEAK_BYTES)?;
        let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
        let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
        let stage = ctx.stage("x2c/rohf-hessian");
        ctx.check_cancelled()?;
        let count = 3 * self.mol.len();
        let densities = [self.state.density_alpha(), self.state.density_beta()];
        let w = &self.weighted;
        let c = self.state.coefficients();
        let ct = c.transpose();
        let fmo = [
            ct.matmul(&self.fock[0])?.matmul(c)?,
            ct.matmul(&self.fock[1])?.matmul(c)?,
        ];
        let multiplier = mo_multiplier(&fmo, self.state.occupation())?;
        let weights = Weights {
            alpha: densities[0],
            beta: densities[1],
            weighted: w,
        };
        let trace = crate::driver::trace_product;
        let multiplier_trace = trace(w, &self.state.hamiltonian.overlap);
        let mut gradient = vec![[0.; 3]; self.mol.len()];
        let mut iterations = Vec::with_capacity(count);
        let mut residuals = Vec::with_capacity(count);
        let mut directions = Vec::with_capacity(count);
        let mut metric_residual = 0.0_f64;
        for a in 0..count {
            let response = self.directional(ctx, &seed(self.mol.len(), a))?;
            let dm = mo_multiplier(&response.relaxed.mo_fock, self.state.occupation())?;
            let dw = weighted_derivative(c, &response.relaxed.coefficients, &multiplier, &dm)?;
            gradient[a / 3][a % 3] = response.energy_derivative;
            iterations.push(response.relaxed.iterations);
            residuals.push(response.relaxed.residual);
            metric_residual = metric_residual.max(response.metric_residual);
            directions.push(Direction {
                overlap: response.explicit.overlap_derivative,
                explicit_fock: response.explicit.fock_derivative,
                density: response.relaxed.density,
                weighted_density: dw,
            });
            ctx.child("x2c/rohf-hessian-response")
                .progress(Some(a as u64 + 1), None, None);
        }
        let reference = Molecular::new(ctx, self.mol, &self.state.hamiltonian)?;
        let mixed_seed = vec![[0.; 3]; self.mol.len()];
        let mut matrix = Matrix::square(count);
        let mut asymmetry = 0.0_f64;
        let mut energy_consistency = 0.0_f64;
        for a in 0..count {
            for b in 0..=a {
                ctx.check_cancelled()?;
                let da = seed(self.mol.len(), a);
                let db = seed(self.mol.len(), b);
                let terms = reference.mixed(ctx, &da, &db, &mixed_seed)?;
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
                let lagrangian = stationary::hf_lagrangian(
                    ctx,
                    self.mol,
                    self.basis,
                    &weights,
                    &terms.hcore,
                    terms.nuclear,
                    &positions,
                )?;
                let error =
                    (lagrangian.value.value + multiplier_trace - self.state.energy_total()).abs();
                if !error.is_finite() || error > 1e-7 {
                    return Err(invalid(
                        "X2C Hessian stationary energy reconstruction exceeds 1e-7 Ha",
                    ));
                }
                energy_consistency = energy_consistency.max(error);
                for residual in terms.metric_residuals {
                    metric_residual = metric_residual.max(residual);
                }
                let explicit = lagrangian.derivative.derivative;
                let ab = explicit + relaxation(&directions[a], &directions[b]);
                let ba = explicit + relaxation(&directions[b], &directions[a]);
                if !ab.is_finite() || !ba.is_finite() {
                    return Err(invalid("nonfinite relaxed X2C Hessian"));
                }
                asymmetry = asymmetry.max((ab - ba).abs());
                let average = 0.5 * ab + 0.5 * ba;
                matrix.set(a, b, average);
                matrix.set(b, a, average);
            }
            ctx.child("x2c/rohf-hessian-integrals")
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
                    return Err(invalid("nonfinite X2C Hessian translation sum"));
                }
                translational_residual = translational_residual.max(residual);
            }
        }
        if !asymmetry.is_finite()
            || !metric_residual.is_finite()
            || gradient.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(invalid("nonfinite X2C Hessian diagnostics"));
        }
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
    let mut seed = vec![[0.; 3]; atoms];
    seed[coordinate / 3][coordinate % 3] = 1.;
    seed
}
fn relaxation(a: &Direction, b: &Direction) -> f64 {
    let trace = crate::driver::trace_product;
    trace(&b.density[0], &a.explicit_fock[0]) + trace(&b.density[1], &a.explicit_fock[1])
        - trace(&b.weighted_density, &a.overlap)
}
