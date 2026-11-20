//! The first-order response of one spin channel of an unrestricted
//! determinant to a purely imaginary one-electron perturbation (the orbital
//! Zeeman operator, or its London-orbital form).
//!
//! An imaginary first-order density has no real part, so it has no Coulomb
//! response, and exchange couples only like spins: the unrestricted
//! equations fall apart into one independent solve per spin. For spin `σ`
//! with orbitals `C`, energies `ε` and `n_σ` occupied columns,
//!
//! ```text
//! U_ij = −½ S^B_ij                                            (occupied block)
//! (ε_a − ε_i) U_ai + V(U)_ai = −(F^B_ai − ε_i S^B_ai) − V(U_occ)_ai  (virtual block)
//! V(U) = Cᵀ [−c K(D¹)] C_occ,   D¹ = C U C_occᵀ − (C U C_occᵀ)ᵀ
//! ```
//!
//! with `c` the exact-exchange fraction — PySCF's `ucphf.solve_withs1` with
//! the `gen_response(hermi = 2)` kernel of `pyscf.prop.nmr.uhf` (read for this
//! module). `A − B` per spin is symmetric and, at a stable reference,
//! positive definite, so each field direction is one preconditioned
//! conjugate-gradient solve on the virtual block from the uncoupled guess;
//! negative curvature or a stall is refused. Uncoupled mode drops `V`.
//!
//! The result is `D¹` itself for each field direction: the imaginary part of
//! the first-order AO density of that spin, antisymmetric.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::Repulsion;
use qemicore_tensor::dense::Matrix;

use crate::spectroscopy::contract;

/// One spin channel of the reference.
pub(super) struct Channel<'a> {
    pub(super) coefficients: &'a Matrix<f64>,
    pub(super) energies: &'a [f64],
    pub(super) occupied: usize,
}

/// How a solve runs.
pub(super) struct Solver<'a> {
    pub(super) eri: &'a Repulsion,
    /// Exact-exchange fraction `c`.
    pub(super) exchange: f64,
    pub(super) coupled: bool,
    pub(super) tolerance: f64,
    pub(super) max_iterations: usize,
}

/// The first-order densities of one channel and what the solves cost.
pub(super) struct Solved {
    /// `D¹` per field direction, antisymmetric, AO basis.
    pub(super) densities: [Matrix<f64>; 3],
    /// Conjugate-gradient iterations per field direction (zero uncoupled).
    pub(super) iterations: [usize; 3],
    /// Largest relative residual a solve finished on.
    pub(super) residual: f64,
}

fn scaled(m: &Matrix<f64>, factor: f64) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), m.cols());
    for j in 0..m.cols() {
        for i in 0..m.rows() {
            out.set(i, j, factor * m.get(i, j));
        }
    }
    out
}

fn columns(m: &Matrix<f64>, count: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), count);
    for j in 0..count {
        for i in 0..m.rows() {
            out.set(i, j, m.get(i, j));
        }
    }
    out
}

struct Problem<'a> {
    c: &'a Matrix<f64>,
    c_occ: Matrix<f64>,
    c_t: Matrix<f64>,
    energies: &'a [f64],
    n_occ: usize,
    solver: &'a Solver<'a>,
}

impl Problem<'_> {
    fn n_mo(&self) -> usize {
        self.c.cols()
    }

    /// `D¹ = C x C_occᵀ − transpose`.
    fn density(&self, x: &Matrix<f64>) -> Result<Matrix<f64>> {
        let half = self.c.matmul(x)?.matmul(&self.c_occ.transpose())?;
        let n = half.rows();
        let mut d1 = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                d1.set(i, j, half.get(i, j) - half.get(j, i));
            }
        }
        Ok(d1)
    }

    /// `V(x) = Cᵀ [−c K(D¹)] C_occ`.
    fn response(&self, ctx: &Ctx, x: &Matrix<f64>) -> Result<Matrix<f64>> {
        let d1 = self.density(x)?;
        let k = self.solver.eri.build_exchange_antisymmetric(ctx, &d1)?;
        let v = self.c_t.matmul(&k)?.matmul(&self.c_occ)?;
        Ok(scaled(&v, -self.solver.exchange))
    }

    /// `(Δε + V) u` on the virtual block; `u` is `n_mo × n_occ` with a zero
    /// occupied block.
    fn hessian(&self, ctx: &Ctx, u: &Matrix<f64>) -> Result<Matrix<f64>> {
        let mut out = self.response(ctx, u)?;
        for i in 0..self.n_occ {
            for a in 0..self.n_mo() {
                if a < self.n_occ {
                    out.set(a, i, 0.0);
                } else {
                    let gap = self.energies[a] - self.energies[i];
                    out.set(a, i, out.get(a, i) + gap * u.get(a, i));
                }
            }
        }
        Ok(out)
    }

    fn precondition(&self, r: &Matrix<f64>) -> Matrix<f64> {
        let (m, no) = (self.n_mo(), self.n_occ);
        let mut z = Matrix::zeros(m, no);
        for i in 0..no {
            for a in no..m {
                z.set(a, i, r.get(a, i) / (self.energies[a] - self.energies[i]));
            }
        }
        z
    }

    /// Preconditioned conjugate gradients from the uncoupled guess.
    fn conjugate_gradient(
        &self,
        ctx: &Ctx,
        rhs: &Matrix<f64>,
    ) -> Result<(Matrix<f64>, usize, f64)> {
        let settings = self.solver;
        let norm_b = contract(rhs, rhs).sqrt();
        let mut u = self.precondition(rhs);
        if norm_b == 0.0 {
            return Ok((u, 0, 0.0));
        }
        let au = self.hessian(ctx, &u)?;
        let mut r = rhs.axpy(-1.0, &au)?;
        let mut z = self.precondition(&r);
        let mut p = z.clone();
        let mut rz = contract(&r, &z);
        for iteration in 0..=settings.max_iterations {
            let residual = contract(&r, &r).sqrt() / norm_b;
            if residual <= settings.tolerance {
                return Ok((u, iteration, residual));
            }
            if iteration == settings.max_iterations {
                break;
            }
            ctx.check_cancelled()?;
            let ap = self.hessian(ctx, &p)?;
            let curvature = contract(&p, &ap);
            if curvature.is_nan() || curvature <= 0.0 {
                return Err(QError::Numeric {
                    operation: "gtensor.response".into(),
                    message: format!(
                        "the imaginary orbital Hessian of one spin has non-positive curvature \
                         {curvature:e}: the reference is not a stable unrestricted minimum"
                    ),
                });
            }
            let step = rz / curvature;
            u = u.axpy(step, &p)?;
            r = r.axpy(-step, &ap)?;
            z = self.precondition(&r);
            let rz_next = contract(&r, &z);
            let beta = rz_next / rz;
            rz = rz_next;
            p = z.axpy(beta, &p)?;
        }
        Err(QError::Numeric {
            operation: "gtensor.response".into(),
            message: format!(
                "the response solve did not reach a relative residual of {:e} in {} iterations",
                settings.tolerance, settings.max_iterations
            ),
        })
    }
}

/// Solve one spin channel for the three field directions of `fock_b`
/// (`F^B_k`, AO) with the London overlap derivative `overlap_b` (`None` for
/// a common gauge). A channel with no occupied orbital returns zeros.
pub(super) fn solve(
    ctx: &Ctx,
    channel: &Channel<'_>,
    solver: &Solver<'_>,
    fock_b: &[Matrix<f64>; 3],
    overlap_b: Option<&[Matrix<f64>; 3]>,
) -> Result<Solved> {
    let c = channel.coefficients;
    let n = c.rows();
    let (n_mo, n_occ) = (c.cols(), channel.occupied);
    let mut out = Solved {
        densities: std::array::from_fn(|_| Matrix::zeros(n, n)),
        iterations: [0; 3],
        residual: 0.0,
    };
    if n_occ == 0 {
        return Ok(out);
    }
    let c_occ = columns(c, n_occ);
    let c_t = c.transpose();
    let problem = Problem {
        c,
        c_occ: c_occ.clone(),
        c_t: c_t.clone(),
        energies: channel.energies,
        n_occ,
        solver,
    };
    let coupled = solver.coupled && solver.exchange != 0.0;
    for k in 0..3 {
        ctx.check_cancelled()?;
        let h_mo = c_t.matmul(&fock_b[k])?.matmul(&c_occ)?;
        let s_mo = match overlap_b {
            Some(s) => c_t.matmul(&s[k])?.matmul(&c_occ)?,
            None => Matrix::zeros(n_mo, n_occ),
        };
        let mut fixed = Matrix::zeros(n_mo, n_occ);
        for i in 0..n_occ {
            for j in 0..n_occ {
                fixed.set(j, i, -0.5 * s_mo.get(j, i));
            }
        }
        let fixed_response = if coupled {
            Some(problem.response(ctx, &fixed)?)
        } else {
            None
        };
        let mut rhs = Matrix::zeros(n_mo, n_occ);
        for (i, &e_i) in channel.energies.iter().enumerate().take(n_occ) {
            for a in n_occ..n_mo {
                let mut value = -(h_mo.get(a, i) - e_i * s_mo.get(a, i));
                if let Some(v) = &fixed_response {
                    value -= v.get(a, i);
                }
                rhs.set(a, i, value);
            }
        }
        let virtual_block = if coupled {
            let (u, taken, residual) = problem.conjugate_gradient(ctx, &rhs)?;
            out.iterations[k] = taken;
            out.residual = out.residual.max(residual);
            u
        } else {
            problem.precondition(&rhs)
        };
        let u = virtual_block.axpy(1.0, &fixed)?;
        out.densities[k] = problem.density(&u)?;
    }
    Ok(out)
}
