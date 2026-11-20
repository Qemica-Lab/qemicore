//! Fixed-order product rules for moving quadrature and AO functions.

use super::{CANCEL_STRIDE, Integrator, POINT_CHUNK, Term, becke, invalid, numeric};
use crate::xc::{Scratch, axpy3, dot3, quadratic_form};
use crate::{
    basis_eval::HESSIAN_INDEX,
    functional::{DENSITY_CUTOFF, Density},
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

impl Integrator<'_> {
    pub(super) fn terms(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<f64>; 2],
        u: &[[f64; 3]],
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<Term>)> {
        let grid = &self.xc.grid;
        let n = self.values.nbf;
        let mut values = vec![0.0; grid.len() * n];
        let mut gradients = vec![0.0; grid.len() * n * 3];
        let mut terms = vec![Term::default(); grid.len()];
        let partition = becke::Direction::new(&grid.partition, u);
        values
            .par_chunks_mut(POINT_CHUNK * n)
            .zip(gradients.par_chunks_mut(POINT_CHUNK * n * 3))
            .zip(terms.par_chunks_mut(POINT_CHUNK))
            .enumerate()
            .try_for_each(|(chunk, ((dv, dg), terms))| -> Result<()> {
                ctx.check_cancelled()?;
                let mut scratch = Scratch::new(n);
                let mut weights = becke::DirectionScratch::new(u.len());
                for (offset, term) in terms.iter_mut().enumerate() {
                    let p = chunk * POINT_CHUNK + offset;
                    let phi = &mut dv[offset * n..(offset + 1) * n];
                    let grad = &mut dg[offset * n * 3..(offset + 1) * n * 3];
                    for mu in 0..n {
                        let shift =
                            std::array::from_fn(|a| u[grid.owners[p]][a] - u[self.atoms[mu]][a]);
                        phi[mu] = dot3(self.values.gradient(p, mu), shift);
                        if self.xc.gradients {
                            for a in 0..3 {
                                for (b, &shift) in shift.iter().enumerate() {
                                    grad[mu * 3 + a] += self.hessians
                                        [(p * n + mu) * 6 + HESSIAN_INDEX[a][b]]
                                        * shift;
                                }
                            }
                        }
                    }
                    if phi.iter().chain(grad.iter()).any(|x| !x.is_finite()) {
                        return Err(numeric());
                    }
                    let dw = grid.unpartitioned[p]
                        * partition
                            .weight(grid.owners[p], grid.points[p], &mut weights)
                            .derivative;
                    if !dw.is_finite() {
                        return Err(numeric());
                    }
                    *term = self.point(p, reference, phi, grad, dw, &mut scratch)?;
                }
                Ok(())
            })?;
        Ok((values, gradients, terms))
    }

    fn sample(
        &self,
        p: usize,
        density: &Matrix<f64>,
        dphi: &[f64],
        dgrad: &[f64],
        scratch: &mut Scratch,
    ) -> (f64, f64, [f64; 3], [f64; 3]) {
        let phi = self.values.row(p);
        let rho = quadratic_form(density, phi, &mut scratch.row);
        // Retains the ordinary row+column convention, even for matrices within
        // the allowed symmetry tolerance rather than exactly symmetric bits.
        let gradient = self
            .xc
            .density_gradient(&self.values, density, p, phi, scratch);
        let mut drho = 0.0;
        let mut dg = [0.0; 3];
        for mu in 0..phi.len() {
            let weight = scratch.row[mu] + scratch.column[mu];
            drho += weight * dphi[mu];
            if self.xc.gradients {
                let mut delta = 0.0;
                for (nu, &dphi) in dphi.iter().enumerate() {
                    delta += (density.get(mu, nu) + density.get(nu, mu)) * dphi;
                }
                let g = self.values.gradient(p, mu);
                for a in 0..3 {
                    dg[a] += weight * dgrad[mu * 3 + a] + delta * g[a];
                }
            }
        }
        (
            rho,
            drho,
            if self.xc.gradients {
                gradient
            } else {
                [0.0; 3]
            },
            dg,
        )
    }

    fn point(
        &self,
        p: usize,
        reference: [&Matrix<f64>; 2],
        phi: &[f64],
        grad: &[f64],
        dw: f64,
        scratch: &mut Scratch,
    ) -> Result<Term> {
        let w = self.xc.grid.weights[p];
        if w == 0.0 && dw == 0.0 {
            return Ok(Term::default());
        }
        let (ra, dra, ga, dga) = self.sample(p, reference[0], phi, grad, scratch);
        let (rb, drb, gb, dgb) = self.sample(p, reference[1], phi, grad, scratch);
        if !ra.is_finite() || !rb.is_finite() || ra < 0.0 || rb < 0.0 {
            return Err(invalid(
                "sampled spin densities must be finite and nonnegative",
            ));
        }
        if ra + rb < DENSITY_CUTOFF {
            return Ok(Term::default());
        }
        let density = Density {
            rho_alpha: ra,
            rho_beta: rb,
            sigma_aa: dot3(ga, ga),
            sigma_ab: dot3(ga, gb),
            sigma_bb: dot3(gb, gb),
        };
        let direction = Density {
            rho_alpha: dra,
            rho_beta: drb,
            sigma_aa: 2.0 * dot3(ga, dga),
            sigma_ab: dot3(dga, gb) + dot3(ga, dgb),
            sigma_bb: 2.0 * dot3(gb, dgb),
        };
        let linear = self.xc.functional.linearize(&density, &direction)?;
        let v = linear.potential;
        let dv = linear.change;
        let vectors = [
            axpy3(2.0 * v.v_sigma_aa, ga, v.v_sigma_ab, gb),
            axpy3(2.0 * v.v_sigma_bb, gb, v.v_sigma_ab, ga),
        ];
        let deltas = [
            axpy3(2.0 * dv.v_sigma_aa, ga, dv.v_sigma_ab, gb),
            axpy3(2.0 * dv.v_sigma_bb, gb, dv.v_sigma_ab, ga),
        ];
        let changes = [
            axpy3(2.0 * v.v_sigma_aa, dga, v.v_sigma_ab, dgb),
            axpy3(2.0 * v.v_sigma_bb, dgb, v.v_sigma_ab, dga),
        ];
        Ok(Term {
            energy_derivative: dw * v.e + w * dv.e,
            scale: [w * v.v_rho_alpha, w * v.v_rho_beta],
            change: [
                dw * v.v_rho_alpha + w * dv.v_rho_alpha,
                dw * v.v_rho_beta + w * dv.v_rho_beta,
            ],
            vector: vectors.map(|v| v.map(|x| w * x)),
            delta_vector: std::array::from_fn(|s| {
                std::array::from_fn(|a| dw * vectors[s][a] + w * (deltas[s][a] + changes[s][a]))
            }),
        })
    }

    pub(super) fn assemble(
        &self,
        ctx: &Ctx,
        dphi: &[f64],
        dgrad: &[f64],
        terms: &[Term],
        spin: usize,
    ) -> Result<Matrix<f64>> {
        let n = self.values.nbf;
        let mut data = vec![0.0; n * n];
        data.par_chunks_mut(n)
            .enumerate()
            .try_for_each(|(nu, column)| -> Result<()> {
                for (p, t) in terms.iter().enumerate() {
                    if p.is_multiple_of(CANCEL_STRIDE) {
                        ctx.check_cancelled()?;
                    }
                    let phi = self.values.row(p);
                    let dp = &dphi[p * n..(p + 1) * n];
                    let dg = &dgrad[p * n * 3..(p + 1) * n * 3];
                    let gn = self.values.gradient(p, nu);
                    for (mu, slot) in column.iter_mut().enumerate() {
                        let mut change = t.change[spin] * (phi[mu] * phi[nu])
                            + t.scale[spin] * (dp[mu] * phi[nu] + phi[mu] * dp[nu]);
                        if self.xc.gradients {
                            let gm = self.values.gradient(p, mu);
                            let product =
                                std::array::from_fn(|a| phi[mu] * gn[a] + phi[nu] * gm[a]);
                            let delta = std::array::from_fn(|a| {
                                dp[mu] * gn[a]
                                    + phi[mu] * dg[nu * 3 + a]
                                    + dp[nu] * gm[a]
                                    + phi[nu] * dg[mu * 3 + a]
                            });
                            change +=
                                dot3(t.delta_vector[spin], product) + dot3(t.vector[spin], delta);
                        }
                        *slot += change;
                    }
                }
                Ok(())
            })?;
        Matrix::from_col_major(n, n, data)
    }
}
