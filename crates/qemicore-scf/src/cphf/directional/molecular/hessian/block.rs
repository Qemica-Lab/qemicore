//! The native RHF nuclear Hessian with all `3N` responses in one block solve,
//! and the Hessian error its residuals imply.
//!
//! # Same Hessian, shared subspace
//!
//! [`Reference::hessian`] solves one CG system per Cartesian coordinate. This
//! path assembles every coordinate's explicit derivatives first, forms all
//! right-hand sides with one batched build of the metric-density Fock terms,
//! solves them together in the reduced space of [`crate::cphf::block`], and
//! finishes with one batched build of the relaxed-density Fock terms. The
//! Hessian is then assembled by the very same contractions as the
//! per-coordinate path (`H_AB = L_AB + P_B:F_A − W_B:S_A`, both orders
//! measured, then averaged), so at the same tolerance both paths agree to the
//! solver tolerance, not bitwise.
//!
//! # The residual decides the Hessian error, to first order
//!
//! Write the solver's equations as `A κ_B = b_B` (the orbital Hessian of
//! [`crate::soscf::Rhf`], `b_B = −4 D_B`) and its residual `r_B = b_B − A κ̃_B`.
//! Two facts make the error of the assembled Hessian computable.
//!
//! 1. The variational (Lagrangian) form of the Hessian is
//!    `H_AB = E_AB + g_Aᵀ κ_B` with `g_A = ∂²E/∂x_A∂κ = −b_A`. With an
//!    approximate `κ̃_B` its error is `g_Aᵀ(κ̃_B − κ_B) = κ_Aᵀ r_B`, because
//!    `κ̃_B − κ_B = −A⁻¹ r_B` and `A` is symmetric.
//! 2. The assembly used here is not literally that form. Its Pulay term
//!    `W = 2 C_o F_oo C_oᵀ` is the energy-weighted density of a *stationary*
//!    determinant; at nonstationary orbitals the symmetric-transport energy
//!    derivative has an extra `−2 Σ_ai F_ai s^A_ai` (`s^A = Cᵀ S_A C`). Its
//!    derivative along the response is `−2 Σ_ai F'_ai s^A_ai`, and the
//!    transported occupied–virtual Fock derivative is exactly the residual:
//!    `4 F'_ai = −r_ai`. So the assembled Hessian differs from the variational
//!    one by `−½ s^A_voᵀ r_B`.
//!
//! Together: `H̃_AB − H_AB = (κ_A − ½ s^A_vo)ᵀ r_B`, first order in the
//! residual; replacing the exact `κ_A` by the computed one leaves an error
//! `−r_Aᵀ A⁻¹ r_B`, second order, bounded by `‖r_A‖‖r_B‖/λ_min`. The averaged
//! Hessian has the averaged estimate. So qemicore's assembly is the
//! *first-order* kind: its error is linear in the residual, not quadratic, and
//! subtracting the estimate (opt-in, [`BlockSettings::correct`]) gives the
//! Hylleraas-type stationary value whose error is second order.
//!
//! The shared subspace changes which part is first order. Every block
//! solution lies in the expansion space and every residual is orthogonal to
//! it (Galerkin), so `κ̃_Aᵀ r_B = 0` for all pairs and the block Hessian's
//! first-order error is the metric term `−½ s^A_voᵀ r_B` alone. A
//! per-coordinate CG solution is Galerkin only in its own Krylov space, so its
//! off-diagonal `κ̃_Aᵀ r_B` survives. ROHF has no metric term (its multiplier
//! keeps the virtual rows), so a block ROHF Hessian is accurate to second
//! order in the residuals already. The same two
//! facts give the whole relaxed Hessian as an affine function of the
//! responses, `H(κ) = H(0) − b_Aᵀκ_B + ½ s^A_voᵀ A κ_B`, which the solver
//! evaluates every round at no Fock-build cost: that is what the adaptive
//! stopping rule diagonalises, and the gap between it and the final full
//! assembly ([`Report::linear_consistency`]) checks the derivation on every
//! run. Spin-unrestricted and Kohn–Sham references obey the same identity with
//! their own factors (`2F'^σ = −r^σ`, one electron per orbital), which is why
//! [`crate::cphf::block::first_order_error`] is shared.

use super::{Direction, Hessian, Reference, invalid, relaxation, seed, weighted};
use crate::cphf::block::{
    self, BlockSettings, FockBatch, RhfBatch, Stopping, affine_hessian, max_difference,
};
pub use crate::cphf::block::{Report, ResponseError};
use crate::cphf::directional::density_derivative;
use crate::soscf::{self, Rotation};
use qemicore_common::Result;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// A block-solved Hessian with its cost, its error estimate and, on request,
/// the relaxed densities.
#[derive(Debug)]
pub struct BlockHessian<'a> {
    /// The Hessian, with the per-coordinate path's diagnostics. Its
    /// `iterations` hold the block rounds for every coordinate.
    pub hessian: Hessian<'a>,
    /// Cost and consistency diagnostics.
    pub report: Report,
    /// Residual-derived error estimate.
    pub error: ResponseError,
    /// Relaxed AO density derivatives `P'_B` (spin-summed), atom-major, when
    /// [`BlockSettings::retain_densities`] was set; empty otherwise.
    pub densities: Vec<Matrix<f64>>,
    _memory: Option<Reservation<'a>>,
}

/// Response-independent pieces of a block Hessian (see
/// [`Reference::prepare_block`]).
pub(crate) struct Prepared {
    gradient: Vec<[f64; 3]>,
    explicit: Vec<Explicit>,
    rhs: Vec<Rotation>,
    metric_vo: Vec<Rotation>,
    base: Matrix<f64>,
    mixed: Matrix<f64>,
    builds: usize,
}

struct Explicit {
    overlap: Matrix<f64>,
    fock: Matrix<f64>,
    metric: Matrix<f64>,
    transport: Matrix<f64>,
    metric_density: Matrix<f64>,
}

impl<'a> Reference<'a> {
    /// The analytic Hessian with all `3N` responses in one block solve.
    ///
    /// Defaults elsewhere are unchanged: [`Self::hessian`] remains the
    /// per-coordinate path.
    ///
    /// # Errors
    /// As [`Self::hessian`], plus block-solver refusals (stalled expansion,
    /// singular projection, exhausted rounds) and invalid frequency targets.
    pub fn hessian_block(&self, settings: &BlockSettings) -> Result<BlockHessian<'a>> {
        Ok(self.hessian_block_with(settings, None)?.0)
    }

    /// [`Self::hessian_block`] reusing mixed integrals of this same reference.
    pub(crate) fn hessian_block_with(
        &self,
        settings: &BlockSettings,
        cached: Option<&Matrix<f64>>,
    ) -> Result<(BlockHessian<'a>, Matrix<f64>)> {
        let prepared = self.prepare_block(cached)?;
        let hessian = self.solve_prepared(&prepared, settings)?;
        Ok((hessian, prepared.mixed))
    }

    /// Everything of the block Hessian that does not depend on the responses:
    /// explicit derivatives, the gradient, right-hand sides, metric blocks,
    /// mixed integrals and the zero-rotation Hessian. Solves at several
    /// tolerances share one preparation.
    #[allow(
        clippy::too_many_lines,
        reason = "one linear pipeline of explicit terms and right-hand sides"
    )]
    pub(crate) fn prepare_block(&self, cached: Option<&Matrix<f64>>) -> Result<Prepared> {
        self.ctx.check_cancelled()?;
        let _workspace = Reservation::new(self.ctx, super::WORKSPACE_BYTES)?;
        self.ctx
            .memory()
            .check(qemicore_ints::autodiff::second::WORKSPACE_BYTES)?;
        let atoms = self.mol.len();
        let count = 3 * atoms;
        let c = &self.state.coefficients;
        let ct = c.transpose();
        let n = c.rows();
        let occupied = self.state.n_occupied;
        let fmo = ct.matmul(&self.fock)?.matmul(c)?;
        let zero = Matrix::square(n);
        let (w, _) = weighted(c, &zero, &fmo, &zero, occupied);
        let problem = soscf::Rhf::new(self.ctx, &self.fock, c, occupied, &self.eri)?;
        crate::cphf::open_shell::stationary(&problem, [&self.fock; 2])?;
        let fock = FockBatch::new(self.ctx, &self.eri, n)?;
        // Explicit terms and the gradient, coordinate by coordinate.
        let mut gradient = vec![[0.; 3]; atoms];
        let mut explicit = Vec::with_capacity(count);
        for a in 0..count {
            self.ctx.check_cancelled()?;
            let terms = qemicore_ints::autodiff::response::assemble(
                self.ctx,
                self.mol,
                self.basis,
                &self.state.density,
                &seed(atoms, a),
            )?;
            super::super::consistent(&self.overlap, &terms.overlap)?;
            super::super::consistent(&self.fock, &terms.fock)?;
            let trace = crate::driver::trace_product;
            gradient[a / 3][a % 3] = terms.nuclear.derivative
                + 0.5
                    * (trace(&self.state.density, &terms.core_derivative)
                        + trace(&self.state.density, &terms.fock_derivative))
                - trace(&w, &terms.overlap_derivative);
            let metric = ct.matmul(&terms.overlap_derivative)?.matmul(c)?;
            let transport = soscf::scaled(&metric, -0.5);
            let metric_density = density_derivative(self.ctx, c, &c.matmul(&transport)?, occupied)?;
            explicit.push(Explicit {
                overlap: terms.overlap_derivative,
                fock: terms.fock_derivative,
                metric,
                transport,
                metric_density,
            });
        }
        // Right-hand sides from one batched metric-density build.
        let metric_g = fock.g(
            &explicit
                .iter()
                .map(|e| e.metric_density.clone())
                .collect::<Vec<_>>(),
            1.0,
        )?;
        let mut rhs = Vec::with_capacity(count);
        let mut metric_vo = Vec::with_capacity(count);
        let mut zero_relaxed = Vec::with_capacity(count);
        for (e, g) in explicit.iter().zip(&metric_g) {
            let total = e.fock.axpy(1., g)?;
            let s = &e.metric;
            let driving = ct
                .matmul(&total)?
                .matmul(c)?
                .axpy(-0.5, &s.matmul(&fmo)?.axpy(1., &fmo.matmul(s)?)?)?;
            rhs.push(vec![virtual_occupied(&driving, occupied, -4.0)]);
            metric_vo.push(vec![virtual_occupied(s, occupied, 1.0)]);
            // The relaxed contraction at κ = 0, for the affine Hessian.
            let mo_fock = ct
                .matmul(&total)?
                .matmul(c)?
                .axpy(1., &e.transport.transpose().matmul(&fmo)?)?
                .axpy(1., &fmo.matmul(&e.transport)?)?;
            let (_, dw) = weighted(c, &c.matmul(&e.transport)?, &fmo, &mo_fock, occupied);
            zero_relaxed.push((e.metric_density.clone(), dw));
        }
        // Mixed integrals do not depend on the responses: form them first so
        // the stopping rule can see the whole Hessian every round.
        let mixed = match cached {
            Some(m) if m.rows() == count && m.cols() == count => m.clone(),
            Some(_) => return Err(invalid("cached mixed integrals have the wrong shape")),
            None => self.mixed_integrals(&w)?,
        };
        let trace = crate::driver::trace_product;
        let mut base = Matrix::square(count);
        for (a, e) in explicit.iter().enumerate() {
            for (b, (density, dw)) in zero_relaxed.iter().enumerate() {
                base.set(
                    a,
                    b,
                    mixed.get(a, b) + trace(density, &e.fock) - trace(dw, &e.overlap),
                );
            }
        }
        Ok(Prepared {
            gradient,
            explicit,
            rhs,
            metric_vo,
            base,
            mixed,
            builds: fock.builds(),
        })
    }

    /// Solve and assemble on a preparation of this same reference.
    #[allow(
        clippy::too_many_lines,
        reason = "one linear pipeline: solve, finish, assemble"
    )]
    pub(crate) fn solve_prepared(
        &self,
        prepared: &Prepared,
        settings: &BlockSettings,
    ) -> Result<BlockHessian<'a>> {
        self.ctx.check_cancelled()?;
        let memory = Reservation::new(self.ctx, super::OUTPUT_BYTES)?;
        let _workspace = Reservation::new(self.ctx, super::WORKSPACE_BYTES)?;
        let Prepared {
            gradient,
            explicit,
            rhs,
            metric_vo,
            base,
            mixed,
            builds,
        } = prepared;
        let atoms = self.mol.len();
        let count = 3 * atoms;
        let c = &self.state.coefficients;
        let ct = c.transpose();
        let n = c.rows();
        let occupied = self.state.n_occupied;
        let fmo = ct.matmul(&self.fock)?.matmul(c)?;
        let operator = RhfBatch::new(self.ctx, &self.fock, c, occupied, &self.eri, 1.0)?;
        let fock = FockBatch::new(self.ctx, &self.eri, n)?;
        let linear = |solutions: &[Rotation], residuals: &[Rotation]| -> Result<Matrix<f64>> {
            affine_hessian(base, rhs, metric_vo, solutions, residuals)
        };
        let mut predicted = None;
        let started = std::time::Instant::now();
        let mut monitor = |progress: &block::Progress<'_>| -> Result<bool> {
            let Stopping::Frequency(target) = &settings.stopping else {
                return Ok(false);
            };
            if progress
                .relative
                .iter()
                .any(|&r| r > target.residual_ceiling)
            {
                return Ok(false);
            }
            let current = linear(progress.solutions, progress.residuals)?;
            let delta =
                block::first_order_error(progress.solutions, progress.residuals, metric_vo)?;
            let worst = block::frequency_figure(
                self.ctx,
                self.mol,
                &current,
                &delta,
                progress,
                settings.lowest_eigenvalue,
                target,
            )?;
            predicted = Some(worst);
            Ok(worst <= target.tolerance_cm)
        };
        if let Stopping::Frequency(target) = &settings.stopping
            && !(target.tolerance_cm.is_finite() && target.tolerance_cm > 0.0)
        {
            return Err(invalid("frequency tolerance must be positive"));
        }
        let solution = block::solve(
            self.ctx,
            &operator,
            rhs,
            settings.tolerance,
            settings.max_rounds,
            &mut monitor,
        )?;
        let solve_seconds = started.elapsed().as_secs_f64();
        // Finish: transported frames, relaxed densities, one batched build.
        let mut transports = Vec::with_capacity(count);
        let mut densities = Vec::with_capacity(count);
        for (e, kappa) in explicit.iter().zip(&solution.solutions) {
            let mut u = e.transport.clone();
            for a in occupied..n {
                for i in 0..occupied {
                    let value = kappa[0].get(a - occupied, i);
                    u.set(a, i, u.get(a, i) + value);
                    u.set(i, a, u.get(i, a) - value);
                }
            }
            densities.push(density_derivative(self.ctx, c, &c.matmul(&u)?, occupied)?);
            transports.push(u);
        }
        let relaxed_g = fock.g(&densities, 1.0)?;
        let mut directions = Vec::with_capacity(count);
        for (((e, u), density), g) in explicit
            .iter()
            .zip(&transports)
            .zip(&densities)
            .zip(&relaxed_g)
        {
            let total = e.fock.axpy(1., g)?;
            let mo_fock = ct
                .matmul(&total)?
                .matmul(c)?
                .axpy(1., &u.transpose().matmul(&fmo)?)?
                .axpy(1., &fmo.matmul(u)?)?;
            let (_, dw) = weighted(c, &c.matmul(u)?, &fmo, &mo_fock, occupied);
            directions.push(Direction {
                overlap: e.overlap.clone(),
                explicit_fock: e.fock.clone(),
                density: density.clone(),
                weighted_density: dw,
            });
        }
        let mut matrix = Matrix::square(count);
        let mut asymmetry = 0.0_f64;
        for a in 0..count {
            for b in 0..=a {
                let ab = mixed.get(a, b) + relaxation(&directions[a], &directions[b]);
                let ba = mixed.get(a, b) + relaxation(&directions[b], &directions[a]);
                if !ab.is_finite() || !ba.is_finite() {
                    return Err(invalid("nonfinite analytic nuclear Hessian"));
                }
                asymmetry = asymmetry.max((ab - ba).abs());
                let average = 0.5 * ab + 0.5 * ba;
                matrix.set(a, b, average);
                matrix.set(b, a, average);
            }
        }
        let affine = linear(&solution.solutions, &solution.residuals)?;
        let linear_consistency = max_difference(&matrix, &affine);
        let first_order =
            block::first_order_error(&solution.solutions, &solution.residuals, metric_vo)?;
        if settings.correct {
            matrix = matrix.axpy(-1., &first_order)?;
        }
        let remainder = settings
            .lowest_eigenvalue
            .map(|lambda| block::remainder_bound(&solution.residuals, lambda))
            .transpose()?;
        let translational_residual = block::translation_residual(&matrix, atoms)?;
        self.ctx.check_cancelled()?;
        if !asymmetry.is_finite() || gradient.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite analytic Hessian diagnostics"));
        }
        let retained = if settings.retain_densities {
            Some(Reservation::new(
                self.ctx,
                u64::try_from(count * n * n * 8).map_err(|_| invalid("size overflow"))?,
            )?)
        } else {
            None
        };
        Ok(BlockHessian {
            hessian: Hessian {
                matrix,
                gradient: gradient.clone(),
                asymmetry,
                translational_residual,
                iterations: vec![solution.rounds; count],
                residuals: solution.relative.clone(),
                _memory: memory,
            },
            report: Report {
                rounds: solution.rounds,
                products: solution.products,
                fock_builds: builds + fock.builds() + operator.fock().builds(),
                history: solution.history.clone(),
                stopped_early: solution.stopped_early,
                predicted_frequency_error_cm: predicted,
                linear_consistency,
                solve_seconds,
            },
            error: ResponseError {
                first_order,
                remainder,
                lowest_eigenvalue: settings.lowest_eigenvalue,
                ritz_lowest: solution.ritz_lowest,
                residual_norms: solution.residuals.iter().map(soscf::norm).collect(),
                corrected: settings.correct,
            },
            densities: if settings.retain_densities {
                densities
            } else {
                Vec::new()
            },
            _memory: retained,
        })
    }

    fn mixed_integrals(&self, w: &Matrix<f64>) -> Result<Matrix<f64>> {
        let atoms = self.mol.len();
        let count = 3 * atoms;
        let mut mixed = Matrix::square(count);
        for a in 0..count {
            for b in 0..=a {
                self.ctx.check_cancelled()?;
                let value = qemicore_ints::autodiff::second::rhf_lagrangian(
                    self.ctx,
                    self.mol,
                    self.basis,
                    &self.state.density,
                    w,
                    &seed(atoms, a),
                    &seed(atoms, b),
                )?
                .derivative
                .derivative;
                mixed.set(a, b, value);
                mixed.set(b, a, value);
            }
        }
        Ok(mixed)
    }
}

/// `factor · M_vo` of a square MO-basis matrix, rows virtual, columns occupied.
fn virtual_occupied(m: &Matrix<f64>, occupied: usize, factor: f64) -> Matrix<f64> {
    let n = m.rows();
    let mut block = Matrix::zeros(n - occupied, occupied);
    for a in occupied..n {
        for i in 0..occupied {
            block.set(a - occupied, i, factor * m.get(a, i));
        }
    }
    block
}

#[cfg(test)]
mod tests;
