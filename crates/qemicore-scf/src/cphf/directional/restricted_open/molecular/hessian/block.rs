//! The native ROHF nuclear Hessian with all `3N` shared-orbital responses in
//! one block solve.
//!
//! The three-block shared rotation (closed/open, closed/virtual,
//! open/virtual) and its right-hand sides are those of
//! [`crate::cphf::directional::restricted_open::solve`]; the operator is the
//! full shared-rotation [`crate::soscf::Rohf`] Hessian, applied one vector at
//! a time (no batched form exists for its two spin builds), and the assembly is
//! [`Reference::hessian`]'s. The block subspace still saves products.
//!
//! The residual error identity is simpler here than for RHF/UHF: the ROHF
//! Lagrange multiplier `M = sym(Σ_s F_s,MO n_s)` keeps *every* row of the
//! occupied columns, virtual rows included, so the assembled gradient is the
//! symmetric-transport derivative even at nonstationary orbitals and no
//! metric correction arises: `H̃_AB − H_AB = κ_Aᵀ r_B + O(r²)`. In a shared
//! Galerkin subspace `κ_Aᵀ r_B` vanishes, so the block ROHF Hessian's error is
//! second order in the residuals. The affine-consistency diagnostic checks
//! this on every run.

use super::{
    Direction, Hessian, Reference, invalid, mo_multiplier, relaxation, seed, weighted_derivative,
};
use crate::cphf::block::{
    self, Batch, BlockSettings, FockBatch, Report, ResponseError, Stopping, affine_hessian,
    max_difference,
};
use crate::cphf::directional::unrestricted::density_derivative;
use crate::driver::trace_product;
use crate::soscf::{self, Rotation, SecondOrder};
use qemicore_common::Result;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// A block-solved ROHF Hessian with its cost and residual error estimate.
#[derive(Debug)]
pub struct BlockHessian<'a> {
    /// The Hessian; `iterations` hold the block rounds for every coordinate.
    pub hessian: Hessian<'a>,
    /// Cost and consistency diagnostics.
    pub report: Report,
    /// Residual-derived error estimate.
    pub error: ResponseError,
    /// Spin-summed relaxed AO density derivatives, when retained.
    pub densities: Vec<Matrix<f64>>,
}

/// Any second-order problem as a (sequential) batch operator.
struct Sequential<'p>(&'p dyn SecondOrder);

impl Batch for Sequential<'_> {
    fn apply(&self, vectors: &[Rotation]) -> Result<Vec<Rotation>> {
        vectors.iter().map(|v| self.0.hessian_vector(v)).collect()
    }
    fn diagonal(&self) -> Rotation {
        self.0.preconditioner()
    }
}

impl<'a> Reference<'a> {
    /// The analytic ROHF Hessian with all responses in one block solve.
    ///
    /// # Errors
    /// As [`Self::hessian`], plus block-solver refusals and invalid targets.
    #[allow(
        clippy::too_many_lines,
        reason = "one linear pipeline: explicit terms, solve, finish, assemble"
    )]
    pub fn hessian_block(&self, settings: &BlockSettings) -> Result<BlockHessian<'a>> {
        self.ctx.check_cancelled()?;
        let memory = Reservation::new(self.ctx, super::OUTPUT_BYTES)?;
        let _workspace = Reservation::new(self.ctx, super::WORKSPACE_BYTES)?;
        self.ctx
            .memory()
            .check(qemicore_ints::autodiff::second::WORKSPACE_BYTES)?;
        if let Stopping::Frequency(target) = &settings.stopping
            && !(target.tolerance_cm.is_finite() && target.tolerance_cm > 0.0)
        {
            return Err(invalid("frequency tolerance must be positive"));
        }
        let atoms = self.mol.len();
        let count = 3 * atoms;
        let densities = [&self.state.density_alpha, &self.state.density_beta];
        let c = &self.state.coefficients;
        let ct = c.transpose();
        let n = c.rows();
        let [alpha, beta] = [self.state.occupation.alpha, self.state.occupation.beta];
        let fmo = [
            ct.matmul(&self.fock[0])?.matmul(c)?,
            ct.matmul(&self.fock[1])?.matmul(c)?,
        ];
        let multiplier = mo_multiplier(&fmo, self.state.occupation)?;
        let problem =
            soscf::Rohf::new(self.ctx, self.fock.each_ref(), c, [alpha, beta], &self.eri)?;
        crate::cphf::open_shell::stationary(&problem, self.fock.each_ref())?;
        let fock = FockBatch::new(self.ctx, &self.eri, n)?;
        let spin_fock = |pairs: &[[Matrix<f64>; 2]]| -> Result<Vec<[Matrix<f64>; 2]>> {
            let flat: Vec<Matrix<f64>> = pairs.iter().flat_map(|p| p.iter().cloned()).collect();
            fock.jk(&flat)?
                .chunks(2)
                .map(|jk| {
                    let [(ja, ka), (jb, kb)] = jk else {
                        return Err(invalid("batched build lost a spin channel"));
                    };
                    let j = ja.axpy(1., jb)?;
                    Ok([j.axpy(-1., ka)?, j.axpy(-1., kb)?])
                })
                .collect()
        };
        let spaces = [
            (beta..alpha, 0..beta),
            (alpha..n, 0..beta),
            (alpha..n, beta..alpha),
        ];
        let mut gradient = vec![[0.; 3]; atoms];
        let mut explicit = Vec::with_capacity(count);
        let mut transports = Vec::with_capacity(count);
        let mut metric_densities = Vec::with_capacity(count);
        for a in 0..count {
            self.ctx.check_cancelled()?;
            let terms = qemicore_ints::autodiff::response::unrestricted::assemble(
                self.ctx,
                self.mol,
                self.basis,
                densities,
                &seed(atoms, a),
            )?;
            super::super::consistent(&self.overlap, &terms.overlap)?;
            for spin in 0..2 {
                super::super::consistent(&self.fock[spin], &terms.fock[spin])?;
            }
            let mut derivative =
                terms.nuclear.derivative - trace_product(&self.weighted, &terms.overlap_derivative);
            for (spin, p) in densities.into_iter().enumerate() {
                derivative += 0.5
                    * (trace_product(p, &terms.core_derivative)
                        + trace_product(p, &terms.fock_derivative[spin]));
            }
            gradient[a / 3][a % 3] = derivative;
            let s = ct.matmul(&terms.overlap_derivative)?.matmul(c)?;
            let u = soscf::scaled(&s, -0.5);
            let metric_c = c.matmul(&u)?;
            metric_densities.push([
                density_derivative(self.ctx, c, &metric_c, alpha)?,
                density_derivative(self.ctx, c, &metric_c, beta)?,
            ]);
            let [fa, fb] = terms.fock_derivative;
            explicit.push((terms.overlap_derivative, [fa, fb], s));
            transports.push(u);
        }
        let metric_g = spin_fock(&metric_densities)?;
        let mut rhs = Vec::with_capacity(count);
        let mut zero = Vec::with_capacity(count);
        for (((_, f, s), u), (g, dp)) in explicit
            .iter()
            .zip(&transports)
            .zip(metric_g.iter().zip(&metric_densities))
        {
            let drive = |spin: usize| -> Result<Matrix<f64>> {
                ct.matmul(&f[spin].axpy(1., &g[spin])?)?.matmul(c)?.axpy(
                    -0.5,
                    &s.matmul(&fmo[spin])?.axpy(1., &fmo[spin].matmul(s)?)?,
                )
            };
            let d = [drive(0)?, drive(1)?];
            let mut blocks = Vec::with_capacity(3);
            for (index, (rows, cols)) in spaces.iter().enumerate() {
                let mut values = Matrix::zeros(rows.len(), cols.len());
                for (i, row) in rows.clone().enumerate() {
                    for (j, col) in cols.clone().enumerate() {
                        let value = match index {
                            0 => d[1].get(row, col),
                            1 => d[0].get(row, col) + d[1].get(row, col),
                            _ => d[0].get(row, col),
                        };
                        values.set(i, j, -2. * value);
                    }
                }
                blocks.push(values);
            }
            rhs.push(blocks);
            // Zero-rotation relaxed contraction inputs: metric transport only.
            let fock = [f[0].axpy(1., &g[0])?, f[1].axpy(1., &g[1])?];
            let mo = |spin: usize| -> Result<Matrix<f64>> {
                ct.matmul(&fock[spin])?
                    .matmul(c)?
                    .axpy(1., &u.transpose().matmul(&fmo[spin])?)?
                    .axpy(1., &fmo[spin].matmul(u)?)
            };
            let dm = mo_multiplier(&[mo(0)?, mo(1)?], self.state.occupation)?;
            let dw = weighted_derivative(c, &c.matmul(u)?, &multiplier, &dm)?;
            zero.push((dp.clone(), dw));
        }
        let metric: Vec<Rotation> = rhs.iter().map(soscf::zeros_like).collect();
        let mut mixed = Matrix::square(count);
        for a in 0..count {
            for b in 0..=a {
                self.ctx.check_cancelled()?;
                let value = qemicore_ints::autodiff::second::uhf_lagrangian(
                    self.ctx,
                    self.mol,
                    self.basis,
                    densities,
                    &self.weighted,
                    &seed(atoms, a),
                    &seed(atoms, b),
                )?
                .derivative
                .derivative;
                mixed.set(a, b, value);
                mixed.set(b, a, value);
            }
        }
        let mut base = Matrix::square(count);
        for (b, (dp, dw)) in zero.iter().enumerate() {
            for (a, (overlap, f, _)) in explicit.iter().enumerate() {
                base.set(
                    a,
                    b,
                    mixed.get(a, b) + trace_product(&dp[0], &f[0]) + trace_product(&dp[1], &f[1])
                        - trace_product(dw, overlap),
                );
            }
        }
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
            let current =
                affine_hessian(&base, &rhs, &metric, progress.solutions, progress.residuals)?;
            let delta = block::first_order_error(progress.solutions, progress.residuals, &metric)?;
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
        let solution = block::solve(
            self.ctx,
            &Sequential(&problem),
            &rhs,
            settings.tolerance,
            settings.max_rounds,
            &mut monitor,
        )?;
        let solve_seconds = started.elapsed().as_secs_f64();
        let mut frames = Vec::with_capacity(count);
        let mut relaxed_densities = Vec::with_capacity(count);
        for (mut u, k) in transports.into_iter().zip(&solution.solutions) {
            for (index, (rows, cols)) in spaces.iter().enumerate() {
                for (i, row) in rows.clone().enumerate() {
                    for (j, col) in cols.clone().enumerate() {
                        let value = k[index].get(i, j);
                        u.set(row, col, u.get(row, col) + value);
                        u.set(col, row, u.get(col, row) - value);
                    }
                }
            }
            let dc = c.matmul(&u)?;
            relaxed_densities.push([
                density_derivative(self.ctx, c, &dc, alpha)?,
                density_derivative(self.ctx, c, &dc, beta)?,
            ]);
            frames.push((u, dc));
        }
        let induced = spin_fock(&relaxed_densities)?;
        let mut directions = Vec::with_capacity(count);
        let mut summed = Vec::new();
        for ((((overlap, f, _), (u, dc)), dp), g) in explicit
            .iter()
            .zip(&frames)
            .zip(&relaxed_densities)
            .zip(&induced)
        {
            let total = [f[0].axpy(1., &g[0])?, f[1].axpy(1., &g[1])?];
            let mo = |spin: usize| -> Result<Matrix<f64>> {
                ct.matmul(&total[spin])?
                    .matmul(c)?
                    .axpy(1., &u.transpose().matmul(&fmo[spin])?)?
                    .axpy(1., &fmo[spin].matmul(u)?)
            };
            let dm = mo_multiplier(&[mo(0)?, mo(1)?], self.state.occupation)?;
            let dw = weighted_derivative(c, dc, &multiplier, &dm)?;
            if settings.retain_densities {
                summed.push(dp[0].axpy(1., &dp[1])?);
            }
            directions.push(Direction {
                overlap: overlap.clone(),
                explicit_fock: f.clone(),
                density: dp.clone(),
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
                    return Err(invalid("nonfinite analytic ROHF nuclear Hessian"));
                }
                asymmetry = asymmetry.max((ab - ba).abs());
                let average = 0.5 * ab + 0.5 * ba;
                matrix.set(a, b, average);
                matrix.set(b, a, average);
            }
        }
        let affine = affine_hessian(
            &base,
            &rhs,
            &metric,
            &solution.solutions,
            &solution.residuals,
        )?;
        let linear_consistency = max_difference(&matrix, &affine);
        let first_order =
            block::first_order_error(&solution.solutions, &solution.residuals, &metric)?;
        if settings.correct {
            matrix = matrix.axpy(-1., &first_order)?;
        }
        let remainder = settings
            .lowest_eigenvalue
            .map(|lambda| block::remainder_bound(&solution.residuals, lambda))
            .transpose()?;
        let translational_residual = block::translation_residual(&matrix, atoms)?;
        if !asymmetry.is_finite() || gradient.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite analytic ROHF Hessian diagnostics"));
        }
        Ok(BlockHessian {
            hessian: Hessian {
                matrix,
                gradient,
                asymmetry,
                translational_residual,
                iterations: vec![solution.rounds; count],
                residuals: solution.relative.clone(),
                _memory: memory,
            },
            report: Report {
                rounds: solution.rounds,
                products: solution.products,
                fock_builds: solution.products + fock.builds() / 2,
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
            densities: summed,
        })
    }
}

#[cfg(test)]
mod tests;
