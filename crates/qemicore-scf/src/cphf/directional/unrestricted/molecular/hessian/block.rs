//! The native UHF nuclear Hessian with all `3N` coupled-spin responses in one
//! block solve.
//!
//! The assembly is [`Reference::hessian`]'s; the responses come from
//! [`crate::cpks::directional::block::solve_block`] without an
//! exchange–correlation kernel (full exchange). The residual error estimate
//! and the affine relaxed Hessian follow
//! [`crate::cphf::directional::molecular::hessian::block`] with the
//! one-electron-per-orbital factors.

use super::{
    Direction, Hessian, Reference, invalid, relaxation, seed, weighted, weighted_derivative,
};
use crate::cphf::block::{
    self, BlockSettings, Report, ResponseError, Stopping, affine_hessian, max_difference,
};
use crate::cpks::directional::{
    self as cpks,
    block::{Controls, Setup, solve_block},
};
use crate::driver::trace_product;
use crate::soscf;
use qemicore_common::Result;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// A block-solved UHF Hessian with its cost and residual error estimate.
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

impl<'a> Reference<'a> {
    /// The analytic UHF Hessian with all responses in one block solve.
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
        let densities = [&self.state.alpha.density, &self.state.beta.density];
        let w = weighted(densities[0], &self.fock[0])?
            .axpy(1., &weighted(densities[1], &self.fock[1])?)?;
        let mut gradient = vec![[0.; 3]; atoms];
        let mut explicit = Vec::with_capacity(count);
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
            let mut derivative = terms.nuclear.derivative;
            for (spin, p) in densities.into_iter().enumerate() {
                let wp = p.matmul(&self.fock[spin])?.matmul(p)?;
                derivative += 0.5
                    * (trace_product(p, &terms.core_derivative)
                        + trace_product(p, &terms.fock_derivative[spin]))
                    - trace_product(&wp, &terms.overlap_derivative);
            }
            gradient[a / 3][a % 3] = derivative;
            let [fa, fb] = terms.fock_derivative;
            explicit.push((terms.overlap_derivative, [fa, fb]));
        }
        let mut mixed = Matrix::square(count);
        for a in 0..count {
            for b in 0..=a {
                self.ctx.check_cancelled()?;
                let value = qemicore_ints::autodiff::second::uhf_lagrangian(
                    self.ctx,
                    self.mol,
                    self.basis,
                    densities,
                    &w,
                    &seed(atoms, a),
                    &seed(atoms, b),
                )?
                .derivative
                .derivative;
                mixed.set(a, b, value);
                mixed.set(b, a, value);
            }
        }
        let reference = cpks::Reference {
            overlap: &self.overlap,
            fock: self.fock.each_ref(),
            coefficients: [
                &self.state.alpha.coefficients,
                &self.state.beta.coefficients,
            ],
            occupied: [self.state.alpha.n_occupied, self.state.beta.n_occupied],
            repulsion: &self.eri,
        };
        let perturbations: Vec<cpks::Perturbation<'_>> = explicit
            .iter()
            .map(|(overlap, fock)| cpks::Perturbation {
                overlap,
                fock_explicit: fock.each_ref(),
            })
            .collect();
        let weighted_of = |dp: [&Matrix<f64>; 2], df: [&Matrix<f64>; 2]| -> Result<Matrix<f64>> {
            weighted_derivative(densities[0], &self.fock[0], dp[0], df[0])?.axpy(
                1.,
                &weighted_derivative(densities[1], &self.fock[1], dp[1], df[1])?,
            )
        };
        let base_of = |zero: &[[cpks::Channel; 2]]| -> Result<Matrix<f64>> {
            let mut base = Matrix::square(count);
            for (b, z) in zero.iter().enumerate() {
                let dw = weighted_of([&z[0].density, &z[1].density], [&z[0].fock, &z[1].fock])?;
                for (a, (overlap, fock)) in explicit.iter().enumerate() {
                    base.set(
                        a,
                        b,
                        mixed.get(a, b)
                            + trace_product(&z[0].density, &fock[0])
                            + trace_product(&z[1].density, &fock[1])
                            - trace_product(&dw, overlap),
                    );
                }
            }
            Ok(base)
        };
        let mut base_cache: Option<Matrix<f64>> = None;
        let mut predicted = None;
        let started = std::time::Instant::now();
        let mut monitor = |setup: &Setup<'_>, progress: &block::Progress<'_>| -> Result<bool> {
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
            if base_cache.is_none() {
                base_cache = Some(base_of(setup.zero)?);
            }
            let base = base_cache.as_ref().ok_or_else(|| invalid("missing base"))?;
            let current = affine_hessian(
                base,
                setup.rhs,
                setup.metric,
                progress.solutions,
                progress.residuals,
            )?;
            let delta =
                block::first_order_error(progress.solutions, progress.residuals, setup.metric)?;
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
        let solved = solve_block(
            self.ctx,
            reference,
            &perturbations,
            None,
            false,
            Controls {
                tolerance: settings.tolerance,
                max_rounds: settings.max_rounds,
            },
            &mut monitor,
        )?;
        let solve_seconds = started.elapsed().as_secs_f64();
        let base = match base_cache {
            Some(base) => base,
            None => base_of(&solved.zero)?,
        };
        let mut directions = Vec::with_capacity(count);
        let mut summed = Vec::new();
        for ((overlap, fock), response) in explicit.iter().zip(&solved.responses) {
            let spin = &response.spin;
            let dw = weighted_of(
                [&spin[0].density, &spin[1].density],
                [&spin[0].fock, &spin[1].fock],
            )?;
            if settings.retain_densities {
                summed.push(spin[0].density.axpy(1., &spin[1].density)?);
            }
            directions.push(Direction {
                overlap: overlap.clone(),
                explicit_fock: fock.clone(),
                density: [spin[0].density.clone(), spin[1].density.clone()],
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
                    return Err(invalid("nonfinite analytic UHF nuclear Hessian"));
                }
                asymmetry = asymmetry.max((ab - ba).abs());
                let average = 0.5 * ab + 0.5 * ba;
                matrix.set(a, b, average);
                matrix.set(b, a, average);
            }
        }
        let solution = &solved.solution;
        let affine = affine_hessian(
            &base,
            &solved.rhs,
            &solved.metric,
            &solution.solutions,
            &solution.residuals,
        )?;
        let linear_consistency = max_difference(&matrix, &affine);
        let first_order =
            block::first_order_error(&solution.solutions, &solution.residuals, &solved.metric)?;
        if settings.correct {
            matrix = matrix.axpy(-1., &first_order)?;
        }
        let remainder = settings
            .lowest_eigenvalue
            .map(|lambda| block::remainder_bound(&solution.residuals, lambda))
            .transpose()?;
        let translational_residual = block::translation_residual(&matrix, atoms)?;
        if !asymmetry.is_finite() || gradient.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite analytic UHF Hessian diagnostics"));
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
                fock_builds: solved.response_builds,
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
