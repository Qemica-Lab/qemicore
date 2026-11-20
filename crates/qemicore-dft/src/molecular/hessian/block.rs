//! The native RKS/UKS nuclear Hessian with all `3N` coupled responses in one
//! block solve, and the Hessian error its residuals imply.
//!
//! Same assembly as [`Reference::hessian`] — explicit integral and XC
//! curvature, plus `Σ_σ P_σ,B:F_σ,A − W_B:S_A` from the relaxed responses,
//! both orders measured and averaged — but the responses come from
//! [`qemicore_scf::cpks::directional::block::solve_block`] instead of one
//! GMRES per coordinate. The residual-to-error identity and the affine form of
//! the relaxed Hessian are derived in
//! [`qemicore_scf::cphf::directional::molecular::hessian::block`]; Kohn–Sham
//! changes only the factors (one electron per spin orbital, `2F'^σ = −r^σ`),
//! and the exchange–correlation kernel enters the orbital Jacobian, which is
//! symmetric for this unscreened native integrator. The per-coordinate path
//! stays the default; this is opt-in.

use super::{
    Direction, Hessian, Reference, invalid, relaxation, seed, weighted, weighted_derivative,
};
use crate::molecular::{consistent, integrals};
use qemicore_common::{Result, units::Length};
use qemicore_scf::cphf::block::{
    self, BlockSettings, Report, ResponseError, Stopping, affine_hessian, max_difference,
};
use qemicore_scf::cpks::directional::{
    self as cpks,
    block::{Controls, Setup, solve_block},
};
use qemicore_scf::driver::trace_product;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// A block-solved KS Hessian with its cost and residual error estimate.
#[derive(Debug)]
pub struct BlockHessian<'a> {
    /// The Hessian with the per-coordinate path's diagnostics; `iterations`
    /// hold the block rounds for every coordinate.
    pub hessian: Hessian<'a>,
    /// Cost and consistency diagnostics.
    pub report: Report,
    /// Residual-derived error estimate.
    pub error: ResponseError,
    /// Spin-summed relaxed AO density derivatives, when retained.
    pub densities: Vec<Matrix<f64>>,
}

struct Explicit {
    overlap: Matrix<f64>,
    fock: [Matrix<f64>; 2],
}

impl<'a> Reference<'a> {
    /// The analytic KS Hessian with all responses in one block solve.
    ///
    /// # Errors
    /// As [`Self::hessian`], plus block-solver refusals and invalid targets.
    pub fn hessian_block(&self, settings: &BlockSettings) -> Result<BlockHessian<'a>> {
        Ok(self.hessian_block_with(settings, None)?.0)
    }

    /// [`Self::hessian_block`] reusing this reference's explicit mixed
    /// curvature (integral plus XC, row `A` column `B`), which does not depend
    /// on the responses.
    ///
    /// # Errors
    /// As [`Self::hessian_block`], plus a wrongly shaped cache.
    #[allow(
        clippy::too_many_lines,
        reason = "one linear pipeline: explicit terms, solve, finish, assemble"
    )]
    pub fn hessian_block_with(
        &self,
        settings: &BlockSettings,
        cached: Option<&Matrix<f64>>,
    ) -> Result<(BlockHessian<'a>, Matrix<f64>)> {
        self.ctx.check_cancelled()?;
        self.ctx.memory().check(self.hessian_workspace_bytes()?)?;
        let memory = Reservation::new(self.ctx, super::OUTPUT_BYTES)?;
        let _workspace = Reservation::new(self.ctx, super::WORKSPACE_BYTES)?;
        if let Stopping::Frequency(target) = &settings.stopping
            && !(target.tolerance_cm.is_finite() && target.tolerance_cm > 0.0)
        {
            return Err(invalid("frequency tolerance must be positive"));
        }
        let atoms = self.mol.len();
        let count = 3 * atoms;
        let closed = self.scf.spin() == crate::molecular::Spin::Restricted;
        let channels = self.scf.channels();
        let densities = channels.map(|s| &s.density);
        let reference = self.scf.response_reference();
        let focks = reference.fock;
        let w = weighted(densities[0], focks[0])?.axpy(1., &weighted(densities[1], focks[1])?)?;
        let mut gradient = vec![[0.; 3]; atoms];
        let mut explicit = Vec::with_capacity(count);
        for a in 0..count {
            let (e, derivative) = self.explicit(&seed(atoms, a))?;
            gradient[a / 3][a % 3] = derivative;
            explicit.push(e);
        }
        let mixed = match cached {
            Some(m) if m.rows() == count && m.cols() == count => m.clone(),
            Some(_) => return Err(invalid("cached mixed curvature has the wrong shape")),
            None => self.explicit_curvature(densities, &w)?,
        };
        let solver_reference = if closed {
            cpks::Reference {
                overlap: reference.overlap,
                fock: [reference.fock[0]; 2],
                coefficients: [reference.coefficients[0]; 2],
                occupied: [reference.occupied[0]; 2],
                repulsion: reference.repulsion,
            }
        } else {
            reference
        };
        let perturbations: Vec<cpks::Perturbation<'_>> = explicit
            .iter()
            .map(|e| cpks::Perturbation {
                overlap: &e.overlap,
                fock_explicit: if closed {
                    [&e.fock[0], &e.fock[0]]
                } else {
                    e.fock.each_ref()
                },
            })
            .collect();
        let weighted_of = |dp: [&Matrix<f64>; 2], df: [&Matrix<f64>; 2]| -> Result<Matrix<f64>> {
            weighted_derivative(densities[0], focks[0], dp[0], df[0])?.axpy(
                1.,
                &weighted_derivative(densities[1], focks[1], dp[1], df[1])?,
            )
        };
        let base_of = |zero: &[[cpks::Channel; 2]]| -> Result<Matrix<f64>> {
            let mut base = Matrix::square(count);
            let mut relaxed = Vec::with_capacity(count);
            for z in zero {
                relaxed.push((
                    [&z[0].density, &z[1].density],
                    weighted_of([&z[0].density, &z[1].density], [&z[0].fock, &z[1].fock])?,
                ));
            }
            for (a, e) in explicit.iter().enumerate() {
                for (b, (density, dw)) in relaxed.iter().enumerate() {
                    base.set(
                        a,
                        b,
                        mixed.get(a, b)
                            + trace_product(density[0], &e.fock[0])
                            + trace_product(density[1], &e.fock[1])
                            - trace_product(dw, &e.overlap),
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
            solver_reference,
            &perturbations,
            Some(self.xc.integrator()),
            closed,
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
        for (e, response) in explicit.iter().zip(&solved.responses) {
            let spin = &response.spin;
            let dw = weighted_of(
                [&spin[0].density, &spin[1].density],
                [&spin[0].fock, &spin[1].fock],
            )?;
            if settings.retain_densities {
                summed.push(spin[0].density.axpy(1., &spin[1].density)?);
            }
            directions.push(Direction {
                overlap: e.overlap.clone(),
                explicit_fock: e.fock.clone(),
                density: [spin[0].density.clone(), spin[1].density.clone()],
                weighted_density: dw,
            });
        }
        let mut matrix = Matrix::square(count);
        let mut asymmetry = 0_f64;
        for a in 0..count {
            for b in 0..=a {
                let ab = mixed.get(a, b) + relaxation(&directions[a], &directions[b]);
                let ba = mixed.get(b, a) + relaxation(&directions[b], &directions[a]);
                if !ab.is_finite() || !ba.is_finite() {
                    return Err(invalid("nonfinite analytic KS nuclear Hessian"));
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
            return Err(invalid("nonfinite analytic KS Hessian diagnostics"));
        }
        Ok((
            BlockHessian {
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
                    residual_norms: solution
                        .residuals
                        .iter()
                        .map(qemicore_scf::soscf::norm)
                        .collect(),
                    corrected: settings.correct,
                },
                densities: summed,
            },
            mixed,
        ))
    }

    /// Explicit fixed-density derivatives of one direction and the energy
    /// derivative, exactly as [`Self::directional`] forms them before its solve.
    fn explicit(&self, direction: &[[f64; 3]]) -> Result<(Explicit, f64)> {
        self.ctx.check_cancelled()?;
        let channels = self.scf.channels();
        let density = channels.map(|s| &s.density);
        let explicit = integrals::assemble_hybrid(
            self.ctx,
            self.mol,
            self.basis,
            density,
            direction,
            self.scf.exact_exchange(),
        )?;
        let reference = self.scf.response_reference();
        consistent(reference.overlap, &explicit.overlap)?;
        consistent(self.scf.core(), &explicit.core)?;
        let closed = self.scf.spin() == crate::molecular::Spin::Restricted;
        let u: Vec<_> = direction.iter().map(|v| v.map(Length::bohr)).collect();
        let xc = if closed {
            self.xc.response_closed(self.ctx, density[0], &u)?
        } else {
            self.xc.response(self.ctx, density, &u)?
        };
        let fock = [
            explicit.fock_derivative[0].axpy(1., xc.potential.alpha())?,
            explicit.fock_derivative[1].axpy(1., xc.potential.beta())?,
        ];
        let mut energy_derivative = explicit.nuclear.derivative + xc.energy_derivative;
        for (s, p) in density.into_iter().enumerate() {
            let w = p.matmul(reference.fock[s])?.matmul(p)?;
            energy_derivative += 0.5
                * (trace_product(p, &explicit.core_derivative)
                    + trace_product(p, &explicit.fock_derivative[s]))
                - trace_product(&w, &explicit.overlap_derivative);
        }
        if !energy_derivative.is_finite() {
            return Err(invalid("nonfinite nuclear energy derivative"));
        }
        Ok((
            Explicit {
                overlap: explicit.overlap_derivative,
                fock,
            },
            energy_derivative,
        ))
    }

    /// Integral plus XC fixed-density curvature, both orders (row A, column B).
    fn explicit_curvature(
        &self,
        densities: [&Matrix<f64>; 2],
        w: &Matrix<f64>,
    ) -> Result<Matrix<f64>> {
        let xc = self.second_order()?;
        let atoms = self.mol.len();
        let count = 3 * atoms;
        let mut matrix = Matrix::square(count);
        for a in 0..count {
            let first = seed(atoms, a);
            let u: Vec<_> = first.iter().map(|v| v.map(Length::bohr)).collect();
            for b in 0..=a {
                self.ctx.check_cancelled()?;
                let second = seed(atoms, b);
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
                matrix.set(a, b, integral + xc_ab);
                matrix.set(b, a, integral + xc_ba);
            }
        }
        Ok(matrix)
    }
}

#[cfg(test)]
mod tests;
