//! Retained contributed valence KS Hessian on one actual finest-mesh reference.
//! Fixed-density mixed XC/contribution curvature and relaxed CPKS enter once.
use super::{NuclearContribution, Reference, analytic, invalid};
use crate::finite_basis::contributed::adapter;
use crate::model::response::hessian::{seed, translation_residual, validation};
use qemicore_common::Result;
use qemicore_ints::autodiff::second;
use qemicore_tensor::dual::HyperDual;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

use analytic::extended::mixed;
mod plan;
pub use plan::{ExecutionPlan, WorkPlan, work_plan};

/// Compact first-response matrices and bounded mixed-operator intermediates.
pub const WORKSPACE_BYTES: u64 = 16 << 20;

pub use crate::model::response::hessian::{PairRefinement, Settings};

/// Actual retained contribution's explicit fixed-density second-order energy.
/// Metadata, parameters and variational consistency must remain immutable.
/// The supplied context is an independently parent-funded callback quota.
pub trait MixedContribution: NuclearContribution {
    /// Positive additional callback quota, excluding caller-owned storage.
    /// # Errors
    /// Refuses unsupported second-order preparation or size overflow.
    fn mixed_workspace_bytes(&self) -> Result<u64>;

    /// Energy, both nuclear first derivatives and mixed curvature at fixed AO P.
    /// HyperDual channels are (value, first, second, mixed), without factorials.
    /// # Errors
    /// Propagates unsupported domains, invalid data, memory and cancellation.
    fn mixed_energy(
        &self,
        ctx: &qemicore_common::ctx::Ctx,
        density: [&Matrix<f64>; 2],
        directions: [&[[f64; 3]]; 2],
    ) -> Result<HyperDual>;
}

/// Relaxed model energy Hessian, not an all-electron result or frequency job.
#[derive(Debug)]
pub struct Hessian<'a> {
    /// Symmetric atom-major Cartesian matrix in Ha/Bohr².
    pub matrix: Matrix<f64>,
    /// Energy gradient on the same stationary finest-mesh reference, Ha/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Largest difference between ordered relaxation contractions before averaging.
    pub asymmetry: f64,
    /// Largest Cartesian translation row sum after averaging.
    pub translational_residual: f64,
    /// Per-Cartesian-direction coupled solve iteration counts.
    pub iterations: Vec<usize>,
    /// Corresponding recurrence residuals, not global stability certificates.
    pub residuals: Vec<f64>,
    /// Independent value/first radial comparisons for every Cartesian direction.
    pub directional_refinement: Vec<Vec<analytic::Refinement>>,
    /// All mixed-pair value/first/mixed net AND raw-term comparisons.
    pub refinement: Vec<PairRefinement>,
    /// Largest mixed-Lagrangian value/reference energy discrepancy, Ha.
    pub energy_consistency_change: f64,
    /// Largest mixed-Lagrangian first/reference gradient discrepancy, Ha/Bohr.
    pub gradient_consistency_change: f64,
    /// Actual mixed radial control; reference first-order settings are unchanged.
    pub settings: Settings,
    /// Complete additional admission, excluding the live reference/caller inputs.
    pub work_plan: WorkPlan,
    _memory: Reservation<'a>,
}

struct Direction {
    overlap: Matrix<f64>,
    explicit_fock: [Matrix<f64>; 2],
    density: [Matrix<f64>; 2],
    weighted_density: Matrix<f64>,
}

impl<'a, C: MixedContribution> Reference<'a, C> {
    /// Reuse one model state for a full relaxed analytic valence KS Hessian.
    ///
    /// Runs 3N coupled first responses and one mixed supplied-model contraction
    /// per unordered Cartesian pair, without further SCF or finite differences.
    /// Fixed full rank, occupations, basis/model topology, mesh and a smooth
    /// stationary branch are required; no stability/physical-accuracy guarantee.
    /// All raw radial reports and response/consistency diagnostics are retained.
    ///
    /// # Errors
    /// Inherits response/mixed domain, convergence, memory and cancellation
    /// failures. Refuses model/value/first-report identity mismatches, nonfinite
    /// channels and energy/gradient reconstruction discrepancies above 1e-8.
    /// No partial Hessian escapes; all failed output/scratch owners refund.
    #[allow(clippy::too_many_lines)]
    pub fn hessian(&self, settings: Settings) -> Result<Hessian<'a>> {
        let work_plan = self.hessian_work_plan(settings)?;
        self.ctx.memory().check(work_plan.additional_bytes)?;
        let memory = Reservation::new(self.ctx, work_plan.output_bytes)?;
        let _scratch = Reservation::new(self.ctx, WORKSPACE_BYTES)?;
        let stage = self.ctx.stage("model-ks-hessian");
        self.ctx.check_cancelled()?;
        let count = work_plan.coordinates;
        let mut gradient = vec![[0.; 3]; self.mol.len()];
        let mut iterations = Vec::with_capacity(count);
        let mut residuals = Vec::with_capacity(count);
        let mut directional_refinement = Vec::with_capacity(count);
        let mut directions = Vec::with_capacity(count);
        for a in 0..count {
            self.ctx.check_cancelled()?;
            let response = self.directional(&seed(self.mol.len(), a))?;
            gradient[a / 3][a % 3] = response.energy_derivative;
            iterations.push(response.relaxed.iterations);
            residuals.push(response.relaxed.residual);
            directional_refinement.push(response.refinement);
            directions.push(Direction {
                overlap: response.explicit.overlap_derivative,
                explicit_fock: response.fock_explicit,
                density: response.relaxed.spin.map(|s| s.density),
                weighted_density: response.weighted_density,
            });
            self.ctx
                .child("model-ks-hessian-response")
                .progress(Some(a as u64 + 1), None, None);
        }
        let p = [&self.state.alpha().density, &self.state.beta().density];
        let mut matrix = Matrix::square(count);
        let mut refinement = Vec::with_capacity(work_plan.pairs);
        let mut asymmetry = 0.0_f64;
        let mut energy_consistency_change = 0.0_f64;
        let mut gradient_consistency_change = 0.0_f64;
        for a in 0..count {
            for b in 0..=a {
                self.ctx.check_cancelled()?;
                let seeds = [seed(self.mol.len(), a), seed(self.mol.len(), b)];
                let terms = mixed::terms(
                    self.ctx,
                    self.mol,
                    self.basis,
                    self.sites,
                    [&seeds[0], &seeds[1]],
                    self.settings.ks.model.envelope,
                    self.mixed_settings(settings),
                )?;
                validation::identity(
                    self.state.model(),
                    &terms,
                    [&directional_refinement[a], &directional_refinement[b]],
                )?;
                let explicit = second::hybrid_model_lagrangian(
                    self.ctx,
                    self.mol,
                    self.basis,
                    &qemicore_ints::autodiff::stationary::Weights {
                        alpha: p[0],
                        beta: p[1],
                        weighted: &self.weighted,
                    },
                    [&seeds[0], &seeds[1]],
                    &terms.hamiltonian,
                    self.state.contribution().exact_exchange,
                )?;
                let xc_ab = self.mixed_contribution(
                    p,
                    [&seeds[0], &seeds[1]],
                    work_plan.mixed_contribution_bytes,
                )?;
                let xc_ba = if a == b {
                    xc_ab
                } else {
                    self.mixed_contribution(
                        p,
                        [&seeds[1], &seeds[0]],
                        work_plan.mixed_contribution_bytes,
                    )?
                };
                for xc in [xc_ab, swap(xc_ba)] {
                    let energy = explicit.value.value
                        + xc.value.value
                        + crate::driver::trace_product(&self.weighted, &self.overlap);
                    let de = (energy - self.state.energy_total()).abs();
                    let dg = (explicit.value.derivative + xc.value.derivative
                        - gradient[a / 3][a % 3])
                        .abs()
                        .max(
                            (explicit.derivative.value + xc.derivative.value
                                - gradient[b / 3][b % 3])
                                .abs(),
                        );
                    if !de.is_finite() || !dg.is_finite() || de > 1e-8 || dg > 1e-8 {
                        return Err(invalid(
                            "mixed KS channels do not reconstruct reference energy/gradient",
                        ));
                    }
                    energy_consistency_change = energy_consistency_change.max(de);
                    gradient_consistency_change = gradient_consistency_change.max(dg);
                }
                let ab = explicit.derivative.derivative
                    + xc_ab.derivative.derivative
                    + relaxation(&directions[a], &directions[b]);
                let ba = explicit.derivative.derivative
                    + xc_ba.derivative.derivative
                    + relaxation(&directions[b], &directions[a]);
                if !ab.is_finite() || !ba.is_finite() {
                    return Err(invalid("nonfinite relaxed model Hessian"));
                }
                asymmetry = asymmetry.max((ab - ba).abs());
                let average = 0.5 * ab + 0.5 * ba;
                matrix.set(a, b, average);
                matrix.set(b, a, average);
                refinement.push(PairRefinement {
                    coordinates: [a, b],
                    sites: terms.refinement,
                });
                self.ctx.child("model-ks-hessian-pair").progress(
                    Some(refinement.len() as u64),
                    None,
                    None,
                );
            }
        }
        let translational_residual = translation_residual(&matrix, self.mol.len())?;
        drop(stage);
        self.ctx.check_cancelled()?;
        if !asymmetry.is_finite()
            || gradient.iter().flatten().any(|x| !x.is_finite())
            || residuals.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("nonfinite model Hessian diagnostics"));
        }
        Ok(Hessian {
            matrix,
            gradient,
            asymmetry,
            translational_residual,
            iterations,
            residuals,
            directional_refinement,
            refinement,
            energy_consistency_change,
            gradient_consistency_change,
            settings,
            work_plan,
            _memory: memory,
        })
    }

    fn mixed_settings(&self, settings: Settings) -> mixed::Settings {
        mixed::Settings {
            first: analytic::DirectionalSettings {
                value: self.settings.ks.model.radial(),
                derivative_tolerance: self.settings.derivative_tolerance,
            },
            mixed_tolerance: settings.mixed_tolerance,
        }
    }
    fn mixed_contribution(
        &self,
        p: [&Matrix<f64>; 2],
        directions: [&[[f64; 3]]; 2],
        quote: u64,
    ) -> Result<HyperDual> {
        let check = || {
            self.ctx.check_cancelled()?;
            if adapter::metadata(&self.contribution)? != self.state.contribution()
                || self.contribution.response_workspace_bytes()? != self.plan.kernel_bytes
                || self.contribution.mixed_workspace_bytes()? != quote
            {
                return Err(invalid(
                    "retained mixed contribution metadata or workspace changed",
                ));
            }
            Ok(())
        };
        check()?;
        let local = self
            .ctx
            .child("model-ks-hessian/contribution")
            .reserve_memory(quote)?;
        let value = self.contribution.mixed_energy(&local, p, directions)?;
        check()?;
        if [
            value.value.value,
            value.value.derivative,
            value.derivative.value,
            value.derivative.derivative,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err(invalid("nonfinite mixed contribution energy channel"));
        }
        Ok(value)
    }
}

fn relaxation(a: &Direction, b: &Direction) -> f64 {
    let trace = crate::driver::trace_product;
    trace(&b.density[0], &a.explicit_fock[0]) + trace(&b.density[1], &a.explicit_fock[1])
        - trace(&b.weighted_density, &a.overlap)
}
fn swap(mut value: HyperDual) -> HyperDual {
    std::mem::swap(&mut value.value.derivative, &mut value.derivative.value);
    value
}
