//! Relaxed valence UHF Cartesian Hessian on one fixed native model reference.
//! H_AB=L_AB|P,W + sum_s P_s,B:F_s,explicit,A - W_B:S_A.
use super::{Reference, analytic, invalid};
use qemicore_common::Result;
use qemicore_ints::autodiff::second;
use qemicore_tensor::{dense::Matrix, reduce::sum, workspace::Reservation};

use analytic::extended::mixed;
pub(in crate::model) mod plan;
pub(in crate::model) mod validation;
pub use plan::{ExecutionPlan, WorkPlan, work_plan};

/// Compact first-response matrices and bounded mixed-operator intermediates.
pub const WORKSPACE_BYTES: u64 = 16 << 20;

/// Independent mixed radial threshold; all first-order controls stay fixed.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Net AND raw-term mixed comparison tolerance, Ha/Bohr², in `[1e-13,1e-6]`.
    pub mixed_tolerance: f64,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            mixed_tolerance: 1e-10,
        }
    }
}

/// Actual four-channel radial evidence for one unordered Cartesian pair.
#[derive(Debug)]
pub struct PairRefinement {
    /// Atom-major x/y/z coordinates `[a,b]`, with b<=a.
    pub coordinates: [usize; 2],
    /// One report per active ECP site, in atom order; local-only sites are absent.
    pub sites: Vec<mixed::Refinement>,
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
    pub(in crate::model::response) _memory: Reservation<'a>,
}

struct Direction {
    overlap: Matrix<f64>,
    explicit_fock: [Matrix<f64>; 2],
    density: [Matrix<f64>; 2],
    weighted_density: Matrix<f64>,
}

impl<'a> Reference<'a> {
    /// Reuse one model state for a full relaxed analytic ECP-UHF Hessian.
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
        let stage = self.ctx.stage("model-uhf-hessian");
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
                explicit_fock: response.explicit.fock_derivative,
                density: response.relaxed.spin.map(|s| s.density),
                weighted_density: response.weighted_density,
            });
            self.ctx
                .child("model-uhf-hessian-response")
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
                    self.settings.envelope,
                    self.mixed_settings(settings),
                )?;
                validation::identity(
                    self.state.model(),
                    &terms,
                    [&directional_refinement[a], &directional_refinement[b]],
                )?;
                let explicit = second::uhf_model_lagrangian(
                    self.ctx,
                    self.mol,
                    self.basis,
                    p,
                    &self.weighted,
                    [&seeds[0], &seeds[1]],
                    &terms.hamiltonian,
                )?;
                let energy = explicit.value.value
                    + crate::driver::trace_product(&self.weighted, &self.overlap);
                let de = (energy - self.state.energy_total()).abs();
                let dg = (explicit.value.derivative - gradient[a / 3][a % 3])
                    .abs()
                    .max((explicit.derivative.value - gradient[b / 3][b % 3]).abs());
                if !de.is_finite() || !dg.is_finite() || de > 1e-8 || dg > 1e-8 {
                    return Err(invalid(
                        "mixed model channels do not reconstruct reference energy/gradient",
                    ));
                }
                energy_consistency_change = energy_consistency_change.max(de);
                gradient_consistency_change = gradient_consistency_change.max(dg);
                let ab =
                    explicit.derivative.derivative + relaxation(&directions[a], &directions[b]);
                let ba =
                    explicit.derivative.derivative + relaxation(&directions[b], &directions[a]);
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
                self.ctx.child("model-uhf-hessian-pair").progress(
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
            first: self.settings.radial,
            mixed_tolerance: settings.mixed_tolerance,
        }
    }
}

pub(in crate::model) fn seed(atoms: usize, coordinate: usize) -> Vec<[f64; 3]> {
    let mut out = vec![[0.; 3]; atoms];
    out[coordinate / 3][coordinate % 3] = 1.;
    out
}
fn relaxation(a: &Direction, b: &Direction) -> f64 {
    let trace = crate::driver::trace_product;
    trace(&b.density[0], &a.explicit_fock[0]) + trace(&b.density[1], &a.explicit_fock[1])
        - trace(&b.weighted_density, &a.overlap)
}
pub(in crate::model) fn translation_residual(matrix: &Matrix<f64>, atoms: usize) -> Result<f64> {
    let mut largest = 0.0_f64;
    for row in 0..matrix.rows() {
        for axis in 0..3 {
            let terms: Vec<_> = (0..atoms)
                .map(|atom| matrix.get(row, 3 * atom + axis))
                .collect();
            let residual = sum(&terms).abs();
            if !residual.is_finite() {
                return Err(invalid("nonfinite model Hessian translation sum"));
            }
            largest = largest.max(residual);
        }
    }
    Ok(largest)
}
