//! Relaxed native shared-orbital valence Hessian with full physical Pulay response.
//! H_AB=L_AB|P,W + sum_s P_s,B:F_s,A,explicit - W_B:S_A.
//! The fixed-spin integral algebra is shared with UHF; orbital relaxation is ROHF.
use super::Reference;
use crate::model::response::hessian::{
    self as common, PairRefinement, plan, seed, translation_residual, validation,
};
use crate::model::response::{Settings as ReferenceSettings, invalid};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::{
    autodiff::second,
    relativistic::semilocal::{Site, analytic::extended::mixed},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub use common::{ExecutionPlan, Hessian, Settings, WORKSPACE_BYTES, WorkPlan};

/// Price a complete shared-orbital reference/Hessian before SCF or radial quadrature.
/// Counts every raw report, including zero corrections, using the common native
/// planner. Inputs are caller-owned; this is not a rank or convergence guarantee.
///
/// # Errors
/// Inherits shared-orbital occupation/domain, radial/mixed control, bounded planning
/// memory, checked sizing and cancellation refusals.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    reference_settings: ReferenceSettings,
    settings: Settings,
) -> Result<ExecutionPlan> {
    plan::for_family(ctx, mol, basis, sites, reference_settings, settings, false)
}

struct Direction {
    overlap: Matrix<f64>,
    explicit_fock: [Matrix<f64>; 2],
    density: [Matrix<f64>; 2],
    weighted_density: Matrix<f64>,
}

impl<'a> Reference<'a> {
    /// Reuse one model state for a full relaxed analytic ECP-ROHF Hessian.
    ///
    /// Runs 3N shared-orbital first responses and one mixed supplied-model contraction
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
        let stage = self.ctx.stage("model-rohf-hessian");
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
                density: response.relaxed.density,
                weighted_density: response.weighted_density,
            });
            self.ctx
                .child("model-rohf-hessian-response")
                .progress(Some(a as u64 + 1), None, None);
        }
        let p = [self.state.density_alpha(), self.state.density_beta()];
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
                self.ctx.child("model-rohf-hessian-pair").progress(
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

impl Reference<'_> {
    /// Price a complete Hessian while this shared-orbital reference stays charged.
    /// Includes all raw reports, compact responses and the maximum native kernel
    /// peak. Reference/caller inputs are additional; no response or SCF is run.
    ///
    /// # Errors
    /// Inherits native mixed planning, control validation, bounded planning
    /// memory and cancellation; the reference's first-order controls stay fixed.
    pub fn hessian_work_plan(&self, settings: Settings) -> Result<WorkPlan> {
        self.ctx.check_cancelled()?;
        let integrals = mixed::work_plan(
            self.ctx,
            self.mol,
            self.basis,
            self.sites,
            self.settings.envelope,
            self.mixed_settings(settings),
        )?;
        let coordinates = 3 * self.mol.len();
        let counts = self
            .state
            .model()
            .refinement
            .iter()
            .map(|r| r.value.terms.len());
        let result = plan::assemble(
            self.plan,
            integrals,
            coordinates,
            plan::output_bytes(coordinates, counts)?,
        )?;
        self.ctx.check_cancelled()?;
        Ok(result)
    }
}
fn relaxation(a: &Direction, b: &Direction) -> f64 {
    let trace = crate::driver::trace_product;
    trace(&b.density[0], &a.explicit_fock[0]) + trace(&b.density[1], &a.explicit_fock[1])
        - trace(&b.weighted_density, &a.overlap)
}
