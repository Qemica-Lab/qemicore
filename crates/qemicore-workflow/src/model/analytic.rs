//! Explicit analytic-angular model geometry surface and native optimization.
//!
//! Uses the same owned-definition checks and optimizer as the reference
//! surface, with radial-only settings/results. No physical ECP validation or
//! change to the reference surface's defaults is implied.

use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic};
use qemicore_mol::Molecule;
use qemicore_opt::{Constraint, Optimized, Settings};
use qemicore_scf::grad::autodiff::analytic_model::{self, ModelGradient};
use qemicore_tensor::workspace::Reservation;

pub mod wide;

/// Immutable native model definition with analytic-angular radial controls.
#[derive(Debug, Clone)]
pub struct Surface {
    definition: super::Definition,
    radial: analytic::DirectionalSettings,
}

/// Optimizer outcome and independently re-evaluated final native state.
#[derive(Debug)]
pub struct ModelOptimization {
    /// Includes restartable geometry even when the cycle ceiling is reached.
    pub optimization: Optimized,
    /// Exact final energy/gradient match, with radial-only reports.
    pub final_state: ModelGradient,
}

impl Surface {
    /// Capture atom-attached basis and model definitions after native validation.
    ///
    /// A zero-seed finest-mesh assembly checks occupation and domain bounds;
    /// this is not an SCF solve, stability test or physical parameter validation.
    ///
    /// # Errors
    /// Inherits native analytic model, cancellation and admission failures.
    /// Reserves 1 MiB of surface workspace plus temporary assembly workspaces.
    pub fn new(
        ctx: &Ctx,
        initial: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
        radial: analytic::DirectionalSettings,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        qemicore_ints::autodiff::validate(initial, basis)?;
        let _memory = Reservation::new(ctx, super::SURFACE_WORKSPACE_BYTES)?;
        let seed = vec![[0.; 3]; initial.len()];
        let terms =
            analytic::directional_terms_on_finest_mesh(ctx, initial, basis, sites, &seed, radial)?;
        let occupation = terms.hamiltonian.hamiltonian.occupation;
        if occupation.alpha == 0 || occupation.alpha != occupation.beta {
            return Err(super::invalid(
                "model RHF requires positive equal valence occupations",
            ));
        }
        ctx.check_cancelled()?;
        Ok(Self {
            definition: super::Definition::capture(initial, basis, sites),
            radial,
        })
    }

    /// Evaluate at new Bohr coordinates, preserving atom/basis/model identity.
    ///
    /// # Errors
    /// Refuses changed atoms/charge/spin, nonfinite geometry and any native
    /// domain, full-rank, refinement, SCF, cancellation or resource failure.
    /// Admits 1 MiB plus temporary gradient workspaces; returns no partial state.
    pub fn evaluate(&self, ctx: &Ctx, molecule: &Molecule) -> Result<ModelGradient> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, super::SURFACE_WORKSPACE_BYTES)?;
        let basis = self.definition.basis_at(molecule)?;
        analytic_model::gradient(ctx, molecule, &basis, &self.definition.sites(), self.radial)
    }

    /// Optimize using the shared native constrained RFO/BFGS driver.
    ///
    /// Re-evaluates the final geometry and requires exact energy/gradient
    /// identity. Inspect `optimization.converged`; a cycle ceiling is not
    /// success or proof of a minimum. Assumes a smooth fixed-rank branch.
    ///
    /// # Errors
    /// Inherits [`Self::evaluate`] failures and native optimizer/constraint
    /// refusals. Admits 4 MiB optimizer workspace plus surface/gradient work;
    /// limits cycles to 256 and constraints to 3N. No partial success on error.
    pub fn optimize(
        &self,
        ctx: &Ctx,
        start: &Molecule,
        settings: Settings,
        constraints: &[Constraint],
    ) -> Result<ModelOptimization> {
        let (optimization, final_state) =
            self.definition
                .optimize(ctx, start, settings, constraints, |ctx, geometry| {
                    self.evaluate(ctx, geometry)
                })?;
        Ok(ModelOptimization {
            optimization,
            final_state,
        })
    }
}

impl super::State for ModelGradient {
    fn energy(&self) -> f64 {
        self.reference.scf.energy_total
    }
    fn gradient(&self) -> &[[f64; 3]] {
        &self.gradient
    }
    fn into_energy_gradient(self) -> (f64, Vec<[f64; 3]>) {
        (self.reference.scf.energy_total, self.gradient)
    }
}

#[cfg(test)]
mod tests;
