//! Native UHF/ROHF model geometry surfaces and constrained optimization.
//!
//! Uses the explicit wider analytic-angular domain and immutable owned model
//! definitions. No production ECP registration or physical accuracy certificate.

use super::{Definition, SURFACE_WORKSPACE_BYTES, State as ModelState};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic::wide};
use qemicore_mol::Molecule;
use qemicore_opt::{Constraint, Optimized, Settings};
use qemicore_scf::{
    model::{Rohf, Uhf, gradient},
    rohf::Convention,
};
use qemicore_tensor::workspace::Reservation;

/// Explicit spin family; neither multiplicity nor geometry changes this choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Independent alpha/beta orbitals, with coupled-spin DIIS.
    Uhf,
    /// Shared orbitals and an explicit effective-Fock convention.
    Rohf(Convention),
}

/// Immutable atom-attached basis, model parameters and spin/radial controls.
#[derive(Debug, Clone)]
pub struct Surface {
    definition: Definition,
    radial: wide::DirectionalSettings,
    family: Family,
}

/// Native full gradient with a typed, retained caller-context reference.
///
/// ```compile_fail
/// use qemicore_common::ctx::Ctx;
/// use qemicore_mol::Molecule;
/// use qemicore_workflow::model::spin::{Surface, State};
/// fn escape(surface: &Surface, molecule: &Molecule) -> State<'static> {
///     let context = Ctx::new();
///     surface.evaluate(&context, molecule).unwrap()
/// }
/// ```
#[derive(Debug)]
pub enum State<'ctx> {
    /// UHF reference and physical spin-Lagrangian gradient.
    Uhf(gradient::Gradient<'ctx, Uhf<'ctx>>),
    /// ROHF reference and complete physical shared-orbital multiplier gradient.
    Rohf(gradient::Gradient<'ctx, Rohf<'ctx>>),
}

/// Restartable optimizer outcome with independently verified final state.
#[derive(Debug)]
pub struct Optimization<'ctx> {
    /// Inspect `converged`; reaching the cycle ceiling is not success.
    pub optimization: Optimized,
    /// Exact final energy/gradient match, borrowing the original caller context.
    pub final_state: State<'ctx>,
}

impl Surface {
    /// Capture a fixed model definition after native zero-seed mesh validation.
    /// This is not an SCF solve, rank/stability test or physical ECP validation.
    ///
    /// # Errors
    /// Inherits native wider-domain/refinement, cancellation and memory failures.
    /// Requires positive valence occupations alpha >= beta fitting the AO count.
    /// Admits 1 MiB surface workspace plus temporary native assembly workspaces.
    pub fn new(
        ctx: &Ctx,
        initial: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
        radial: wide::DirectionalSettings,
        family: Family,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        qemicore_ints::autodiff::validate(initial, basis)?;
        let _memory = Reservation::new(ctx, SURFACE_WORKSPACE_BYTES)?;
        let seed = vec![[0.; 3]; initial.len()];
        let terms =
            wide::directional_terms_on_finest_mesh(ctx, initial, basis, sites, &seed, radial)?;
        let occupation = terms.hamiltonian.hamiltonian.occupation;
        if occupation.alpha == 0
            || occupation.beta > occupation.alpha
            || occupation.alpha > basis.n_functions()
        {
            return Err(super::invalid(
                "positive model valence occupations alpha>=beta must fit the basis",
            ));
        }
        ctx.check_cancelled()?;
        Ok(Self {
            definition: Definition::capture(initial, basis, sites),
            radial,
            family,
        })
    }

    /// Spin family fixed at construction.
    #[must_use]
    pub fn family(&self) -> Family {
        self.family
    }

    /// Evaluate at new Bohr coordinates, moving only the captured AO centres.
    ///
    /// # Errors
    /// Refuses atom/order/charge/spin changes and propagates native model-gradient
    /// rank, density/frame, refinement, SCF, cancellation and admission failures.
    /// Returns no partial vector. Surface workspace is 1 MiB; the returned native
    /// state holds 16 MiB against `ctx`, with native temporary workspaces additional.
    pub fn evaluate<'ctx>(&self, ctx: &'ctx Ctx, molecule: &Molecule) -> Result<State<'ctx>> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, SURFACE_WORKSPACE_BYTES)?;
        let basis = self.definition.basis_at(molecule)?;
        let sites = self.definition.sites();
        match self.family {
            Family::Uhf => {
                gradient::uhf(ctx, molecule, &basis, &sites, self.radial).map(State::Uhf)
            }
            Family::Rohf(convention) => {
                gradient::rohf(ctx, molecule, &basis, &sites, self.radial, convention)
                    .map(State::Rohf)
            }
        }
    }

    /// Optimize with the shared native constrained RFO/BFGS driver.
    ///
    /// Each trial drops its borrowed gradient before returning owned values.
    /// Final reevaluation uses the original caller context (including telemetry)
    /// so the returned reservations cannot borrow a temporary optimizer child.
    /// Final energy/gradient identity is exact, not a tolerance check.
    ///
    /// # Errors
    /// Inherits evaluation and native optimizer/constraint failures, with no
    /// partial result on error. Allows at most 256 cycles and 3N constraints.
    /// Holds 4 MiB optimizer workspace through final verification, in addition
    /// to surface/native workspaces and 16 MiB returned state. Cycle-limited
    /// geometry is restartable with `converged=false`, not certified as a minimum.
    pub fn optimize<'ctx>(
        &self,
        ctx: &'ctx Ctx,
        start: &Molecule,
        settings: Settings,
        constraints: &[Constraint],
    ) -> Result<Optimization<'ctx>> {
        let (optimization, final_state) = self.definition.optimize_with(
            ctx,
            start,
            settings,
            constraints,
            |trial, geometry| Ok(self.evaluate(trial, geometry)?.into_energy_gradient()),
            |_child, geometry| self.evaluate(ctx, geometry),
        )?;
        Ok(Optimization {
            optimization,
            final_state,
        })
    }
}

impl State<'_> {
    /// Total model energy including effective-charge ion repulsion, in Ha.
    #[must_use]
    pub fn energy_total(&self) -> f64 {
        match self {
            Self::Uhf(g) => g.reference.energy_total(),
            Self::Rohf(g) => g.reference.energy_total(),
        }
    }
    /// Full atom/x-y-z Cartesian energy gradient in Ha/Bohr.
    #[must_use]
    pub fn gradient(&self) -> &[[f64; 3]] {
        match self {
            Self::Uhf(g) => &g.gradient,
            Self::Rohf(g) => &g.gradient,
        }
    }
    /// Forces in Ha/Bohr, exactly the negative gradient.
    #[must_use]
    pub fn forces(&self) -> Vec<[f64; 3]> {
        self.gradient().iter().map(|g| g.map(|x| -x)).collect()
    }
}

impl ModelState for State<'_> {
    fn energy(&self) -> f64 {
        self.energy_total()
    }
    fn gradient(&self) -> &[[f64; 3]] {
        self.gradient()
    }
    fn into_energy_gradient(self) -> (f64, Vec<[f64; 3]>) {
        match self {
            Self::Uhf(g) => (g.reference.energy_total(), g.gradient),
            Self::Rohf(g) => (g.reference.energy_total(), g.gradient),
        }
    }
}

#[cfg(test)]
mod tests;
