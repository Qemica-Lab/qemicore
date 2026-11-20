//! Explicit extended-envelope HF geometry surfaces and constrained optimization.
//! No physical ECP accuracy, stability or production registration is implied.

use super::{Definition, SURFACE_WORKSPACE_BYTES, State as ModelState};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic};
use qemicore_mol::Molecule;
use qemicore_opt::{Constraint, Optimized, Settings};
use qemicore_scf::{
    grad::autodiff::analytic_model::ModelGradient,
    model::extended::{Evaluation, gradient},
};
use qemicore_tensor::workspace::Reservation;

pub use qemicore_scf::model::extended::gradient::Settings as Controls;

/// Fixed native HF family; no automatic changes with geometry or multiplicity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Closed-shell restricted reference.
    Rhf,
    /// Independent spin orbitals with coupled-spin DIIS.
    Uhf,
    /// Shared orbitals with an explicit effective-Fock convention.
    Rohf(qemicore_scf::rohf::Convention),
}

/// Immutable atom-attached model, numerical envelope and HF controls.
#[derive(Debug, Clone)]
pub struct Surface {
    definition: Definition,
    controls: Controls,
    family: Family,
}

/// Native gradient payload. Spin variants retain caller-context admission.
///
/// ```compile_fail
/// use qemicore_common::ctx::Ctx;
/// use qemicore_mol::Molecule;
/// use qemicore_scf::model::extended::Evaluation;
/// use qemicore_workflow::model::extended::{Surface, State};
/// fn escape(surface: &Surface, molecule: &Molecule) -> Evaluation<State<'static>> {
///     let context = Ctx::new();
///     surface.evaluate(&context, molecule).unwrap()
/// }
/// ```
#[derive(Debug)]
pub enum State<'ctx> {
    /// Caller-owned restricted gradient and reference.
    Rhf(ModelGradient),
    /// Retained native spin gradient and reference.
    Spin(super::spin::State<'ctx>),
}

/// Restartable outcome and exact re-evaluated final state with its envelope.
#[derive(Debug)]
pub struct Optimization<'ctx> {
    /// Inspect `converged`; cycle exhaustion is not convergence or a minimum.
    pub optimization: Optimized,
    /// Verified state borrowing the original caller context where needed.
    pub final_state: Evaluation<State<'ctx>>,
}

impl Surface {
    /// Validate the fixed native domain and capture owned atom-attached inputs.
    /// Zero-seed finest-mesh validation is not an SCF or stability test.
    ///
    /// # Errors
    /// Propagates invalid controls, occupations, integral/refinement, cancellation
    /// and admission failures. Admits 1 MiB plus actual temporary integral work.
    pub fn new(
        ctx: &Ctx,
        initial: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
        controls: Controls,
        family: Family,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        controls.envelope.validate()?;
        qemicore_ints::autodiff::validate(initial, basis)?;
        let _memory = Reservation::new(ctx, SURFACE_WORKSPACE_BYTES)?;
        let seed = vec![[0.; 3]; initial.len()];
        let terms = analytic::extended::directional_terms_on_finest_mesh(
            ctx,
            initial,
            basis,
            sites,
            &seed,
            controls.envelope,
            controls.radial,
        )?;
        let occupation = terms.hamiltonian.hamiltonian.occupation;
        if occupation.alpha == 0
            || occupation.beta > occupation.alpha
            || occupation.alpha > basis.n_functions()
            || (family == Family::Rhf && occupation.alpha != occupation.beta)
        {
            return Err(super::invalid(
                "model occupations must fit the selected HF family and basis",
            ));
        }
        ctx.check_cancelled()?;
        Ok(Self {
            definition: Definition::capture(initial, basis, sites),
            controls,
            family,
        })
    }

    /// Fixed family selected at construction.
    #[must_use]
    pub fn family(&self) -> Family {
        self.family
    }

    /// Explicit fixed coverage and independent value/derivative controls.
    #[must_use]
    pub fn controls(&self) -> Controls {
        self.controls
    }

    /// Rebuild only AO centres at new same-identity Bohr coordinates.
    ///
    /// # Errors
    /// Refuses identity/domain/rank changes, failed convergence and native errors.
    /// Spin outputs retain 16 MiB through drop; RHF outputs are caller-owned.
    /// Surface and scalar-sized integral workspaces are additional; no partial result.
    pub fn evaluate<'ctx>(
        &self,
        ctx: &'ctx Ctx,
        molecule: &Molecule,
    ) -> Result<Evaluation<State<'ctx>>> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, SURFACE_WORKSPACE_BYTES)?;
        let basis = self.definition.basis_at(molecule)?;
        let sites = self.definition.sites();
        let result = match self.family {
            Family::Rhf => {
                State::Rhf(gradient::rhf(ctx, molecule, &basis, &sites, self.controls)?.result)
            }
            Family::Uhf => State::Spin(super::spin::State::Uhf(
                gradient::uhf(ctx, molecule, &basis, &sites, self.controls)?.result,
            )),
            Family::Rohf(convention) => State::Spin(super::spin::State::Rohf(
                gradient::rohf(ctx, molecule, &basis, &sites, self.controls, convention)?.result,
            )),
        };
        Ok(Evaluation {
            envelope: self.controls.envelope,
            result,
        })
    }

    /// Optimize with native constraints and exact final energy/gradient checks.
    /// Keeps the envelope fixed through every trial and final reevaluation.
    ///
    /// # Errors
    /// Inherits evaluation failures and native optimizer guards (at most 256
    /// cycles and 3N constraints). Holds 4 MiB optimizer scratch plus evaluation
    /// work; no partial success on errors or silently widened trial domains.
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
            |trial, geometry| {
                Ok(self
                    .evaluate(trial, geometry)?
                    .result
                    .into_energy_gradient())
            },
            |_child, geometry| self.evaluate(ctx, geometry),
        )?;
        Ok(Optimization {
            optimization,
            final_state,
        })
    }
}

impl State<'_> {
    /// Total model energy including effective-ion repulsion, in Hartree.
    #[must_use]
    pub fn energy_total(&self) -> f64 {
        match self {
            Self::Rhf(g) => g.reference.scf.energy_total,
            Self::Spin(g) => g.energy_total(),
        }
    }
    /// Cartesian energy gradient in Ha/Bohr, atom then x/y/z order.
    #[must_use]
    pub fn gradient(&self) -> &[[f64; 3]] {
        match self {
            Self::Rhf(g) => &g.gradient,
            Self::Spin(g) => g.gradient(),
        }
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
            Self::Rhf(g) => g.into_energy_gradient(),
            Self::Spin(g) => g.into_energy_gradient(),
        }
    }
}
impl ModelState for Evaluation<State<'_>> {
    fn energy(&self) -> f64 {
        self.result.energy_total()
    }
    fn gradient(&self) -> &[[f64; 3]] {
        self.result.gradient()
    }
    fn into_energy_gradient(self) -> (f64, Vec<[f64; 3]>) {
        self.result.into_energy_gradient()
    }
}
