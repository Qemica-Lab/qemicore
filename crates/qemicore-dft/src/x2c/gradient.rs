//! Native stationary X2C KS gradients on the auxiliary two-component density.
//! The actual SCF functional object and grid remain alive through differentiation.
use super::{DftState, NuclearModel, Settings, Spin, WorkPlan};
use crate::{functional::Functional, grid::GridSettings};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_scf::x2c::gradient::{self as native, Contribution, Gradient};
use qemicore_tensor::workspace::Reservation;

pub use native::KS_CONVENTION as CONVENTION;

/// Matching converged KS reference and complete Cartesian nuclear gradient.
#[derive(Debug)]
pub struct State<'ctx> {
    /// Same energy and diagnostics as the corresponding energy-only call.
    pub reference: DftState<'ctx>,
    /// Includes decoupling, scaled exchange, XC basis/grid and Pulay response.
    pub gradient: Gradient,
}

/// Additional conservative admission beyond the ordinary DFT work plan.
/// Covers 32-byte value/gradient and 48-byte Hessian tables per point/function,
/// extra per-allocation checks, scratch and the native decoupling derivative.
/// The plan must come from the bounded native X2C DFT planner.
#[must_use]
pub fn additional_bytes(plan: &WorkPlan) -> u64 {
    // Bounded to 128 atoms, 90 radial points, degree 41 and 32 AOs by the
    // parent planner; saturating arithmetic refuses hostile supplied plans.
    (plan.max_points as u64)
        .saturating_mul(plan.native.original_functions as u64)
        .saturating_mul(160)
        .saturating_add(2 << 20)
        .saturating_add(native::WORKSPACE_BYTES)
}

/// Solve and differentiate native RKS/UKS with point or explicit Gaussian nuclei.
///
/// Fixed contractions, exponents and radii; the SCF's actual functional and
/// quadrature supply XC basis, moving-grid-point and Becke-weight derivatives.
/// Derivatives assume a smooth stationary branch and unchanged grid membership.
/// XC/density and two-electron picture change are not added; neither numerical
/// residuals nor the energy budget certify physical gradient accuracy.
///
/// # Errors
/// Requires the native 32-atom/AO, s/p/d, 12-primitives/shell derivative domain
/// and the ordinary native KS controls. Refuses failed SCF/response, memory,
/// cancellation and nonfinite/mismatched reference data, with no partial result.
pub fn run_with_nuclei<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
    functional: Box<dyn Functional>,
    grid: GridSettings,
    nuclei: &NuclearModel,
) -> Result<State<'ctx>> {
    ctx.check_cancelled()?;
    native::validate_domain(mol, basis)?;
    let plan = super::work_plan_with_nuclei(ctx, mol, basis, settings, spin, grid, nuclei)?;
    ctx.memory()
        .check(plan.memory_bytes.saturating_add(additional_bytes(&plan)))?;
    let (reference, gradient) = super::with_reference(
        ctx,
        mol,
        basis,
        settings,
        spin,
        functional,
        grid,
        nuclei,
        |state, contribution| {
            let xc = {
                let table_bytes = (plan.max_points * basis.n_functions() * 80) as u64 + (1 << 20);
                let _tables = Reservation::new(ctx, table_bytes)?;
                contribution
                    .gradient_terms(
                        ctx,
                        basis,
                        &state.state.alpha().density,
                        &state.state.beta().density,
                    )?
                    .total()
            };
            native::contributed(
                ctx,
                mol,
                basis,
                &state.state,
                Contribution {
                    energy: state.xc_energy,
                    gradient: &xc,
                },
            )
        },
    )?;
    Ok(State {
        reference,
        gradient,
    })
}

#[cfg(test)]
mod tests;
