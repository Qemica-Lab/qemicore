use super::super::{self as response, BasisSet, Ctx, Molecule, Site, Spin, analytic};
use super::{
    MixedContribution, Reference, Result, Settings, WORKSPACE_BYTES, invalid, mixed, second,
};
use crate::model::response::hessian::plan::output_bytes;

/// Pre-SCF construction and complete retained-reference Hessian admission.
#[derive(Debug, Clone, Copy)]
pub struct ExecutionPlan {
    /// Native KS reference and first-direction requirements.
    pub reference: response::WorkPlan,
    /// Additional Hessian quote, including actual mixed callback workspace.
    pub hessian: WorkPlan,
    /// Maximum construction and retained-native-reference-plus-Hessian peak.
    /// Persistent contribution storage and caller inputs are additional.
    pub required_bytes: u64,
}

/// Complete additional Hessian admission beyond the live reference.
#[derive(Debug, Clone, Copy)]
pub struct WorkPlan {
    /// Cartesian response count, atom-major x/y/z.
    pub coordinates: usize,
    /// Unordered mixed pairs including diagonal.
    pub pairs: usize,
    /// Actual scalar-priced mixed integral workspace and first-order identity.
    pub mixed_integrals: mixed::WorkPlan,
    /// Captured callback quote, independently parent-funded for each call.
    pub mixed_contribution_bytes: u64,
    /// Retained matrix, gradient, diagnostics and every raw radial term report.
    pub output_bytes: u64,
    /// Output plus compact direction storage and largest kernel/callback peak.
    pub additional_bytes: u64,
}

/// Price before SCF, without integral construction or contribution evaluation.
/// Supplied callback quotes must describe the actual retained object.
/// # Errors
/// Inherits native reference/mixed domains, threshold/size/memory/cancellation guards.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    reference_settings: response::Settings,
    spin: Spin,
    settings: Settings,
    kernel_bytes: u64,
    mixed_contribution_bytes: u64,
) -> Result<ExecutionPlan> {
    let reference = response::work_plan(
        ctx,
        mol,
        basis,
        sites,
        reference_settings,
        spin,
        kernel_bytes,
    )?;
    let integrals = mixed::work_plan(
        ctx,
        mol,
        basis,
        sites,
        reference_settings.ks.model.envelope,
        mixed::Settings {
            first: analytic::DirectionalSettings {
                value: reference_settings.ks.model.radial(),
                derivative_tolerance: reference_settings.derivative_tolerance,
            },
            mixed_tolerance: settings.mixed_tolerance,
        },
    )?;
    let counts = sites
        .iter()
        .map(|s| {
            s.potential
                .channels()
                .iter()
                .map(|c| c.corrections().len())
                .sum()
        })
        .filter(|&n| n != 0);
    let coordinates = 3 * mol.len();
    let hessian = assemble(
        reference,
        integrals,
        coordinates,
        output_bytes(coordinates, counts)?,
        mixed_contribution_bytes,
    )?;
    let retained = add(response::REFERENCE_BYTES, reference.native.ks.result_bytes)?;
    let required_bytes = reference
        .construction_bytes
        .max(add(retained, hessian.additional_bytes)?);
    ctx.check_cancelled()?;
    Ok(ExecutionPlan {
        reference,
        hessian,
        required_bytes,
    })
}

impl<C: MixedContribution> Reference<'_, C> {
    /// Plan on the actual retained model, without response or mixed evaluation.
    /// # Errors
    /// Refuses unsupported contribution curvature, changed metadata, invalid
    /// mixed controls, overflow, planning-memory exhaustion or cancellation.
    pub fn hessian_work_plan(&self, settings: Settings) -> Result<WorkPlan> {
        self.ctx.check_cancelled()?;
        if super::adapter::metadata(&self.contribution)? != self.state.contribution()
            || self.contribution.response_workspace_bytes()? != self.plan.kernel_bytes
        {
            return Err(invalid(
                "retained contribution metadata or kernel quote changed",
            ));
        }
        let integrals = mixed::work_plan(
            self.ctx,
            self.mol,
            self.basis,
            self.sites,
            self.settings.ks.model.envelope,
            self.mixed_settings(settings),
        )?;
        let coordinates = 3 * self.mol.len();
        let counts = self
            .state
            .model()
            .refinement
            .iter()
            .map(|r| r.value.terms.len());
        let plan = assemble(
            self.plan,
            integrals,
            coordinates,
            output_bytes(coordinates, counts)?,
            self.contribution.mixed_workspace_bytes()?,
        )?;
        self.ctx.check_cancelled()?;
        Ok(plan)
    }
}

fn assemble(
    reference: response::WorkPlan,
    mixed_integrals: mixed::WorkPlan,
    coordinates: usize,
    output_bytes: u64,
    mixed_contribution_bytes: u64,
) -> Result<WorkPlan> {
    if mixed_contribution_bytes == 0 {
        return Err(invalid(
            "mixed contribution workspace quota must be positive",
        ));
    }
    if mixed_integrals.first != reference.native.ks.integrals {
        return Err(invalid(
            "mixed planner changed the retained first-order domain or mesh",
        ));
    }
    // Two ordered callback evaluations can leave escaped context owners. Price
    // both quotas; further arbitrary retained allocations still face live checks.
    let callbacks = add(mixed_contribution_bytes, mixed_contribution_bytes)?;
    let peak = reference
        .directional_bytes
        .max(mixed_integrals.memory_bytes)
        .max(second::MODEL_WORKSPACE_BYTES)
        .max(callbacks);
    let additional_bytes = add(add(output_bytes, WORKSPACE_BYTES)?, peak)?;
    Ok(WorkPlan {
        coordinates,
        pairs: coordinates * (coordinates + 1) / 2,
        mixed_integrals,
        mixed_contribution_bytes,
        output_bytes,
        additional_bytes,
    })
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("KS Hessian admission overflow"))
}
