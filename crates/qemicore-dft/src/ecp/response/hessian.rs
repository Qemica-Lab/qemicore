//! Actual-functional/grid preparation and native valence KS Hessian composition.
use super::{
    BasisSet, Ctx, Functional, GridSettings, Molecule, Reference, Result, Settings, Site, Spin,
    WorkPlan, native,
};
use crate::{basis_eval::third, grid::becke};
pub use native::hessian::{Hessian, Settings as HessianSettings};

/// Complete physical-grid/native pre-SCF Hessian admission.
#[derive(Debug, Clone, Copy)]
pub struct ExecutionPlan {
    /// Explicit second-order functional/grid/reference construction.
    pub reference: WorkPlan,
    /// Additional native Hessian quote including the mixed-XC callback.
    pub hessian: native::hessian::WorkPlan,
    /// Maximum complete construction or retained-reference Hessian peak.
    pub memory_bytes: u64,
}

/// Conservative second-order table/reference plan, independent of functional metadata.
/// No grid, radial integration, functional evaluation or SCF is performed.
/// # Errors
/// Inherits first-order domain, planning-memory/cancellation and checked sizing.
pub fn reference_work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    controls: Settings,
    spin: Spin,
    grid: GridSettings,
) -> Result<WorkPlan> {
    let mut plan = super::work_plan(ctx, mol, basis, sites, controls, spin, grid)?;
    let n = basis.n_functions();
    let p = plan.max_points;
    let lda = (48 * (n * p) as u64).max(1 << 20);
    let storage = third::output_bytes(n, p)?.max(lda);
    let sampling = (16 * 1024 * p.div_ceil(256) as u64).max(1 << 20);
    let construction = third::workspace_bytes(n, p)?.max(add(lda, sampling)?);
    plan.xc_storage_bytes = add(plan.xc_storage_bytes, storage)?;
    plan.construction_bytes = add(plan.construction_bytes, construction)?;
    plan.response_bytes = add(plan.response_bytes, storage)?;
    plan.memory_bytes = plan.construction_bytes.max(plan.response_bytes);
    plan.second_order = true;
    ctx.check_cancelled()?;
    Ok(plan)
}

/// Plan complete Hessian execution before second-order construction and SCF.
/// # Errors
/// Inherits native mixed-domain/threshold and molecular table/admission guards.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    controls: Settings,
    spin: Spin,
    grid: GridSettings,
    settings: HessianSettings,
) -> Result<ExecutionPlan> {
    let reference = reference_work_plan(ctx, mol, basis, sites, controls, spin, grid)?;
    // Under the validated 32-atom/AO domain the streamed XC scratch has a
    // one-MiB floor plus the separately source-priced mixed Becke workspace.
    let mixed = add(1 << 20, becke::mixed::workspace_bytes(mol.len())?)?;
    let native = native::hessian::work_plan(
        ctx,
        mol,
        basis,
        sites,
        reference.settings,
        spin,
        settings,
        reference.native.kernel_bytes,
        mixed,
    )?;
    let memory_bytes = reference
        .construction_bytes
        .max(add(reference.xc_storage_bytes, native.required_bytes)?);
    Ok(ExecutionPlan {
        reference,
        hessian: native.hessian,
        memory_bytes,
    })
}

impl<'a> Reference<'a> {
    /// Explicitly retain second-order spatial tables on the same owned functional/grid.
    /// Ordinary construction and first-response storage are unchanged.
    /// # Errors
    /// Inherits first-order construction and second-order table guards.
    pub fn new_second_order(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        sites: &'a [Site<'a>],
        controls: Settings,
        spin: Spin,
        functional: Box<dyn Functional>,
        grid: GridSettings,
    ) -> Result<Self> {
        let plan = reference_work_plan(ctx, mol, basis, sites, controls, spin, grid)?;
        Self::build(ctx, mol, basis, sites, &plan, spin, functional)
    }
    /// Additional complete Hessian admission while actual XC/native owners remain live.
    /// # Errors
    /// Refuses first-order-only preparation and native mixed-domain/control failures.
    pub fn hessian_work_plan(
        &self,
        settings: HessianSettings,
    ) -> Result<native::hessian::WorkPlan> {
        self.native.hessian_work_plan(settings)
    }
    /// Relaxed paired RKS/UKS Hessian with actual XC curvature and physical Pulay response.
    /// No additional SCF, finite differences, core reconstruction or physical accuracy claim.
    /// # Errors
    /// Refuses first-order-only preparation; propagates native/XC/mixed reconstruction,
    /// radial/CPKS, memory/cancellation errors without partial output.
    pub fn hessian(&self, settings: HessianSettings) -> Result<Hessian<'a>> {
        self.native.hessian(settings)
    }
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| super::super::invalid("second-order XC admission overflow"))
}
