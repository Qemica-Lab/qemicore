use super::{
    BasisSet, Ctx, Molecule, REFERENCE_BYTES, RESPONSE_BYTES, Result, Settings, Site, Spin,
    autodiff, invalid,
};

/// Conservative complete admission classes, not RSS or convergence promises.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkPlan {
    /// Native derivative-domain, solve and isolated callback quotes.
    pub native: super::super::gradient::WorkPlan,
    /// Complete reference construction, excluding caller-funded contribution.
    pub construction_bytes: u64,
    /// Parent-funded reconstruction and dense-provider workspace.
    pub construction_scratch_bytes: u64,
    /// Kernel's advertised extra workspace, fixed for this reference.
    pub kernel_bytes: u64,
    /// Additional peak beyond the live reference for one nuclear direction.
    pub directional_bytes: u64,
    /// Additional ownership retained by a successful response.
    pub response_output_bytes: u64,
}

/// Plan without building radial quadrature or running SCF. The kernel estimate
/// must describe the actual retained contribution; construction checks it again.
/// # Errors
/// Inherits native KS gradient-domain validation, size, memory and cancellation.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    spin: Spin,
    kernel_bytes: u64,
) -> Result<WorkPlan> {
    let native = super::super::gradient::work_plan(ctx, mol, basis, sites, settings, spin)?;
    let n = basis.n_functions();
    let add = |a: u64, b: u64| {
        a.checked_add(b)
            .filter(|&v| isize::try_from(v).is_ok())
            .ok_or_else(|| invalid("response admission overflow"))
    };
    let scratch = (16 << 20)
        .max(qemicore_ints::MdEngine::eri_dense_workspace_bytes(
            ctx, basis,
        )?)
        .max(qemicore_ints::MdEngine::core_one_electron_workspace_bytes(
            ctx, basis, 0,
        )?);
    let reconstruction = add(
        add(native.ks.result_bytes, scratch)?,
        // An escaped SCF callback context can remain owned by the contribution
        // while physical-Fock reconstruction invokes a separately funded value
        // callback. Both owners must fit, even when the callback quota is large.
        add(native.ks.contribution_bytes, native.ks.contribution_bytes)?,
    )?;
    let construction_bytes = add(REFERENCE_BYTES, native.memory_bytes.max(reconstruction))?;
    let explicit = autodiff::response::OUTPUT_BYTES;
    let output = crate::cpks::directional::output_bytes(n)?;
    let solver = add(
        add(output, crate::cpks::workspace_bytes(n, 1)?)?,
        kernel_bytes.max((n * n * 16 * 8) as u64),
    )?;
    let callbacks = add(native.ks.contribution_bytes, native.nuclear_bytes)?;
    let peak = native
        .ks
        .integrals
        .directional_bytes
        .max(explicit + autodiff::response::WORKSPACE_BYTES)
        .max(add(add(explicit, callbacks)?, solver)?);
    Ok(WorkPlan {
        native,
        construction_bytes,
        construction_scratch_bytes: scratch,
        kernel_bytes,
        directional_bytes: add(RESPONSE_BYTES, peak)?,
        response_output_bytes: RESPONSE_BYTES + explicit + output,
    })
}
