use super::{
    BUILD_SCRATCH_BYTES, BasisSet, Ctx, Molecule, REFERENCE_BYTES, RESPONSE_BYTES, Result,
    Settings, Site, analytic, autodiff, coupled, invalid,
};

/// Conservative native peaks, excluding caller-owned molecule/basis/potentials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkPlan {
    /// Actual bounded radial plan and valence occupation.
    pub integrals: analytic::extended::WorkPlan,
    /// Full construction peak, including retained reference and ERIs.
    pub construction_bytes: u64,
    /// Parent-funded dense integral and SCF workspace, at least 16 MiB.
    pub construction_scratch_bytes: u64,
    /// Additional directional peak; the reference remains charged separately.
    pub directional_bytes: u64,
    /// Additional storage retained by a successful response until drop.
    pub response_output_bytes: u64,
}

/// Validate and price one finest-mesh UHF reference and each response direction.
/// No radial grid, SCF or response solve is performed. Quotes are admission
/// classes, not RSS predictions or promises of convergence/stability.
///
/// # Errors
/// Inherits the bounded AD/extended integral domain, local model and setting
/// validation, memory and cancellation. Positive alpha>=beta must fit the basis.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<WorkPlan> {
    for_family(ctx, mol, basis, sites, settings, false)
}

pub(super) fn for_family(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    restricted: bool,
) -> Result<WorkPlan> {
    ctx.check_cancelled()?;
    autodiff::validate(mol, basis)?;
    let integrals =
        analytic::extended::work_plan(ctx, mol, basis, sites, settings.envelope, settings.radial)?;
    let n = integrals.functions;
    let occ = integrals.occupation;
    if occ.alpha == 0 || occ.beta > occ.alpha || occ.alpha > n {
        return Err(invalid(
            "positive valence alpha>=beta occupations must fit the basis",
        ));
    }
    if restricted && occ.alpha != occ.beta {
        return Err(invalid(
            "restricted response requires equal valence occupations",
        ));
    }
    let explicit = autodiff::response::OUTPUT_BYTES;
    let response = if restricted {
        crate::cphf::directional::output_bytes(n)?
    } else {
        coupled::output_bytes(n)?
    };
    // Extra MiB covers the <=128 KiB Hessian admission check at 32 AOs
    // and bounded dense-provider/physical-multiplier intermediates.
    let solve = explicit + response + crate::cphf::open_shell::workspace_bytes(n, 1)? + (1 << 20);
    let peak = integrals
        .directional_bytes
        .max(explicit + autodiff::response::WORKSPACE_BYTES)
        .max(solve);
    let construction_scratch_bytes = BUILD_SCRATCH_BYTES
        .max(qemicore_ints::MdEngine::eri_dense_workspace_bytes(
            ctx, basis,
        )?)
        .max(qemicore_ints::MdEngine::core_one_electron_workspace_bytes(
            ctx, basis, 0,
        )?);
    let construction_bytes = REFERENCE_BYTES
        .checked_add(integrals.directional_bytes.max(construction_scratch_bytes))
        .ok_or_else(|| invalid("construction quote overflow"))?;
    let directional_bytes = RESPONSE_BYTES
        .checked_add(peak)
        .ok_or_else(|| invalid("directional quote overflow"))?;
    Ok(WorkPlan {
        integrals,
        construction_bytes,
        construction_scratch_bytes,
        directional_bytes,
        response_output_bytes: RESPONSE_BYTES + explicit + response,
    })
}
