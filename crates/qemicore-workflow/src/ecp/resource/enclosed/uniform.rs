//! Fixed preparation costs followed by authenticated pre-uniform composition.
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{ecp::EcpResourcePlan, job::JobSpec, result::EncodingInfo, uniform_preparation::Spec},
};

pub(in crate::ecp::resource) const CONVENTION: &str =
    "native-paired-restricted-enclosed-uniform-resource/1";
pub(in crate::ecp::resource) const MODEL: &str = "Paired bare AO finite-input model: enclosed valence active comparison and actual active-tensor-minus-Hermitian-factor residual. Electronic valence-core energy enters once and common effective-ion repulsion stays separate. The SF row, and DF only with explicit finite angles, enclose the actual finite-table operator followed by exact-control flagged uniform preparation at fixed lambda and restoration. Without explicit DF angles, its preparation costs/point diagnostics do not certify a source-to-prepared DF comparison. Only explicit combined corrections use outward addition about the encoded lowest eigenvalue, not classical energy or ordinary aggregate sums. Outside-MP2 is descriptive. Earlier AO generation/radial quadrature, physical orthonormality, ECP transferability, omitted-core/spin-orbit, basis and physical errors remain unestimated. Flags/spin/SELECT/reflections are ideal; catalyst initialization, synthesis, QPE and complete circuit errors are not certified. No allocation search or precision-dominance claim.";

pub(in crate::ecp::resource) fn controls(spec: &JobSpec) -> Option<Spec> {
    spec.task
        .encoding
        .as_ref()
        .and_then(|e| e.uniform_preparation)
}

pub(super) fn workspace_bytes(spec: &JobSpec, n: usize) -> Result<u64> {
    if controls(spec).is_none() {
        return Ok(0);
    }
    // Both rows retain their reports. Full-frame n² bounds every active rank.
    Ok(2 * crate::resource_uniform::enclosure::workspace_bytes(n * n)?)
}

pub(in crate::ecp::resource) fn prepare(
    ctx: &Ctx,
    rows: &mut [EncodingInfo],
    n: usize,
    plan: &EcpResourcePlan,
) -> Result<()> {
    let Some(controls) = plan.uniform_preparation else {
        return Ok(());
    };
    let stage = ctx.stage("ecp/resource/uniform-cost");
    ctx.check_cancelled()?;
    // This rebuilds rows: it must precede attachment of SF/DF source evidence.
    crate::resource_uniform::apply(ctx, rows, n, plan.precision, controls)?;
    drop(stage);
    ctx.check_cancelled()
}

pub(in crate::ecp::resource) fn attach(
    ctx: &Ctx,
    rows: &mut [EncodingInfo],
    n: usize,
    plan: &EcpResourcePlan,
) -> Result<()> {
    let Some(controls) = plan.uniform_preparation else {
        return Ok(());
    };
    let stage = ctx.stage("ecp/resource/uniform-enclosure");
    ctx.check_cancelled()?;
    for row in rows
        .iter_mut()
        .filter(|r| r.sf_operator_bound.is_some() || r.df_operator_bound.is_some())
    {
        crate::resource_uniform::enclosure::attach(ctx, row, n, controls)?;
    }
    drop(stage);
    ctx.check_cancelled()
}
