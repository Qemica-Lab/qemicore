//! Complete native DF families against the actual paired original source.
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        df_allocation::enclosed::Info,
        ecp::factor::EcpFactorResidual,
        job::{DfAllocationSpec, EncodingSpec, JobSpec},
        result::EncodingInfo,
    },
};

pub(in crate::ecp::resource) const CONVENTION: &str =
    "native-paired-restricted-enclosed-df-allocation/1";
pub(in crate::ecp::resource) const MODEL: &str = "Paired bare AO finite-input DF allocation: actual valence active comparison plus active-tensor-minus-Hermitian-factor residual, followed by each threshold/coefficient/orbital candidate's finite DF discrepancy against ALL original active factors at fixed dense-target T-prime and actual restoration. Electronic valence-core enters once; effective-ion repulsion remains separate. Optional nested preparation windows add exact-control flagged uniform discrepancy in order. Complete declared family, downward positive QPE remainder and deterministic native cost minimum; exhausted/unavailable histories retain the reference DF row or its absence with a warning. SF remains at its own requested controls; simultaneous SF/DF searches are independent, not cross-representation optimization. Only explicit combined corrections are outward enclosures about encoded lowest eigenvalues, not ordinary budget sums or classical energy. Earlier AO generation, physical orthonormality, ECP transferability, basis/spin-orbit/physical errors, omitted sectors, catalyst initialization, synthesis and QPE validity remain unestimated. No complete circuit/physical certificate. Full native source/history replay is mandatory.";

pub(in crate::ecp::resource) fn controls(spec: &JobSpec) -> Option<&DfAllocationSpec> {
    spec.task
        .encoding
        .as_ref()
        .and_then(|e| e.df_allocation.as_ref())
}

pub(in crate::ecp::resource) fn canonical(
    spec: &JobSpec,
    encoding: &EncodingSpec,
) -> Result<Option<DfAllocationSpec>> {
    let Some(search) = &encoding.df_allocation else {
        return Ok(None);
    };
    if !crate::resource_active_bound::requested(spec)
        || encoding.uniform_preparation.is_some()
        || encoding.df_rotation_precision == Some(false)
        || (encoding.df_rotation_precision != Some(true)
            && !crate::resource_df_allocation::rotations_requested(search))
    {
        return Err(super::super::super::invalid(
            "task.encoding.df_allocation",
            "paired DF allocation requires restricted enclosed construction, explicit orbital accounting (true flag or orbital/preparation window), no false accounting and no fixed top-level preparation",
        ));
    }
    crate::resource_df_allocation::canonical(search.clone()).map(Some)
}

pub(super) fn workspace_bytes(spec: &JobSpec, n: usize) -> Result<u64> {
    controls(spec).map_or(Ok(0), |s| {
        crate::resource_df_allocation::enclosed::workspace_bytes(n, n * n, s, rotation(spec))
    })
}

pub(in crate::ecp) fn cache_payload(spec: &JobSpec) -> Result<u64> {
    controls(spec).map_or(Ok(0), |s| {
        crate::resource_df_allocation::enclosed::payload(s, rotation(spec), 64)
    })
}

fn rotation(spec: &JobSpec) -> u32 {
    spec.task
        .encoding
        .as_ref()
        .and_then(|e| e.rotation_bits)
        .unwrap_or(qemicore_resource::encoding::DEFAULT_ROTATION_BITS)
}

pub(in crate::ecp::resource) fn apply(
    ctx: &Ctx,
    rows: &mut Vec<EncodingInfo>,
    request: &crate::resource_df_allocation::Request<'_>,
    source: &EcpFactorResidual,
) -> Result<Info> {
    let stage = ctx.stage("ecp/resource/df-allocation");
    ctx.check_cancelled()?;
    let info = crate::resource_df_allocation::enclosed::apply_with_prior(
        ctx,
        rows,
        request,
        [source.combined_minus_ha, source.combined_plus_ha],
        source.factors,
    )?;
    drop(stage);
    ctx.check_cancelled()?;
    Ok(info)
}
