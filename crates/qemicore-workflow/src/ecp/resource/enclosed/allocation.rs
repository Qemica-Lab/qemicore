//! Complete declared SF families against the paired original factor source.
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        ecp::factor::EcpFactorResidual,
        job::{EncodingSpec, JobSpec, SfAllocationSpec},
        result::EncodingInfo,
    },
};

pub(in crate::ecp::resource) const CONVENTION: &str =
    "native-paired-restricted-enclosed-sf-allocation/1";
pub(in crate::ecp::resource) const MODEL: &str = "Paired bare AO finite-input SF allocation: actual valence active comparison plus active-tensor-minus-Hermitian-factor residual, then each prefix's finite SF discrepancy against ALL original active factors at fixed dense-target T-prime and its actual restoration. Electronic valence-core enters once; effective-ion repulsion remains separate. Optional nested preparation windows add the exact-control flagged uniform discrepancy in order. Complete declared rank/coefficient/root/conditional family; positive QPE remainder rounded downward and deterministic native cost minimum. Exhausted/unavailable histories retain the unallocated reference, not a successful allocation. Classical results and DF reference controls are unchanged. Only explicit combined corrections use outward addition about encoded lowest eigenvalues, not ordinary budget sums or classical energies. Earlier AO generation, physical orthonormality, ECP transferability, omitted-core/spin-orbit, basis/physical errors, catalyst initialization, synthesis and QPE validity remain unestimated. Ideal flag/spin/SELECT/reflection operations; no precision dominance or complete circuit/physical certificate. Full source/history replay is mandatory.";

pub(in crate::ecp::resource) fn controls(spec: &JobSpec) -> Option<SfAllocationSpec> {
    spec.task.encoding.as_ref().and_then(|e| e.sf_allocation)
}

pub(in crate::ecp::resource) fn canonical(
    spec: &JobSpec,
    encoding: &EncodingSpec,
) -> Result<Option<SfAllocationSpec>> {
    let Some(search) = encoding.sf_allocation else {
        return Ok(None);
    };
    if !crate::resource_active_bound::requested(spec) || encoding.uniform_preparation.is_some() {
        return Err(super::super::super::invalid(
            "task.encoding.sf_allocation",
            "paired SF allocation requires restricted enclosed construction and no top-level fixed preparation; use nested search windows",
        ));
    }
    crate::resource_allocation::canonical(search).map(Some)
}

pub(super) fn workspace_bytes(spec: &JobSpec, n: usize) -> Result<u64> {
    controls(spec).map_or(Ok(0), |s| {
        crate::resource_allocation::enclosed::workspace_bytes(n, n * n, s)
    })
}

pub(in crate::ecp) fn cache_payload(spec: &JobSpec) -> Result<u64> {
    // Enclosed paired jobs have at most eight full orbitals; no actual rank is
    // known before SCF. Price the complete 64-factor family, never clip history.
    controls(spec).map_or(Ok(0), |s| {
        crate::resource_allocation::enclosed::payload(s, 64)
    })
}

pub(in crate::ecp::resource) fn apply(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    request: &crate::resource_allocation::Request<'_>,
    source: &EcpFactorResidual,
) -> Result<()> {
    let stage = ctx.stage("ecp/resource/sf-allocation");
    ctx.check_cancelled()?;
    crate::resource_allocation::enclosed::apply_with_prior(
        ctx,
        row,
        request,
        [source.combined_minus_ha, source.combined_plus_ha],
        source.factors,
    )?;
    drop(stage);
    ctx.check_cancelled()
}
