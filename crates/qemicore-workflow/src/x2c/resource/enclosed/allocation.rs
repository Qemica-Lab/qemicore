//! Complete declared SF families against the X2C original factor source.
use super::invalid;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        active_bound::ActiveBoundInfo,
        job::{EncodingSpec, JobSpec, SfAllocationSpec},
        result::EncodingInfo,
        x2c::resource::{FactorResidual, factor},
    },
};
use qemicore_tensor::dense::Matrix;

pub(in crate::x2c::resource) const CONVENTION: &str =
    "native-sf-x2c-1e-restricted-enclosed-sf-allocation/1";
pub(in crate::x2c::resource) const MODEL: &str = "Bare SF-X2C-1e AO finite-input SF allocation: actual all-electron active comparison plus active-tensor-minus-Hermitian-factor residual, then each prefix's finite SF discrepancy against ALL original active factors at fixed dense-target T-prime and its actual restoration. The doubly occupied electronic-core scalar enters once; the nuclear pair energy remains separate. Optional nested preparation windows add the exact-control flagged uniform discrepancy in order. Complete declared rank/coefficient/root/conditional family; positive QPE remainder rounded downward and deterministic native cost minimum. Exhausted/unavailable histories retain the unallocated reference, not a successful allocation. Classical results and the DF row's own controls are unchanged. Only explicit combined corrections use outward addition about encoded lowest eigenvalues, not ordinary budget sums or classical energies. Earlier AO generation, X2C decoupling and recontraction, physical orthonormality, basis, spin-orbit, two-electron picture-change and physical errors, omitted sectors, catalyst initialization, synthesis and QPE validity remain unestimated. Ideal flag/spin/SELECT/reflection operations; no precision dominance or complete circuit/physical certificate. Full source/history replay is mandatory.";

pub(in crate::x2c::resource) fn controls(spec: &JobSpec) -> Option<SfAllocationSpec> {
    spec.task.encoding.as_ref().and_then(|e| e.sf_allocation)
}

pub(in crate::x2c::resource) fn canonical(
    spec: &JobSpec,
    encoding: &EncodingSpec,
) -> Result<Option<SfAllocationSpec>> {
    let Some(search) = encoding.sf_allocation else {
        return Ok(None);
    };
    if !crate::resource_active_bound::requested(spec) {
        return Err(invalid(
            "task.encoding.sf_allocation",
            "X2C SF allocation requires closed-shell restricted enclosed construction (task.active_space.diagnostic = enclosed with construction = enclosed-hermitian); fixed top-level preparation is not integrated: use the nested search window",
        ));
    }
    crate::resource_allocation::canonical(search).map(Some)
}

pub(super) fn workspace_bytes(spec: &JobSpec, n: usize) -> Result<u64> {
    controls(spec).map_or(Ok(0), |s| {
        crate::resource_allocation::enclosed::workspace_bytes(n, n * n, s)
    })
}

pub(in crate::x2c::resource) fn cache_payload(spec: &JobSpec) -> Result<u64> {
    // Enclosed jobs have at most eight full orbitals; no actual rank is known
    // before SCF. Price the complete 64-factor family, never clip history.
    controls(spec).map_or(Ok(0), |s| {
        crate::resource_allocation::enclosed::payload(s, 64)
    })
}

pub(in crate::x2c::resource) fn apply(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    request: &crate::resource_allocation::Request<'_>,
    source: &FactorResidual,
) -> Result<()> {
    let stage = ctx.stage("x2c/resource/sf-allocation");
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

/// The SF row's own finite-table comparison with the original factors: the
/// selected prefix of a search, or the complete reference row.
pub(in crate::x2c::resource) fn attach(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    inputs: (&Matrix<f64>, &Matrix<f64>, &[Matrix<f64>]),
    active: &ActiveBoundInfo,
    source: &FactorResidual,
) -> Result<()> {
    let stage = ctx.stage("x2c/resource/sf-enclosure");
    ctx.check_cancelled()?;
    let allocated = row.sf_enclosed_allocation.is_some();
    crate::resource_precision::enclosure::attach_with_prior(
        ctx,
        row,
        inputs,
        crate::resource_precision::enclosure::Prior {
            scalar: active.active_scalar_ha,
            minus: source.combined_minus_ha,
            plus: source.combined_plus_ha,
            method: if allocated {
                factor::SF_ALLOCATION_METHOD
            } else {
                factor::SF_METHOD
            },
            model: if allocated {
                factor::SF_ALLOCATION_MODEL
            } else {
                factor::SF_MODEL
            },
        },
    )?;
    crate::resource_allocation::enclosed::uniform::bind(ctx, row, inputs.0.rows())?;
    drop(stage);
    ctx.check_cancelled()
}
