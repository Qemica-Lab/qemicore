//! Complete native DF families against the X2C original factor source.
use super::invalid;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        active_bound::ActiveBoundInfo,
        df_allocation::enclosed::Info,
        job::{DfAllocationSpec, EncodingSpec, JobSpec},
        result::EncodingInfo,
        x2c::resource::{FactorResidual, factor},
    },
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::df;
use qemicore_tensor::dense::Matrix;

pub(in crate::x2c::resource) const CONVENTION: &str =
    "native-sf-x2c-1e-restricted-enclosed-df-allocation/1";
pub(in crate::x2c::resource) const MODEL: &str = "Bare SF-X2C-1e AO finite-input DF allocation: actual all-electron active comparison plus active-tensor-minus-Hermitian-factor residual, followed by each threshold/coefficient/orbital candidate's finite DF discrepancy against ALL original active factors at fixed dense-target T-prime and actual restoration. The doubly occupied electronic-core scalar enters once; the nuclear pair energy remains separate. Optional nested preparation windows add exact-control flagged uniform discrepancy in order. Complete declared family, downward positive QPE remainder and deterministic native cost minimum; exhausted/unavailable histories retain the reference DF row or its absence with a warning. SF remains at its own requested controls; simultaneous SF/DF searches are independent, not cross-representation optimization. Only explicit combined corrections are outward enclosures about encoded lowest eigenvalues, not ordinary budget sums or classical energy. Earlier AO generation, X2C decoupling and recontraction, physical orthonormality, basis, spin-orbit, two-electron picture-change and physical errors, omitted sectors, catalyst initialization, synthesis and QPE validity remain unestimated. No complete circuit/physical certificate. Full native source/history replay is mandatory.";
const REFERENCE: &str = "Descriptive native point-angle diagnostics for SF-X2C-1e enclosed DF; the actual finite-table/integer-angle enclosure replaces legacy truncation, coefficient, rotation and normal-ordering terms together. No allocation search or additional allowance term.";

pub(in crate::x2c::resource) fn controls(spec: &JobSpec) -> Option<&DfAllocationSpec> {
    spec.task
        .encoding
        .as_ref()
        .and_then(|e| e.df_allocation.as_ref())
}

pub(in crate::x2c::resource) fn canonical(
    spec: &JobSpec,
    encoding: &EncodingSpec,
) -> Result<Option<DfAllocationSpec>> {
    let Some(search) = &encoding.df_allocation else {
        // An explicit false is the omission spelled out.
        if encoding.df_rotation_precision == Some(true) {
            return Err(invalid(
                "task.encoding.df_rotation_precision",
                "X2C explicit DF angles are integrated only beside task.encoding.df_allocation; a fixed finite-angle DF row without a search is not",
            ));
        }
        return Ok(None);
    };
    if !crate::resource_active_bound::requested(spec)
        || encoding.df_rotation_precision == Some(false)
        || (encoding.df_rotation_precision != Some(true)
            && !crate::resource_df_allocation::rotations_requested(search))
    {
        return Err(invalid(
            "task.encoding.df_allocation",
            "X2C DF allocation requires closed-shell restricted enclosed construction, explicit orbital accounting (true flag or orbital/preparation window) and no false accounting",
        ));
    }
    crate::resource_df_allocation::canonical(search.clone()).map(Some)
}

pub(super) fn workspace_bytes(spec: &JobSpec, n: usize) -> Result<u64> {
    controls(spec).map_or(Ok(0), |s| {
        // The search, then the selected or reference row's own angles and
        // finite-table comparison.
        crate::resource_df_allocation::enclosed::workspace_bytes(n, n * n, s, rotation(spec))?
            .checked_add(crate::resource_rotation::workspace_bytes(n, n * n)?)
            .and_then(|b| b.checked_add(df::workspace_bytes(n, n * n).ok()?))
            .ok_or_else(|| invalid("task.encoding.df_allocation", "DF workspace overflow"))
    })
}

pub(in crate::x2c::resource) fn cache_payload(spec: &JobSpec) -> Result<u64> {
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

pub(in crate::x2c::resource) fn apply(
    ctx: &Ctx,
    rows: &mut Vec<EncodingInfo>,
    request: &crate::resource_df_allocation::Request<'_>,
    source: &FactorResidual,
) -> Result<Info> {
    let stage = ctx.stage("x2c/resource/df-allocation");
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

/// The surviving DF row's own finite-table/integer-angle comparison with the
/// original factors, at the selected threshold or the reference one, and the
/// selected candidate's preparation. No fictitious row if none survives.
pub(in crate::x2c::resource) fn attach(
    ctx: &Ctx,
    rows: &mut [EncodingInfo],
    inputs: (&Matrix<f64>, &Matrix<f64>, &[Matrix<f64>]),
    (active, source): (&ActiveBoundInfo, &FactorResidual),
    (allocation, reference_threshold): (&Info, f64),
) -> Result<()> {
    let stage = ctx.stage("x2c/resource/df-enclosure");
    ctx.check_cancelled()?;
    let threshold = crate::resource_df_allocation::enclosed::selected(Some(allocation))
        .map_or(reference_threshold, |c| c.threshold_ha);
    // Selected allocation rows already contain diagnostics and one rotation
    // term. Reapplying would duplicate that term before enclosure replacement.
    if rows
        .iter()
        .any(|r| r.encoding == "double-factorization" && r.df_rotation_precision.is_none())
    {
        crate::resource_rotation::apply(ctx, rows, inputs.1, inputs.2, threshold, None)?;
    }
    if let Some(row) = rows
        .iter_mut()
        .find(|e| e.encoding == "double-factorization")
    {
        crate::resource_precision::df_enclosure::attach_with_prior(
            ctx,
            row,
            inputs,
            crate::resource_precision::enclosure::Prior {
                scalar: active.active_scalar_ha,
                minus: source.combined_minus_ha,
                plus: source.combined_plus_ha,
                method: factor::DF_METHOD,
                model: factor::DF_MODEL,
            },
            threshold,
        )?;
        if !row
            .model
            .contains(qemicore_common::schema::df_allocation::enclosed::MODEL)
        {
            row.df_rotation_precision
                .as_mut()
                .expect("native angle diagnostics")
                .convention = REFERENCE.into();
        }
    }
    crate::resource_df_allocation::enclosed::bind(ctx, rows, Some(allocation), inputs.0.rows())?;
    drop(stage);
    ctx.check_cancelled()
}
