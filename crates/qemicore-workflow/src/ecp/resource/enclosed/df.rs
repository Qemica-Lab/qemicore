//! Opt-in actual DF angles, with original active-factor source composition.
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        active_bound::ActiveBoundInfo,
        ecp::factor::{self, EcpFactorResidual},
        job::JobSpec,
        result::EncodingInfo,
    },
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::df;
use qemicore_tensor::dense::Matrix;

pub(in crate::ecp::resource) const CONVENTION: &str =
    "native-paired-restricted-enclosed-df-resource/1";
pub(in crate::ecp::resource) const MODEL: &str = "Paired bare AO finite-input model: enclosed valence core/active comparison and actual active-tensor-minus-Hermitian-factor residual, including electronic valence-core energy once and separate common effective-ion repulsion. The SF row and each surviving requested finite-angle DF row additionally enclose their actual finite-table operators, without ideal recentering. Only explicit combined corrections use outward addition about the encoded lowest eigenvalue, not trial/SCF/KS energy or ordinary aggregate sums. Outside-MP2 is descriptive; removed ECP-core electrons are absent. Earlier AO generation/radial quadrature, physical orthonormality, ECP transferability, omitted sectors, basis/spin-orbit and physical accuracy remain unestimated. Uniform/spin/SELECT/reflection operations are ideal; register synthesis, QPE and complete circuit accuracy are not certified. No precision-dominance claim; no fictitious DF row if truncation retains no factor.";

pub(in crate::ecp::resource) fn requested(spec: &JobSpec) -> bool {
    spec.task
        .encoding
        .as_ref()
        .is_some_and(|e| e.df_rotation_precision == Some(true))
}

pub(super) fn workspace_bytes(n: usize) -> Result<u64> {
    Ok(crate::resource_rotation::workspace_bytes(n, n * n)? + df::workspace_bytes(n, n * n)?)
}

pub(in crate::ecp::resource) fn attach(
    ctx: &Ctx,
    rows: &mut [EncodingInfo],
    inputs: (&Matrix<f64>, &Matrix<f64>, &[Matrix<f64>]),
    active: &ActiveBoundInfo,
    source: &EcpFactorResidual,
    threshold: f64,
) -> Result<()> {
    let stage = ctx.stage("ecp/resource/df-enclosure");
    ctx.check_cancelled()?;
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
            row.df_rotation_precision.as_mut().expect("native angle diagnostics").convention =
                "Descriptive native point-angle diagnostics for paired enclosed DF; the actual finite-table/integer-angle enclosure replaces legacy truncation, coefficient, rotation and normal-ordering terms together. No allocation search or additional allowance term.".into();
        }
    }
    drop(stage);
    ctx.check_cancelled()
}
