//! Ordered dense-active → factor-product → finite-table SF comparisons.
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        active_bound::ActiveBoundInfo,
        ecp::factor::{self, EcpFactorResidual},
        error_term::{ConfidenceBasis, ErrorTerm, TermKind},
        result::EncodingInfo,
    },
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::{
    residual, sf,
};
use qemicore_tensor::dense::Matrix;

pub(super) fn workspace_bytes(n: usize) -> Result<u64> {
    Ok(residual::workspace_bytes(n, n, n * n)?
        + 8 * (n as u64).pow(2)
        + sf::workspace_bytes(n, n * n)?)
}

pub(in crate::ecp::resource) fn factor_residual(
    ctx: &Ctx,
    two: &[f64],
    vectors: &[Matrix<f64>],
    active: &ActiveBoundInfo,
) -> Result<EcpFactorResidual> {
    let stage = ctx.stage("ecp/resource/active-factor-residual");
    ctx.check_cancelled()?;
    let n = active.active.len();
    let evidence = residual::run(ctx, two, vectors, &Matrix::identity(n))?;
    let combined = residual::compose_correction(
        evidence.operator_norm_upper_ha(),
        active.minus_ha,
        active.plus_ha,
    )?;
    let info = EcpFactorResidual {
        method: factor::METHOD.into(),
        native_method: residual::METHOD.into(),
        model: factor::MODEL.into(),
        orbitals: n,
        factors: vectors.len(),
        maximum_residual_upper_ha: evidence.maximum_residual_upper_ha(),
        weighted_residual_upper_ha: evidence.weighted_residual_upper_ha(),
        operator_norm_upper_ha: evidence.operator_norm_upper_ha(),
        combined_minus_ha: combined[0],
        combined_plus_ha: combined[1],
    };
    drop(stage);
    ctx.check_cancelled()?;
    Ok(info)
}

pub(in crate::ecp::resource) fn term(info: &EcpFactorResidual) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(
        TermKind::Factorization,
        info.operator_norm_upper_ha,
        ConfidenceBasis::Bound,
    );
    term.source = Some(format!("{}: {}", info.method, info.model));
    term
}

pub(in crate::ecp::resource) fn attach_sf(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    inputs: (&Matrix<f64>, &Matrix<f64>, &[Matrix<f64>]),
    active: &ActiveBoundInfo,
    source: &EcpFactorResidual,
) -> Result<()> {
    let stage = ctx.stage("ecp/resource/sf-enclosure");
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
    drop(stage);
    ctx.check_cancelled()
}
