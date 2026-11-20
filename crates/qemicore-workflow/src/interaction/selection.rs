//! Owned native rank-search/transport composition for retained interaction jobs.
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_resource::thc::{self, rank};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

#[path = "selection/frame.rs"]
pub(super) mod frame;

pub(super) struct Selected<'borrow, 'ctx> {
    pub search: &'borrow rank::Selection<'ctx>,
    pub ao: &'borrow thc::transport::Transformed<'ctx, 'borrow>,
    pub frame: &'borrow frame::Frame<'ctx>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.interaction.replacement_target_ha".into(),
        message: message.into(),
    }
}

fn overflow() -> QError {
    invalid("retained rank-selection workspace overflow")
}

fn mapping_bytes(n: usize, m: usize) -> Result<u64> {
    n.checked_mul(m)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| n.checked_mul(n).and_then(|s| v.checked_add(s)))
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| v.checked_add(4096))
        .and_then(|v| u64::try_from(v).ok())
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

/// Conservative sum of construction peaks; caller AO inputs/consumer scratch
/// are additional. Native routines charge their own live owners in this region.
pub(super) fn workspace_bytes(n: usize, factors: usize, controls: rank::Controls) -> Result<u64> {
    if controls.min_rank != n {
        return Err(invalid(
            "full-space retained rank search starts at the AO dimension",
        ));
    }
    frame::workspace_bytes(n, factors)?
        .checked_add(rank::workspace_bytes(n, factors, controls)?)
        .and_then(|v| v.checked_add(thc::transport::workspace_bytes(n, n, controls.max_rank).ok()?))
        .and_then(|v| v.checked_add(mapping_bytes(n, n).ok()?))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

/// Keep frame/factors, selected fit/history and AO view alive through a consumer.
/// The callback cannot return a borrow of these local owners. Failed fits and
/// cancellation never deliver a partial selection or a successful callback result.
pub(super) fn with_provider<T>(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    controls: rank::Controls,
    dependency_threshold: f64,
    consume: impl FnOnce(Selected<'_, '_>) -> Result<T>,
) -> Result<T> {
    ctx.check_cancelled()?;
    let n = overlap.rows();
    ctx.memory()
        .check(workspace_bytes(n, vectors.len(), controls)?)?;
    let frame = frame::build(ctx, overlap, vectors, dependency_threshold)?;
    let search = rank::select(ctx, &frame.factors, controls)?;
    let ao = {
        let _mapping = Reservation::new(ctx, mapping_bytes(n, n)?)?;
        search.fit.transform(ctx, &frame.back.transpose())?
    };
    ctx.check_cancelled()?;
    let result = consume(Selected {
        search: &search,
        ao: &ao,
        frame: &frame,
    })?;
    ctx.check_cancelled()?;
    Ok(result)
}

/// Compose the inverse fit-frame map with actual full/active AO coefficients,
/// then transport the original selected leaves once. No refit or rank pruning.
/// Returned view storage remains charged; mapping scratch is released on return.
pub(super) fn transform<'ctx, 'fit>(
    ctx: &'ctx Ctx,
    fit: &'fit thc::Factorization<'_>,
    back: &Matrix<f64>,
    coefficients: &Matrix<f64>,
) -> Result<thc::transport::Transformed<'ctx, 'fit>> {
    ctx.check_cancelled()?;
    let n = fit.leaves().rows();
    let m = coefficients.cols();
    if back.rows() != n
        || back.cols() != n
        || coefficients.rows() != n
        || m == 0
        || !back.all_finite()
        || !coefficients.all_finite()
    {
        return Err(invalid(
            "finite inverse map and matching target coefficients required",
        ));
    }
    let bytes = mapping_bytes(n, m)?;
    ctx.memory().check(
        bytes
            .checked_add(thc::transport::workspace_bytes(n, m, fit.leaves().cols())?)
            .ok_or_else(overflow)?,
    )?;
    let _mapping = Reservation::new(ctx, bytes)?;
    let composed = back.transpose().matmul(coefficients)?;
    ctx.check_cancelled()?;
    fit.transform(ctx, &composed)
}
