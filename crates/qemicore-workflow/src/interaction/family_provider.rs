//! Fixed native family candidates in one already-checked canonical source frame.
//! Candidate construction only: no cost selection, job dispatch or cache claims.
use super::{family_config::Resolved, selection::frame::Frame};
use qemicore_common::{
    QError, Result, ctx::Ctx, schema::interaction_family::Candidate as FamilyCandidate,
    units::Energy,
};
use qemicore_resource::{
    budget,
    encoding::{DoubleFactorized, spectral_transport},
    thc,
};
use qemicore_tensor::dense::Matrix;

pub(crate) enum Provider<'borrow, 'ctx> {
    Spectral {
        fit: &'borrow DoubleFactorized<'ctx>,
        ao: &'borrow spectral_transport::Transformed<'ctx, 'borrow>,
    },
    Thc {
        fit: &'borrow thc::Factorization<'ctx>,
        ao: &'borrow thc::transport::Transformed<'ctx, 'borrow>,
    },
}

pub(crate) struct Candidate<'borrow, 'ctx> {
    pub provider: Provider<'borrow, 'ctx>,
    /// Native bound in the common canonical frame, not an AO-norm bound.
    pub replacement_bound: Energy,
}

impl Provider<'_, '_> {
    /// Additional consumer scratch; the funded fit/view envelope stays live.
    pub(crate) fn mean_field_workspace_bytes(&self) -> Result<u64> {
        match self {
            Self::Spectral { ao, .. } => ao.mean_field_workspace_bytes(),
            Self::Thc { ao, .. } => ao.mean_field_workspace_bytes(),
        }
    }

    pub(crate) fn operator(&self) -> &dyn qemicore_tensor::mean_field::TwoElectron<Value = f64> {
        match self {
            Self::Spectral { ao, .. } => *ao,
            Self::Thc { ao, .. } => *ao,
        }
    }

    pub(crate) fn reconstruct(&self, ctx: &Ctx, index: usize) -> Result<Matrix<f64>> {
        match self {
            Self::Spectral { ao, .. } => ao.reconstruct_factor(ctx, index),
            Self::Thc { ao, .. } => ao.reconstruct_factor(ctx, index),
        }
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.interaction.family".into(),
        message: message.into(),
    }
}

fn overflow() -> QError {
    invalid("family candidate workspace overflow")
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

fn candidate(controls: &Resolved, index: usize) -> Result<FamilyCandidate> {
    controls
        .spec()
        .candidates
        .get(index)
        .copied()
        .ok_or_else(|| invalid("candidate index out of range"))
}

/// Conservative funded envelope, excluding caller source/frame, consumer scratch
/// and result/history payloads. No allocation is needed to price the candidate.
pub(crate) fn workspace_bytes(
    n: usize,
    factors: usize,
    controls: &Resolved,
    index: usize,
) -> Result<u64> {
    controls.check_shape(n)?;
    if factors == 0 {
        return Err(invalid("family candidate requires nonempty source factors"));
    }
    let count = u64::try_from(factors).map_err(|_| overflow())?;
    let matrix = mul(mul(n as u64, n as u64)?, 8)?;
    match candidate(controls, index)? {
        FamilyCandidate::Spectral { .. } => {
            // Four matrices per source factor cover original/transported columns,
            // weights and metadata. 32 further matrices bound eigensolver, bound
            // reconstruction and inverse-map scratch; 4 MiB cover independently
            // rounded transport regions. This is deliberately not a tight price.
            let arrays = mul(matrix, add(mul(count, 4)?, 32)?)?;
            add(add(arrays, mul(count, 256)?)?, 4 << 20)
        }
        FamilyCandidate::Thc { rank } => {
            let fit = controls.fit().expect("resolved THC settings");
            // Covers generated initial leaves as well as native fit peaks.
            let fitting = mul(thc::fit_workspace_bytes(n, rank, factors, fit)?, 3)?;
            let transport = thc::transport::workspace_bytes(n, n, rank)?;
            add(add(fitting, transport)?, add(matrix, 1 << 20)?)
        }
    }
}

/// Keep original fit and inverse-frame AO view alive through one consumer.
/// The borrowed owners cannot escape. The private funded child context is not
/// supplied to the callback: use the parent for separately admitted consumers.
/// Actual full candidate result/history retention remains the driver's duty.
pub(crate) fn with_provider<T>(
    ctx: &Ctx,
    frame: &Frame<'_>,
    controls: &Resolved,
    index: usize,
    consume: impl FnOnce(Candidate<'_, '_>) -> Result<T>,
) -> Result<T> {
    ctx.check_cancelled()?;
    let n = frame.q.rows();
    let bytes = workspace_bytes(n, frame.factors.len(), controls, index)?;
    let work = ctx.reserve_memory(bytes)?;
    let map = frame.back.transpose();
    let result = match candidate(controls, index)? {
        FamilyCandidate::Spectral { spectral_threshold } => {
            let fit = DoubleFactorized::from_vectors(&work, &frame.factors, spectral_threshold)?;
            let bound = budget::spectral_factorization(&work, &frame.factors, &fit)?;
            let ao = fit.transform(&work, &map)?;
            ctx.check_cancelled()?;
            consume(Candidate {
                provider: Provider::Spectral { fit: &fit, ao: &ao },
                replacement_bound: Energy::hartree(bound.magnitude()),
            })?
        }
        FamilyCandidate::Thc { rank } => {
            let initial = thc::pair_leaves(&work, n, rank)?;
            let fit = thc::fit_thc(
                &work,
                &frame.factors,
                &initial,
                controls.fit().expect("resolved THC settings"),
            )?;
            let ao = fit.transform(&work, &map)?;
            ctx.check_cancelled()?;
            consume(Candidate {
                replacement_bound: Energy::hartree(fit.replacement_error.magnitude()),
                provider: Provider::Thc { fit: &fit, ao: &ao },
            })?
        }
    };
    ctx.check_cancelled()?;
    Ok(result)
}
