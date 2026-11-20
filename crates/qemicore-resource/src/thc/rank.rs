//! Deterministic THC rank search against the fixed-one-body replacement bound.
//!
//! Every integer rank in the supplied interval is fitted independently from
//! `pair_leaves`. The first passing rank is selected. If none passes, retain
//! the smallest measured bound (ties keep the earlier rank), explicitly unmet.
//! This is not global nonlinear optimization or a complete energy-error budget.
use super::{
    Factorization, Settings, Stop, fit_thc, fit_workspace_bytes, invalid, numeric, pair_leaves,
};
use qemicore_common::{Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Version of the candidate order, initializer and selection rule.
pub const METHOD: &str = "native-thc-ascending-replacement-rank/1";

/// Explicit search interval and allocated THC-only replacement error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// First integer leaf rank to test; at least one.
    pub min_rank: usize,
    /// Last allowed rank, inclusive; at most n(n+1)/2.
    pub max_rank: usize,
    /// Positive finite allowance at fixed normal-ordered h, excluding prior errors.
    pub replacement_target: Energy,
    /// The same local-fit controls apply to every candidate independently.
    pub fit: Settings,
}

/// Measured outcome of one completed local fit; never inferred from its rank.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Tested number of leaves.
    pub rank: usize,
    /// Local optimizer termination, separate from the replacement-error decision.
    pub stop: Stop,
    /// Number of accepted local steps.
    pub accepted_steps: usize,
    /// Relative residual for the selected fit objective.
    pub relative_residual: f64,
    /// Factor residual, independently recorded for integral-objective fits.
    pub factor_relative_residual: f64,
    /// Actual fixed-one-body replacement bound used for selection.
    pub replacement_bound: Energy,
}

/// Selected fit and complete candidate history, with retained storage charged.
#[derive(Debug)]
pub struct Selection<'a> {
    /// First passing fit, or best measured bound when the interval is exhausted.
    pub fit: Factorization<'a>,
    /// Candidates in ascending rank order; no failed comparison is omitted.
    pub candidates: Vec<Candidate>,
    /// Whether the selected replacement bound meets the allocated allowance.
    pub met: bool,
    _history: Reservation<'a>,
}

fn validate(n: usize, controls: Controls) -> Result<()> {
    super::dimensions(n, controls.min_rank)?;
    super::dimensions(n, controls.max_rank)?;
    controls.fit.validate()?;
    let target = controls.replacement_target.as_hartree();
    if controls.min_rank > controls.max_rank || !target.is_finite() || target <= 0.0 {
        return Err(invalid(
            "rank search requires an ordered rank interval and positive finite replacement allowance",
        ));
    }
    Ok(())
}

fn history_bytes(controls: Controls) -> Result<u64> {
    let count = controls.max_rank - controls.min_rank + 1;
    u64::try_from(count)
        .ok()
        .and_then(|v| v.checked_mul(512))
        .ok_or_else(numeric)
}

/// Conservative search admission including inputs created by the search,
/// current/best fit storage and history; excludes caller-owned original factors.
/// # Errors
/// Refuses invalid controls, dimensions, factor counts or arithmetic overflow.
pub fn workspace_bytes(n: usize, factors: usize, controls: Controls) -> Result<u64> {
    validate(n, controls)?;
    fit_workspace_bytes(n, controls.max_rank, factors, controls.fit)?
        .checked_mul(3)
        .and_then(|v| v.checked_add(history_bytes(controls).ok()?))
        .ok_or_else(numeric)
}

/// Search all integer ranks in order, stopping at the first measured passing fit.
///
/// Local stationarity and the dimensionless residual target do not decide rank.
/// The replacement bound does. Full candidate histories permit independent replay.
/// Ordinary f64 is not an outward-rounded certificate. Cancellation or any fit
/// error aborts the search without returning a partial success.
/// # Errors
/// Refuses malformed input/controls, a failed local fit, insufficient memory,
/// arithmetic overflow and cancellation.
pub fn select<'a>(
    ctx: &'a Ctx,
    vectors: &[Matrix<f64>],
    controls: Controls,
) -> Result<Selection<'a>> {
    ctx.check_cancelled()?;
    let n = vectors
        .first()
        .ok_or_else(|| invalid("rank search needs input factors"))?
        .rows();
    // Reject cheap malformed rectangular inputs before constructing n² leaves.
    for w in vectors {
        ctx.check_cancelled()?;
        if w.rows() != n || w.cols() != n || !w.all_finite() {
            return Err(invalid(
                "rank search requires finite matching square factors",
            ));
        }
    }
    ctx.memory()
        .check(workspace_bytes(n, vectors.len(), controls)?)?;
    let history = Reservation::new(ctx, history_bytes(controls)?)?;
    let mut candidates = Vec::with_capacity(controls.max_rank - controls.min_rank + 1);
    let mut best: Option<Factorization<'a>> = None;
    let target = controls.replacement_target.as_hartree();
    for rank in controls.min_rank..=controls.max_rank {
        ctx.check_cancelled()?;
        // pair_leaves returns caller-owned storage; keep that storage charged
        // while the fit borrows it, separately from pair_leaves' scratch.
        let leaf_bytes = n
            .checked_mul(rank)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(numeric)?;
        let _leaves = Reservation::new(ctx, u64::try_from(leaf_bytes).map_err(|_| numeric())?)?;
        let initial = pair_leaves(ctx, n, rank)?;
        let fit = fit_thc(ctx, vectors, &initial, controls.fit)?;
        let bound = fit.replacement_error.magnitude();
        candidates.push(Candidate {
            rank,
            stop: fit.stop,
            accepted_steps: fit.loss_history.len() - 1,
            relative_residual: fit.relative_residual,
            factor_relative_residual: fit.factor_relative_residual,
            replacement_bound: Energy::hartree(bound),
        });
        ctx.progress(None, Some(bound), None);
        ctx.check_cancelled()?;
        if bound <= target {
            return Ok(Selection {
                fit,
                candidates,
                met: true,
                _history: history,
            });
        }
        if best
            .as_ref()
            .is_none_or(|old| bound < old.replacement_error.magnitude())
        {
            best = Some(fit);
        }
    }
    Ok(Selection {
        fit: best.ok_or_else(|| invalid("empty rank search"))?,
        candidates,
        met: false,
        _history: history,
    })
}
