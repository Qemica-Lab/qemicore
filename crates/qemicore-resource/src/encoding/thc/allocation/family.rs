//! Exhaustive THC rank/width family at fixed normal-ordered one-body input.
//!
//! Each rank is independently fitted from the native deterministic initializer.
//! Its measured replacement bound is added once to the inherited allowance;
//! the complete width search then determines the remaining QPE and actual cost.
//! This differs deliberately from the existing first-passing replacement-rank
//! selector. Optimality is only within the declared local-fit/width family, not
//! over all nonlinear fits or physical/circuit error sources. Supplied factors
//! must already be in the actual physically orthonormal target frame.

use qemicore_common::{Result, ctx::Ctx, units::Energy};
use qemicore_tensor::dense::Matrix;

use super::{Settings as WidthSettings, invalid};
use crate::thc;

/// Version of the rank-major complete search and its tie-breaking rule.
pub const METHOD: &str = "native-thc-rank-width-allocation/1";

/// Explicit independent-fit family, with all width controls specified.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Target, inherited bound and inclusive widths. The inherited bound must
    /// exclude THC fitting, which is recomputed and added separately here.
    pub widths: WidthSettings,
    /// Minimum rank; at least the spatial orbital count.
    pub min_rank: usize,
    /// Maximum rank, at most n(n+1)/2, inclusive.
    pub max_rank: usize,
    /// Same local-fit settings and objective for every independent rank.
    pub fit: thc::Settings,
}

/// One independently fitted rank and its complete finite-width history.
#[derive(Debug)]
pub struct Rank {
    /// Rank, local termination, accepted steps, residuals and replacement bound.
    pub fit: thc::rank::Candidate,
    /// Every declared width triple. Its fixed_bound is inherited + replacement.
    /// Lambda and scalar restoration belong to this particular fitted operator.
    pub allocation: super::Selection,
}

/// Entire searched family and the actual winning fit, if one is feasible.
#[derive(Debug)]
pub struct Selection<'a> {
    /// Original controls; the fixed bound excludes per-rank replacement.
    pub settings: Settings,
    /// Rank-major histories, including all unsuccessful width candidates.
    pub ranks: Vec<Rank>,
    /// (Rank-history index, width-history index) minimizing total Toffolis,
    /// qubits, steps, rank, coefficient, orbital and preparation widths.
    pub selected: Option<(usize, usize)>,
    /// The actual selected fit, moved without refitting. None when exhausted.
    pub fit: Option<thc::Factorization<'a>>,
    // Exact retained metadata and conservative fit envelope, including small
    // outputs skipped by the fitter's thresholded tensor reservations.
    _storage: Ctx,
}

/// Whole-search peak beyond caller-owned h and original factor matrices.
/// Includes all rank/width histories, initial leaves, incumbent and current
/// native fit envelopes, precision work and an exact retained-fit reservation.
/// # Errors
/// Refuses malformed controls/shapes and address-space/count overflow.
pub fn workspace_bytes(n: usize, factors: usize, settings: Settings) -> Result<u64> {
    let (fit, history, leaves, ranks) = sizes(n, factors, settings)?;
    let widths = super::history_bytes(settings.widths)?;
    let precision = super::workspace_bytes(n, settings.max_rank, settings.widths)?;
    fit.checked_mul(3)
        .and_then(|v| v.checked_add(history))
        .and_then(|v| v.checked_add(leaves))
        .and_then(|v| v.checked_add(precision))
        .and_then(|v| v.checked_add((ranks - 1).checked_mul(widths)?))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("rank-family workspace overflow"))
}

/// Fit and search every rank, even when the first rank is already feasible.
/// Native local stopping remains separate from feasibility; no partial optimum
/// is returned on any fitting/scientific error or cancellation.
/// # Errors
/// Refuses malformed/nonfinite factors/h, invalid controls, memory exhaustion,
/// failed fits, numerical overflow and cancellation. Exhaustion is not an error.
pub fn select<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    settings: Settings,
) -> Result<Selection<'a>> {
    ctx.check_cancelled()?;
    let n = one_body.rows();
    validate_matrices(ctx, one_body, vectors)?;
    let (fit_bytes, history, _, count) = sizes(n, vectors.len(), settings)?;
    ctx.memory()
        .check(workspace_bytes(n, vectors.len(), settings)?)?;
    let storage = ctx.reserve_memory(
        fit_bytes
            .checked_add(history)
            .ok_or_else(|| invalid("retained family storage overflow"))?,
    )?;
    let count = usize::try_from(count).map_err(|_| invalid("rank count exceeds address space"))?;
    let mut ranks = Vec::with_capacity(count);
    let mut selected = None;
    let mut best_key = None;
    let mut winner = None;
    let progress = ctx.child("thc-rank-allocation");
    for rank in settings.min_rank..=settings.max_rank {
        ctx.check_cancelled()?;
        let fit = fit_rank(ctx, vectors, n, rank, settings.fit)?;
        let diagnostics = diagnostics(&fit);
        let fixed =
            settings.widths.fixed_bound.as_hartree() + diagnostics.replacement_bound.as_hartree();
        if !fixed.is_finite() {
            return Err(invalid("inherited plus fitting bound overflow"));
        }
        let allocation = super::select(
            ctx,
            one_body,
            &fit,
            WidthSettings {
                fixed_bound: Energy::hartree(fixed),
                ..settings.widths
            },
        )?;
        if let Some(index) = allocation.selected {
            let (t, q, steps, c, o, p) = allocation
                .candidates
                .get(index)
                .and_then(super::cost_key)
                .ok_or_else(|| qemicore_common::QError::Internal {
                    location: METHOD.into(),
                    message: "selected width lacks feasible counts".into(),
                })?;
            let key = (t, q, steps, rank, c, o, p);
            if best_key.is_none_or(|old| key < old) {
                selected = Some((ranks.len(), index));
                best_key = Some(key);
                winner = Some(fit);
            }
        }
        ranks.push(Rank {
            fit: diagnostics,
            allocation,
        });
        progress.progress(
            Some(rank as u64),
            Some(fixed),
            Some(ranks.len() as f64 / count as f64),
        );
        ctx.check_cancelled()?;
    }
    ctx.check_cancelled()?;
    Ok(Selection {
        settings,
        ranks,
        selected,
        fit: winner,
        _storage: storage,
    })
}

fn fit_rank<'a>(
    ctx: &'a Ctx,
    vectors: &[Matrix<f64>],
    n: usize,
    rank: usize,
    settings: thc::Settings,
) -> Result<thc::Factorization<'a>> {
    let bytes = leaf_bytes(n, rank)?;
    let _initial = ctx.reserve_memory(bytes)?;
    let initial = thc::pair_leaves(ctx, n, rank)?;
    thc::fit_thc(ctx, vectors, &initial, settings)
}

fn diagnostics(fit: &thc::Factorization<'_>) -> thc::rank::Candidate {
    thc::rank::Candidate {
        rank: fit.leaves().cols(),
        stop: fit.stop,
        accepted_steps: fit.loss_history.len() - 1,
        relative_residual: fit.relative_residual,
        factor_relative_residual: fit.factor_relative_residual,
        replacement_bound: Energy::hartree(fit.replacement_error.magnitude()),
    }
}

fn sizes(n: usize, factors: usize, s: Settings) -> Result<(u64, u64, u64, u64)> {
    if s.min_rank < n || s.min_rank > s.max_rank {
        return Err(invalid(
            "rank family requires n <= min_rank <= max_rank <= n(n+1)/2",
        ));
    }
    // Reuse native layout, fit/width and maximum-rank domain checks.
    super::workspace_bytes(n, s.min_rank, s.widths)?;
    let fit = thc::fit_workspace_bytes(n, s.max_rank, factors, s.fit)?;
    let count = u64::try_from(s.max_rank - s.min_rank + 1)
        .map_err(|_| invalid("rank history count overflow"))?;
    let history = count
        .checked_mul(1024)
        .ok_or_else(|| invalid("rank history overflow"))?;
    Ok((fit, history, leaf_bytes(n, s.max_rank)?, count))
}

fn leaf_bytes(n: usize, rank: usize) -> Result<u64> {
    n.checked_mul(rank)
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| u64::try_from(v).ok())
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("initial leaf storage overflow"))
}

fn validate_matrices(ctx: &Ctx, h: &Matrix<f64>, vectors: &[Matrix<f64>]) -> Result<()> {
    if vectors.is_empty() || h.rows() != h.cols() || !h.all_finite() {
        return Err(invalid(
            "require finite square h and nonempty matching factors",
        ));
    }
    for matrix in std::iter::once(h).chain(vectors) {
        ctx.check_cancelled()?;
        if matrix.rows() != h.rows() || matrix.cols() != h.rows() || !matrix.all_finite() {
            return Err(invalid("factors must be finite matching square matrices"));
        }
        let scale = matrix.max_abs();
        if scale > 0.0 {
            for p in 0..matrix.rows() {
                ctx.check_cancelled()?;
                for q in 0..p {
                    if (matrix.get(p, q) / scale - matrix.get(q, p) / scale).abs() > 1e-12 {
                        return Err(invalid("h and input factors must be symmetric"));
                    }
                }
            }
        }
    }
    Ok(())
}
