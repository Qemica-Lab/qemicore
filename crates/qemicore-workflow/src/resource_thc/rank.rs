//! Rank-decision rendering and fail-closed cache checks.
use super::{stop_name, thc};
use crate::settings::ThcSettings;
use qemicore_common::schema::result::{ThcFitInfo, ThcRankCandidateInfo, ThcRankSearchInfo};

pub(super) fn validate(n: usize, rank: usize) -> qemicore_common::Result<()> {
    let maximum = n
        .checked_add(1)
        .and_then(|a| n.checked_mul(a))
        .map(|a| a / 2);
    if rank < n || maximum.is_none_or(|maximum| rank > maximum) {
        return Err(qemicore_common::QError::InvalidInput {
            field: "task.encoding.thc.rank".into(),
            message: format!(
                "rank must be between {n} and n(n+1)/2 in the actual full/active spatial basis"
            ),
        });
    }
    Ok(())
}

pub(super) fn controls(s: ThcSettings, n: usize) -> Option<thc::rank::Controls> {
    s.replacement_target.map(|target| thc::rank::Controls {
        min_rank: n,
        max_rank: s.rank,
        replacement_target: target,
        fit: s.fit,
    })
}

pub(super) fn diagnostics(
    s: &thc::rank::Selection<'_>,
    settings: ThcSettings,
) -> ThcRankSearchInfo {
    ThcRankSearchInfo {
        method: thc::rank::METHOD.into(),
        replacement_target_ha: settings
            .replacement_target
            .expect("search was requested")
            .as_hartree(),
        min_rank: s.fit.leaves().rows(),
        max_rank: settings.rank,
        selected_rank: s.fit.leaves().cols(),
        met: s.met,
        candidates: s
            .candidates
            .iter()
            .map(|c| ThcRankCandidateInfo {
                rank: c.rank,
                stop: stop_name(c.stop).into(),
                accepted_steps: c.accepted_steps,
                relative_residual: c.relative_residual,
                factor_relative_residual: c.factor_relative_residual,
                replacement_bound_ha: c.replacement_bound.as_hartree(),
            })
            .collect(),
    }
}

pub(super) fn current(fit: &ThcFitInfo, settings: ThcSettings, rank: usize, n: usize) -> bool {
    let Some(target) = settings.replacement_target else {
        return fit.rank_search.is_none() && rank == settings.rank;
    };
    let Some(s) = &fit.rank_search else {
        return false;
    };
    if s.method != thc::rank::METHOD
        || s.min_rank != n
        || s.max_rank != settings.rank
        || s.selected_rank != rank
        || s.replacement_target_ha.to_bits() != target.as_hartree().to_bits()
        || n == 0
        || n > s.max_rank
        || s.candidates.is_empty()
        || s.candidates.len() > s.max_rank - n + 1
    {
        return false;
    }
    if s.candidates.iter().enumerate().any(|(i, c)| {
        c.rank != n + i
            || c.accepted_steps > settings.fit.max_iterations
            || !matches!(
                c.stop.as_str(),
                "residual_target" | "stationary" | "iteration_limit" | "line_search_stalled"
            )
            || [
                c.relative_residual,
                c.factor_relative_residual,
                c.replacement_bound_ha,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
    }) {
        return false;
    }
    let first_passing = s
        .candidates
        .iter()
        .position(|c| c.replacement_bound_ha <= target.as_hartree());
    let index = if s.met {
        let Some(index) = first_passing else {
            return false;
        };
        if index + 1 != s.candidates.len() {
            return false;
        }
        index
    } else {
        if first_passing.is_some() || s.candidates.len() != s.max_rank - n + 1 {
            return false;
        }
        let mut best = 0;
        for i in 1..s.candidates.len() {
            if s.candidates[i].replacement_bound_ha < s.candidates[best].replacement_bound_ha {
                best = i;
            }
        }
        best
    };
    let chosen = &s.candidates[index];
    chosen.rank == rank
        && chosen.stop == fit.stop
        && chosen.accepted_steps == fit.accepted_steps
        && chosen.relative_residual.to_bits() == fit.relative_residual.to_bits()
        && chosen.replacement_bound_ha.to_bits() == fit.replacement_error.magnitude().to_bits()
        && chosen.factor_relative_residual.to_bits()
            == fit
                .factor_relative_residual
                .unwrap_or(fit.relative_residual)
                .to_bits()
}
