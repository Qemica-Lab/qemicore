//! Bounded provenance of the actual orthonormal-frame selection, not an energy budget.
use super::{InteractionFit, InteractionInfo, InteractionSpec, Result, invalid, selection, thc};
use qemicore_common::{
    error::{Severity, Warning},
    schema::{
        interaction::InteractionSelection,
        result::{ThcRankCandidateInfo, ThcRankSearchInfo},
    },
};

const CONVENTION: &str = "retained-full-rank-canonical-thc/1";
const FRAME: &str = "full_canonical_overlap";
const LIMITS: &str = "Native f64 fixed-normal-ordered-h replacement expression in the full canonical overlap frame; not an outward-rounded certificate, local-SCF-root error bound or correlated-energy bound. Source Cholesky, basis, overlap-map roundoff, correlation, active-space and finite-register errors remain separate. No automatic interaction-family choice or joint complete-error allocation.";
const WARNING: &str = "THC_RANK_TARGET_NOT_REACHED";
const STAGE: &str = "interaction/thc/rank";

pub(super) fn workspace_bytes(n: usize, maximum: usize) -> Result<u64> {
    if !(1..=128).contains(&n) || maximum < n || maximum > n * (n + 1) / 2 {
        return Err(invalid(
            "full-space THC rank ceiling must lie between n and n(n+1)/2",
        ));
    }
    u64::try_from(maximum - n + 1)
        .ok()
        .and_then(|count| count.checked_mul(1024))
        .and_then(|v| v.checked_add(2 << 20))
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .ok_or_else(|| invalid("selection report workspace overflow"))
}

fn stop(value: thc::Stop) -> &'static str {
    match value {
        thc::Stop::ResidualTarget => "residual_target",
        thc::Stop::Stationary => "stationary",
        thc::Stop::IterationLimit => "iteration_limit",
        thc::Stop::LineSearchStalled => "line_search_stalled",
    }
}

pub(super) fn fit(value: &thc::Factorization<'_>) -> InteractionFit {
    InteractionFit {
        stop: stop(value.stop).into(),
        relative_residual: value.relative_residual,
        factor_relative_residual: value.factor_relative_residual,
        gradient_norm: value.gradient_norm,
        metric_ratio: value.metric_ratio,
        loss_history: value.loss_history.clone(),
    }
}

pub(super) fn build(
    value: &selection::Selected<'_, '_>,
    controls: thc::rank::Controls,
    threshold: f64,
) -> InteractionSelection {
    InteractionSelection {
        convention: CONVENTION.into(),
        fit_frame: FRAME.into(),
        orbitals: value.frame.q.rows(),
        linear_dependency_threshold: threshold,
        identity_tolerance: selection::frame::ACCEPTANCE,
        metric_residual: value.frame.metric_residual,
        inverse_residual: value.frame.inverse_residual,
        orthogonalizer_hash: value.frame.q_hash.clone(),
        inverse_map_hash: value.frame.back_hash.clone(),
        rank_search: ThcRankSearchInfo {
            method: thc::rank::METHOD.into(),
            replacement_target_ha: controls.replacement_target.as_hartree(),
            min_rank: controls.min_rank,
            max_rank: controls.max_rank,
            selected_rank: value.search.fit.leaves().cols(),
            met: value.search.met,
            candidates: value
                .search
                .candidates
                .iter()
                .map(|candidate| ThcRankCandidateInfo {
                    rank: candidate.rank,
                    stop: stop(candidate.stop).into(),
                    accepted_steps: candidate.accepted_steps,
                    relative_residual: candidate.relative_residual,
                    factor_relative_residual: candidate.factor_relative_residual,
                    replacement_bound_ha: candidate.replacement_bound.as_hartree(),
                })
                .collect(),
        },
        replacement_bound_ha: value.search.fit.replacement_error.magnitude(),
        limitations: LIMITS.into(),
    }
}

fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.
}

/// Bound untrusted arrays/strings before hashing or comparing the expected
/// native recomputation. Internal coherence does not replace that recomputation.
pub(super) fn bounded(source: &InteractionInfo) -> bool {
    let request = match &source.request {
        InteractionSpec::Thc {
            replacement_target_ha: Some(target),
            rank,
            objective,
            ..
        } => {
            if objective.as_ref().is_some_and(|v| v.len() > 16) {
                return false;
            }
            Some((target.as_hartree(), *rank))
        }
        _ => None,
    };
    let Some((target, maximum)) = request else {
        return source.selection.is_none();
    };
    let (Some(s), Some(fit)) = (&source.selection, &source.thc) else {
        return false;
    };
    let n = s.orbitals;
    if workspace_bytes(n, maximum).is_err()
        || !target.is_finite()
        || target <= 0.
        || s.convention != CONVENTION
        || s.fit_frame != FRAME
        || s.limitations != LIMITS
        || !s.linear_dependency_threshold.is_finite()
        || s.linear_dependency_threshold <= 0.
        || s.identity_tolerance.to_bits() != selection::frame::ACCEPTANCE.to_bits()
        || [s.metric_residual, s.inverse_residual]
            .iter()
            .any(|&v| !nonnegative(v) || v > s.identity_tolerance)
        || [&s.orthogonalizer_hash, &s.inverse_map_hash]
            .iter()
            .any(|h| h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit()))
        || !nonnegative(s.replacement_bound_ha)
        || s.rank_search.method != thc::rank::METHOD
        || s.rank_search.min_rank != n
        || s.rank_search.max_rank != maximum
        || s.rank_search.replacement_target_ha.to_bits() != target.to_bits()
        || s.rank_search.candidates.is_empty()
        || s.rank_search.candidates.len() > maximum - n + 1
        || fit.loss_history.is_empty()
        || fit.loss_history.len() > 10_001
        || fit.loss_history.iter().any(|&v| !nonnegative(v))
        || !nonnegative(fit.gradient_norm)
        || !fit.metric_ratio.is_finite()
        || fit.metric_ratio <= 0.
        || fit.metric_ratio > 1.
    {
        return false;
    }
    let Ok(settings) = super::config::fit_settings(&source.request) else {
        return false;
    };
    decision_matches(s, fit, settings.max_iterations)
}

fn decision_matches(s: &InteractionSelection, fit: &InteractionFit, max_steps: usize) -> bool {
    let search = &s.rank_search;
    if search.candidates.iter().enumerate().any(|(i, c)| {
        c.rank != search.min_rank + i
            || c.accepted_steps > max_steps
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
            .any(|&v| !nonnegative(v))
    }) {
        return false;
    }
    let passing = search
        .candidates
        .iter()
        .position(|c| c.replacement_bound_ha <= search.replacement_target_ha);
    let chosen = if search.met {
        let Some(index) = passing else {
            return false;
        };
        if index + 1 != search.candidates.len() {
            return false;
        }
        index
    } else {
        if passing.is_some() || search.candidates.len() != search.max_rank - search.min_rank + 1 {
            return false;
        }
        let mut best = 0;
        for i in 1..search.candidates.len() {
            if search.candidates[i].replacement_bound_ha
                < search.candidates[best].replacement_bound_ha
            {
                best = i;
            }
        }
        best
    };
    let selected = &search.candidates[chosen];
    selected.rank == search.selected_rank
        && selected.stop == fit.stop
        && selected.accepted_steps == fit.loss_history.len() - 1
        && selected.relative_residual.to_bits() == fit.relative_residual.to_bits()
        && selected.factor_relative_residual.to_bits() == fit.factor_relative_residual.to_bits()
        && selected.replacement_bound_ha.to_bits() == s.replacement_bound_ha.to_bits()
}

fn warning(source: &InteractionInfo) -> Option<Warning> {
    let s = source.selection.as_ref()?;
    if s.rank_search.met {
        return None;
    }
    Some(Warning {
        code: WARNING.into(),
        severity: Severity::Warning,
        stage: STAGE.into(),
        message: format!(
            "No tested retained THC rank met the {:.6e} Ha replacement allowance. All consumers use rank {} with the best measured bound {:.6e} Ha in the full canonical overlap frame; this is an unmet allowance, not total energy accuracy.",
            s.rank_search.replacement_target_ha,
            s.rank_search.selected_rank,
            s.replacement_bound_ha
        ),
    })
}

pub(super) fn warn_unmet(source: &InteractionInfo, warnings: &mut Vec<Warning>) {
    if let Some(value) = warning(source) {
        warnings.push(value);
    }
}

pub(super) fn warnings_current(source: &InteractionInfo, warnings: &[Warning]) -> bool {
    let mut actual = warnings.iter().filter(|w| w.code == WARNING);
    match (warning(source), actual.next()) {
        (None, None) => true,
        (Some(expected), Some(actual_warning)) => {
            matches!(actual_warning.severity, Severity::Warning)
                && actual_warning.stage == expected.stage
                && actual_warning.message == expected.message
                && actual.next().is_none()
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "selection_report/tests.rs"]
mod tests;
