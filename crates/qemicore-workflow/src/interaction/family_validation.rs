//! Bounded borrowed history checks before native replay, never a cache certificate.
//! The outer reader must separately bound bytes before deserializing any result.
use super::{
    family_config::Resolved,
    family_decision::{Decision, Outcome},
    family_driver::Selected,
    family_history,
    resource::digest,
    selection::frame,
};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        interaction_family::{Candidate, report},
        result::CalcResult,
    },
};

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.interaction.family.history".into(),
        message: message.into(),
    }
}

fn hash(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|c| c.is_ascii_hexdigit())
}

fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.
}

/// No owned copy of untrusted history; mutation is excluded by the borrow.
pub(super) struct Checked<'a>(&'a report::Selection);

impl Checked<'_> {
    /// Caller must perform fresh native replay under the current request and
    /// execution profile. Internal metadata agreement alone cannot call this.
    /// Any carried attachment is outside this result/history-only comparison.
    pub(super) fn matches_native<T>(
        &self,
        ctx: &Ctx,
        stored: &CalcResult,
        native: &Selected<T>,
    ) -> Result<bool> {
        ctx.check_cancelled()?;
        if self.0 != native.report() {
            return Ok(false);
        }
        // PartialEq intentionally treats signed zeros as equal. Bind the exact
        // bounded wire representation as well, using no materialized JSON copy.
        let domain = "retained-family-comparison-history/1";
        if digest::hash(ctx, self.0, domain)? != digest::hash(ctx, native.report(), domain)? {
            return Ok(false);
        }
        let expected = &self.0.candidates[self.0.selected_candidate].payload_hash;
        let actual = family_history::payload_hash(ctx, native.result())?;
        if expected != &actual {
            return Ok(false);
        }
        Ok(family_history::payload_hash(ctx, stored)? == actual)
    }
}

/// Constant-space validation against trusted canonical request/actual AO shape.
/// Comparisons bound strings/vectors before iteration; no history serialization,
/// clone, integral evaluation or untrusted-request canonicalization occurs here.
pub(super) fn check<'a>(
    ctx: &Ctx,
    controls: &Resolved,
    orbitals: usize,
    dependency_threshold: f64,
    value: &'a report::Selection,
) -> Result<Checked<'a>> {
    ctx.check_cancelled()?;
    controls.check_shape(orbitals)?;
    if value.method != super::family_allocation::method(value.allocation)
        || value.limitations != super::family_allocation::limits(value.allocation)
        || value
            .allocation
            .is_some_and(|p| !p.requested.iter().any(|&v| v))
        || value.candidates.len() != controls.spec().candidates.len()
        || value.request != *controls.spec()
    {
        return Err(invalid("history protocol or canonical request mismatch"));
    }
    check_frame(&value.frame, orbitals, dependency_threshold)?;
    let mut decision = Decision::new(controls.spec().replacement_target_ha)?;
    for (index, entry) in value.candidates.iter().enumerate() {
        ctx.check_cancelled()?;
        check_entry(controls, orbitals, index, entry)?;
        check_eligibility(value.allocation, &entry.rows)?;
        let (choice, _) =
            decision.consider_recorded(ctx, entry.replacement_bound_ha, &entry.rows)?;
        if entry.best_row != choice.row || entry.provider_met != choice.provider_met {
            return Err(invalid("candidate row or allowance decision mismatch"));
        }
    }
    let choice = decision.choice().ok_or_else(|| invalid("empty history"))?;
    let outcome = match choice.outcome {
        Outcome::Met => report::Outcome::Met,
        Outcome::UnmetAllowance => report::Outcome::UnmetAllowance,
        Outcome::NoCostableEncoding => report::Outcome::NoCostableEncoding,
    };
    if value.selected_candidate != choice.candidate
        || value.selected_encoding != choice.row
        || value.provider_met != choice.provider_met
        || value.outcome != outcome
    {
        return Err(invalid("complete selection decision mismatch"));
    }
    ctx.check_cancelled()?;
    Ok(Checked(value))
}

fn check_eligibility(policy: Option<report::AllocationPolicy>, rows: &[report::Row]) -> Result<()> {
    use report::AllocationEligibility as E;
    for row in rows {
        let valid = match (policy, row.allocation) {
            (None, None) => true,
            (Some(p), Some(E::Reference)) => !super::family_allocation::enabled(p, row.encoding),
            (Some(p), Some(E::Feasible | E::Exhausted)) => {
                super::family_allocation::enabled(p, row.encoding)
            }
            _ => false,
        };
        if !valid {
            return Err(invalid("row eligibility and allocation policy disagree"));
        }
    }
    Ok(())
}

fn check_frame(value: &report::Frame, orbitals: usize, threshold: f64) -> Result<()> {
    if !threshold.is_finite()
        || threshold <= 0.
        || value.orbitals != orbitals
        // These are identity-bearing controls, not approximate numerical results.
        || value.linear_dependency_threshold.to_bits() != threshold.to_bits()
        || value.identity_tolerance.to_bits() != frame::ACCEPTANCE.to_bits()
        || !nonnegative(value.metric_residual)
        || value.metric_residual > frame::ACCEPTANCE
        || !nonnegative(value.inverse_residual)
        || value.inverse_residual > frame::ACCEPTANCE
        || !hash(&value.orthogonalizer_hash)
        || !hash(&value.inverse_map_hash)
    {
        return Err(invalid("invalid canonical source-frame record"));
    }
    Ok(())
}

fn check_entry(
    controls: &Resolved,
    n: usize,
    index: usize,
    value: &report::Evaluation,
) -> Result<()> {
    // Native Cholesky's admitted domain is ordered AO pairs (n²), even though
    // symmetry usually yields a smaller rank. Fixed THC leaves have their own
    // n(n+1)/2 limit, already checked through the trusted canonical controls.
    let factors = n * n; // trusted shape was checked before entry iteration
    if value.candidate != controls.spec().candidates[index]
        || !hash(&value.retained_hash)
        || !hash(&value.resource_frame_hash)
        || !hash(&value.resource_factors_hash)
        || !hash(&value.payload_hash)
        || value.rows.len() > 3
    {
        return Err(invalid("invalid candidate identity, order or row count"));
    }
    match value.candidate {
        Candidate::Spectral { .. } => {
            if value.fit.is_some() || value.spectral_eigenvectors.is_none_or(|v| v > n * factors) {
                return Err(invalid("invalid spectral fit summary"));
            }
        }
        Candidate::Thc { .. } => {
            if value.spectral_eigenvectors.is_some() {
                return Err(invalid("THC candidate has spectral diagnostics"));
            }
            check_fit(controls, value.fit.as_ref())?;
        }
    }
    for row in &value.rows {
        if row.rank == 0 || row.rank > factors {
            return Err(invalid("encoding rank outside source domain"));
        }
        match row.encoding {
            report::Encoding::DoubleFactorization => {
                if !row
                    .eigenvectors
                    .is_some_and(|v| v >= row.rank && v <= n * row.rank)
                {
                    return Err(invalid("invalid DF eigenvector count"));
                }
            }
            report::Encoding::SingleFactorization | report::Encoding::TensorHypercontraction => {
                if row.eigenvectors.is_some() {
                    return Err(invalid("unexpected encoding eigenvector count"));
                }
            }
        }
        if row.encoding == report::Encoding::TensorHypercontraction
            && value.candidate != (Candidate::Thc { rank: row.rank })
        {
            return Err(invalid(
                "THC row does not use its actual fixed candidate rank",
            ));
        }
    }
    Ok(())
}

fn check_fit(controls: &Resolved, value: Option<&report::Fit>) -> Result<()> {
    let fit = value.ok_or_else(|| invalid("missing THC fit summary"))?;
    let settings = controls
        .spec()
        .thc
        .as_ref()
        .ok_or_else(|| invalid("missing THC controls"))?;
    let native = controls
        .fit()
        .ok_or_else(|| invalid("missing native THC controls"))?;
    if Some(fit.objective) != settings.objective
        || fit.accepted_steps > native.max_iterations
        || !nonnegative(fit.relative_residual)
        || !nonnegative(fit.factor_relative_residual)
        || !nonnegative(fit.gradient_norm)
        || !fit.metric_ratio.is_finite()
        || fit.metric_ratio <= native.metric_cutoff
        || fit.metric_ratio > 1.
    {
        return Err(invalid("invalid bounded THC diagnostics"));
    }
    // Same precedence as the native local optimizer, including a zero ceiling.
    let valid_stop = if fit.relative_residual <= native.residual_target {
        fit.stop == report::Stop::ResidualTarget
    } else if fit.gradient_norm <= native.gradient_tolerance {
        fit.stop == report::Stop::Stationary
    } else if fit.accepted_steps == native.max_iterations {
        fit.stop == report::Stop::IterationLimit
    } else {
        fit.stop == report::Stop::LineSearchStalled
    };
    if !valid_stop {
        return Err(invalid(
            "THC stop does not match its native controls and diagnostics",
        ));
    }
    Ok(())
}
