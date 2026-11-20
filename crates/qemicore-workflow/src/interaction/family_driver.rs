//! Sequential native candidate construction, actual evaluation and owned selection.
//! Ordinary request/cache dispatch remains a separate integration boundary.
use super::{
    family_config::Resolved,
    family_decision::{Decision, Outcome},
    family_history, family_provider,
    selection::frame,
};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{interaction_family::report, result::CalcResult},
};
use qemicore_tensor::dense::Matrix;

#[derive(Clone, Copy)]
pub(super) struct Settings {
    pub allocation: Option<report::AllocationPolicy>,
    pub dependency_threshold: f64,
    /// Caller-proven bound for one owned native result and any unowned attachment,
    /// excluding all scratch. Independently owned attachments need their own
    /// simultaneous admission in the caller's whole-workflow envelope.
    /// Initially use the complete existing one-candidate workflow shape price.
    pub result_bytes: u64,
}

struct Owned<T> {
    // The existing result allowance funds the payload. Keep it indirect while
    // provider/selection/cache frames coexist with nested conformer work;
    // debug-build move temporaries must not replicate it on each caller stack.
    value: Box<CalcResult>,
    attachment: T,
    // Fields drop in declaration order: value/attachment before their quota.
    _memory: Ctx,
}

pub(super) struct Selected<T = ()> {
    value: Owned<T>,
    report: report::Selection,
    _history: Ctx,
}

#[cfg(test)]
impl Selected {
    /// Only the outer workflow return transfers storage to caller ownership.
    /// Move the actual winner and history while both funded guards remain live.
    pub(super) fn into_result(self, ctx: &Ctx) -> Result<CalcResult> {
        self.with_result(ctx, Ok)
    }

    /// Keep the actual selected payload and history funded through the outer
    /// cache/audit adapter, including its fallible finalization.
    pub(super) fn with_result(
        self,
        ctx: &Ctx,
        consume: impl FnOnce(CalcResult) -> Result<CalcResult>,
    ) -> Result<CalcResult> {
        self.with_attachment(ctx, |result, ()| consume(result))
    }
}

impl<T> Selected<T> {
    /// Finalize the actual winner and its attachment together, while result and
    /// history quotas remain live. The attachment is neither cloned nor rebuilt;
    /// any independent quota it owns travels with it into the callback. Returning
    /// unowned storage is an explicit outer caller handoff, not cache validation.
    pub(super) fn with_attachment<R>(
        mut self,
        ctx: &Ctx,
        consume: impl FnOnce(CalcResult, T) -> Result<R>,
    ) -> Result<R> {
        let expected = self.report.candidates[self.report.selected_candidate]
            .payload_hash
            .clone();
        super::family_result::attach(&mut self.value.value, self.report)?;
        if family_history::payload_hash(ctx, &self.value.value)? != expected {
            return Err(invalid("family decoration changed the winning payload"));
        }
        ctx.check_cancelled()?;
        consume(*self.value.value, self.value.attachment)
    }
    pub(super) fn result(&self) -> &CalcResult {
        &self.value.value
    }
    pub(super) fn report(&self) -> &report::Selection {
        &self.report
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.interaction.family".into(),
        message: message.into(),
    }
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("family selection workspace overflow"))
}

/// Additional peak beyond caller-owned AO inputs and consumer scratch.
pub(super) fn workspace_bytes(
    n: usize,
    factors: usize,
    controls: &Resolved,
    settings: Settings,
) -> Result<u64> {
    if settings.result_bytes == 0
        || !settings.dependency_threshold.is_finite()
        || settings.dependency_threshold <= 0.
    {
        return Err(invalid(
            "positive result allowance and finite positive overlap threshold required",
        ));
    }
    let count = controls.spec().candidates.len();
    let mut provider = 0;
    for index in 0..count {
        provider = provider.max(family_provider::workspace_bytes(
            n, factors, controls, index,
        )?);
    }
    let history = family_history::workspace_bytes(count)?;
    add(
        add(frame::workspace_bytes(n, factors)?, provider)?,
        add(history, add(settings.result_bytes, settings.result_bytes)?)?,
    )
}

/// Carry a caller-funded attachment with every actual native candidate. Choice
/// and history bind only CalcResult, exactly as on the attachment-free path;
/// attachments are not serialized, hashed or certified by this driver. Losing
/// attachments drop before their result allowance, including on later errors.
pub(super) fn run_with_attachment<T>(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    controls: &Resolved,
    settings: Settings,
    mut evaluate: impl FnMut(
        usize,
        &frame::Frame<'_>,
        &family_provider::Candidate<'_, '_>,
    ) -> Result<(CalcResult, T)>,
) -> Result<Selected<T>> {
    ctx.check_cancelled()?;
    ctx.memory().check(workspace_bytes(
        overlap.rows(),
        vectors.len(),
        controls,
        settings,
    )?)?;
    let history = ctx.reserve_memory(family_history::workspace_bytes(
        controls.spec().candidates.len(),
    )?)?;
    let frame = frame::build(ctx, overlap, vectors, settings.dependency_threshold)?;
    let mut records = Vec::with_capacity(controls.spec().candidates.len());
    let mut decision = Decision::new(controls.spec().replacement_target_ha)?;
    let mut best = None;
    for index in 0..controls.spec().candidates.len() {
        ctx.check_cancelled()?;
        let memory = ctx.reserve_memory(settings.result_bytes)?;
        let (result, attachment, record, replace) =
            family_provider::with_provider(ctx, &frame, controls, index, |candidate| {
                let (result, attachment) = evaluate(index, &frame, &candidate)?;
                let result = Box::new(result);
                let rows = super::family_allocation::rows(ctx, &result, settings.allocation)?;
                let (choice, replace) =
                    decision.consider_recorded(ctx, candidate.replacement_bound, &rows)?;
                let record =
                    family_history::record(ctx, controls, &candidate, &result, choice, rows)?;
                Ok((result, attachment, record, replace))
            })?;
        records.push(record);
        if replace {
            best = Some(Owned {
                value: result,
                attachment,
                _memory: memory,
            });
        }
    }
    let choice = decision
        .choice()
        .ok_or_else(|| invalid("no evaluated candidate"))?;
    if decision.seen() != controls.spec().candidates.len() {
        return Err(invalid("incomplete candidate history"));
    }
    let report = report::Selection {
        allocation: settings.allocation,
        method: super::family_allocation::method(settings.allocation).into(),
        request: controls.spec().clone(),
        frame: report::Frame {
            orbitals: overlap.rows(),
            linear_dependency_threshold: settings.dependency_threshold,
            identity_tolerance: frame::ACCEPTANCE,
            metric_residual: frame.metric_residual,
            inverse_residual: frame.inverse_residual,
            orthogonalizer_hash: frame.q_hash.clone(),
            inverse_map_hash: frame.back_hash.clone(),
        },
        candidates: records,
        selected_candidate: choice.candidate,
        selected_encoding: choice.row,
        provider_met: choice.provider_met,
        outcome: match choice.outcome {
            Outcome::Met => report::Outcome::Met,
            Outcome::UnmetAllowance => report::Outcome::UnmetAllowance,
            Outcome::NoCostableEncoding => report::Outcome::NoCostableEncoding,
        },
        limitations: super::family_allocation::limits(settings.allocation).into(),
    };
    ctx.check_cancelled()?;
    Ok(Selected {
        value: best.ok_or_else(|| invalid("no retained candidate result"))?,
        report,
        _history: history,
    })
}
