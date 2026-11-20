//! Ordinary-job automatic diagnostics, independent of Ewald and legacy detection.
use super::invalid;
use qemicore_common::{
    Result,
    ctx::Ctx,
    error::{Severity, Warning},
    schema::{
        automatic_symmetry::{
            Spec,
            report::{Decision, Report},
        },
        job::JobSpec,
    },
};
use qemicore_pbc::{Crystal, symmetry::automatic};

pub(super) fn memory(spec: &JobSpec) -> Result<Option<automatic::MemoryPlan>> {
    spec.cell
        .as_ref()
        .and_then(|cell| cell.automatic_symmetry.as_ref().map(|s| (cell, s)))
        .map(|(cell, s)| automatic::memory_plan(cell.charges_e.len(), s))
        .transpose()
}

// The caller holds R within its result allowance before copying the read-only
// native document. The native owner and its own R drop before this helper returns.
pub(super) fn analyze(
    ctx: &Ctx,
    crystal: &Crystal,
    settings: Option<&Spec>,
) -> Result<Option<Report>> {
    let Some(settings) = settings else {
        return Ok(None);
    };
    let report = automatic::run_report(ctx, crystal, settings)?;
    let owned = report.document().clone();
    ctx.check_cancelled()?;
    Ok(Some(owned))
}

pub(super) fn warning(report: &Report) -> Option<Warning> {
    let decision = match &report.decision {
        Decision::Selected { .. } => return None,
        Decision::NoCandidates => "no faithful candidates",
        Decision::Unresolved => "an undominated candidate remains unresolved",
        Decision::AmbiguousGroups => "inequivalent maximal groups remain",
        Decision::AmbiguousWitnesses => "no single donor validates the equivalent frontier",
    };
    Some(Warning {
        code: "AUTOMATIC_SYMMETRY_UNSELECTED".into(),
        severity: Severity::Warning,
        stage: "symmetry/automatic".into(),
        message: format!(
            "No diagnostic geometry selected: {decision}. The original Ewald cell and charges are unchanged; this is not physical infeasibility."
        ),
    })
}

pub(super) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or_else(|| {
        invalid(
            "cell.automatic_symmetry",
            "combined workflow/report storage size overflow",
        )
    })
}
