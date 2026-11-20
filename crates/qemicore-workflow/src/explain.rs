//! `explain`: any run id or any code, answered from the sources that already
//! hold the answer.
//!
//! **A code** — an error, a warning or a guardrail — is answered from three
//! tables: the published error catalogue ([`crate::code_catalogue`]), the
//! warning catalogue in [`warnings`], and [`crate::guardrails::GUARDRAIL_CODES`].
//! Warnings, unlike errors, are not a Rust enum: they are raised as string
//! literals across this crate. The warning table is therefore held to the
//! source by a gate (`tests/agent_surface.rs`): every code string the crate
//! raises must have an entry, and every entry must still be raised.
//!
//! **A run id** is answered from the store: what was asked (the caller's
//! intent and experiment, the target, and the request itself for a campaign
//! row — the content-addressed cache keeps the hash of the resolved request,
//! not the request), what ran (the resolved level), why that level (the
//! contract's rationale and accounting), what was refused or warned and the
//! ways through, and the budget with its dominant term and applicability
//! verdict ([`uncertainty`]). The stored document travels with it.

pub mod uncertainty;
pub mod warnings;

use std::path::Path;

use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::remediation::Remediation;
use qemicore_common::schema::result::{CalcResult, ContractInfo, Status};
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::query::QueryRow;
pub use uncertainty::UncertaintyReport;
pub use warnings::{WARNING_CODES, WarningEntry};

/// Schema identifier of a [`CodeExplanation`].
pub const EXPLAIN_CODE_SCHEMA: &str = "explain-code/0.1";
/// Schema identifier of a [`RunExplanation`].
pub const EXPLAIN_RUN_SCHEMA: &str = "explain-run/0.1";

/// Which namespace a code belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeKind {
    /// A refusal or failure: the result's `error`, with an exit code.
    Error,
    /// A degraded capability on a result that still exists.
    Warning,
    /// A ceiling of the session's guardrails.
    Guardrail,
}

/// One code explained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeExplanation {
    /// [`EXPLAIN_CODE_SCHEMA`].
    pub schema: String,
    /// The code, as documents spell it.
    pub code: String,
    /// Error, warning or guardrail. A code that is both an error and a
    /// warning (a stability failure can be either) is explained as both: the
    /// error here, the warning under `also`.
    pub kind: CodeKind,
    /// The process exit status, for an error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    /// What it means.
    pub meaning: String,
    /// The conditions that raise it.
    pub raised_when: String,
    /// Where it is raised: modules of the workflow crate, for a warning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raised_by: Option<String>,
    /// The way through, in a sentence; empty when the source names none.
    pub way_through: String,
    /// Whether a result carrying the code also carries typed remediation —
    /// JSON patches against the job, computed from it — in `remediation`.
    pub remediated: bool,
    /// The same code's entry in another namespace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub also: Option<Box<CodeExplanation>>,
}

/// When an error is raised, in a sentence per catalogue entry: the conditions
/// behind the published meaning.
fn error_conditions(code: &str) -> (&'static str, &'static str) {
    match code {
        "SCF_NO_CONV" => (
            "The SCF reached its iteration limit with the commutator residual above the threshold.",
            "Second-order steps, a level shift, damping, or a check of the multiplicity (the result's remediation carries patches).",
        ),
        "SCF_UNSTABLE" => (
            "The stability analysis found a negative eigenvalue of the orbital Hessian: the SCF converged to a saddle point.",
            "Follow the instability (--stability follow), or for a restricted reference run UHF.",
        ),
        "TARGET_UNREACHABLE" => (
            "No level of the accuracy contract's ladder claims the requested task.target, or none does within task.budget.",
            "A looser target, a larger budget, or a pinned level; the remediation computes each from the ladder.",
        ),
        "MEM_EXCEEDED" => (
            "An allocation, or the plan's memory need, is above the context's memory ceiling.",
            "Density fitting or integral-direct Fock builds, or the ceiling that would fit.",
        ),
        "CANCELLED" => (
            "The context's cancellation token was set: a signal, a cancel file, a protocol cancellation, or a guardrail's wall-time ceiling.",
            "Run again; a guardrail cancellation names its ceiling in the guardrail report.",
        ),
        "INVALID_INPUT" => (
            "A field of the request is malformed, contradictory or out of range; the error names the field.",
            "Correct the named field; contradictions carry a patch for each way out.",
        ),
        "UNSUPPORTED" => (
            "The request is well formed but asks for something this build does not compute.",
            "The remediation names the supported alternative where one exists.",
        ),
        "NUMERIC" => (
            "A numerical procedure failed: a singular matrix, a non-finite value, or a cache audit mismatch.",
            "",
        ),
        "OPT_NO_CONV" => (
            "A geometry optimization reached its cycle limit with the force or displacement above threshold.",
            "More cycles, or a better starting geometry.",
        ),
        "IO" => ("A file or the store could not be read or written.", ""),
        _ => ("An internal invariant failed; this is a bug.", ""),
    }
}

/// Explain a code, from whichever catalogue holds it. Case-insensitive.
/// `None` for a code no catalogue holds.
#[must_use]
pub fn explain_code(code: &str) -> Option<CodeExplanation> {
    let upper = code.to_ascii_uppercase();
    let remediated = crate::remediation::REMEDIATED_CODES
        .iter()
        .any(|c| c.eq_ignore_ascii_case(&upper));
    let warning = WARNING_CODES
        .iter()
        .find(|entry| entry.code == upper)
        .map(|entry| CodeExplanation {
            schema: EXPLAIN_CODE_SCHEMA.into(),
            code: entry.code.into(),
            kind: CodeKind::Warning,
            exit_code: None,
            meaning: entry.meaning.into(),
            raised_when: entry.raised_when.into(),
            raised_by: Some(entry.raised_by.into()),
            way_through: entry.way_through.into(),
            remediated,
            also: None,
        });
    let error = crate::code_catalogue_document()
        .codes
        .into_iter()
        .find(|entry| entry.code == upper)
        .map(|entry| {
            let (raised_when, way_through) = error_conditions(&entry.code);
            CodeExplanation {
                schema: EXPLAIN_CODE_SCHEMA.into(),
                code: entry.code,
                kind: CodeKind::Error,
                exit_code: Some(entry.exit_code),
                meaning: entry.meaning,
                raised_when: raised_when.into(),
                raised_by: None,
                way_through: way_through.into(),
                remediated,
                also: warning.clone().map(Box::new),
            }
        });
    if error.is_some() {
        return error;
    }
    if warning.is_some() {
        return warning;
    }
    crate::guardrails::GUARDRAIL_CODES
        .iter()
        .find(|(name, _, _)| *name == upper)
        .map(|(name, meaning, raised_when)| CodeExplanation {
            schema: EXPLAIN_CODE_SCHEMA.into(),
            code: (*name).into(),
            kind: CodeKind::Guardrail,
            exit_code: None,
            meaning: (*meaning).into(),
            raised_when: (*raised_when).into(),
            raised_by: Some("guardrails".into()),
            way_through: "The guardrail report's remediation names it: retry after the stated wait, change the job, or have the operator raise the ceiling.".into(),
            remediated: true,
            also: None,
        })
}

/// What the request was, as far as the store can say.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Asked {
    /// `task.intent`, verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent: Option<String>,
    /// `task.experiment`, verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<String>,
    /// The accuracy target, when the contract chose the level, in kcal/mol.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_kcal_per_mol: Option<f64>,
    /// The compute budget given to the contract, seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_seconds: Option<f64>,
    /// The request as submitted, when the store holds it (a campaign row).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<JobSpec>,
    /// Why `request` is absent, when it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_unavailable: Option<String>,
}

/// What ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ran {
    /// Level of theory as it ran.
    pub level: String,
    /// Molecular formula.
    pub formula: String,
    /// `ok`, `warn` or `fail`.
    pub status: Status,
    /// Engine version.
    pub version: String,
    /// Whether the result was served from the cache.
    pub cached: bool,
    /// Wall time of the original calculation, seconds.
    pub wall_seconds: f64,
}

/// Why this level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Why {
    /// `pinned`, or the contract's sentence.
    pub rationale: String,
    /// The contract's accounting, when a target chose the level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract: Option<ContractInfo>,
}

/// A warning on the result with its catalogue entry and its ways through.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WarningExplained {
    /// The code.
    pub code: String,
    /// Where it arose.
    pub stage: String,
    /// The result's own message.
    pub message: String,
    /// The catalogue's meaning; absent for a code the catalogue lacks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meaning: Option<String>,
    /// The result's remediations keyed to this code.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remediation: Vec<Remediation>,
}

/// What was refused.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Refused {
    /// The error, as the result carries it.
    pub error: QError,
    /// Its catalogue meaning.
    pub meaning: String,
    /// The result's remediations keyed to its code.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remediation: Vec<Remediation>,
}

/// One run explained.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunExplanation {
    /// [`EXPLAIN_RUN_SCHEMA`].
    pub schema: String,
    /// The run id.
    pub run_id: String,
    /// What was asked.
    pub asked: Asked,
    /// What ran.
    pub ran: Ran,
    /// Why this level.
    pub why: Why,
    /// The refusal or failure, when there was one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refused: Option<Refused>,
    /// Every warning, explained.
    pub warnings: Vec<WarningExplained>,
    /// The budget, its dominant term and the applicability verdict.
    pub uncertainty: UncertaintyReport,
    /// The row `query` lists, when the run came from a store.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row: Option<QueryRow>,
    /// The result document, as stored.
    pub result: CalcResult,
}

/// Explain a result document on its own — a `result.json`, or one just run.
#[must_use]
pub fn explain_result(result: &CalcResult) -> RunExplanation {
    let keyed = |code: &str| -> Vec<Remediation> {
        result
            .remediation
            .iter()
            .filter(|way| way.trigger == code)
            .cloned()
            .collect()
    };
    let contract = result.plan.contract.as_ref();
    RunExplanation {
        schema: EXPLAIN_RUN_SCHEMA.into(),
        run_id: result.run.id.clone(),
        asked: Asked {
            intent: result.run.intent.clone(),
            experiment: result.run.experiment.clone(),
            target_kcal_per_mol: contract.map(|c| Energy::hartree(c.target).as_kcal_per_mol()),
            budget_seconds: contract.and_then(|c| c.budget_seconds),
            request: None,
            request_unavailable: Some(
                "a result document records the resolved request's hash (its run id), not the request"
                    .into(),
            ),
        },
        ran: Ran {
            level: result.plan.level.clone(),
            formula: result.formula.clone(),
            status: result.status,
            version: result.run.version.clone(),
            cached: result.run.cached,
            wall_seconds: result.run.wall_seconds,
        },
        why: Why {
            rationale: result.plan.rationale.clone(),
            contract: result.plan.contract.clone(),
        },
        refused: result.error.as_ref().map(|error| Refused {
            error: error.clone(),
            meaning: explain_code(error.code())
                .map(|e| e.meaning)
                .unwrap_or_default(),
            remediation: keyed(error.code()),
        }),
        warnings: result
            .warnings
            .iter()
            .map(|warning| WarningExplained {
                code: warning.code.clone(),
                stage: warning.stage.clone(),
                message: warning.message.clone(),
                meaning: explain_code(&warning.code).map(|e| e.meaning),
                remediation: keyed(&warning.code),
            })
            .collect(),
        uncertainty: uncertainty::for_result(result),
        row: None,
        result: result.clone(),
    }
}

/// Explain a run in the store or campaign at `path`, by run id or full
/// content hash. `Ok(None)` when the file holds no such run.
///
/// # Errors
/// As [`crate::query::explain`].
pub fn explain_run(path: &Path, run_id: &str) -> Result<Option<RunExplanation>> {
    let Some(found) = crate::query::explain(path, run_id)? else {
        return Ok(None);
    };
    let mut explained = explain_result(&found.result);
    if found.row.origin == "campaign" {
        let campaign = crate::container::sqlite::Campaign::open(path)?;
        let payload: Option<String> = campaign
            .connection()
            .query_row(
                "SELECT payload FROM job WHERE spec_hash = ?1 ORDER BY id LIMIT 1",
                params![found.row.spec_hash],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| QError::Io {
                path: path.display().to_string(),
                message: format!("read the campaign's request: {e}"),
            })?;
        if let Some(payload) = payload {
            explained.asked.request = Some(JobSpec::from_json(&payload)?);
            explained.asked.request_unavailable = None;
        }
    } else {
        explained.asked.request_unavailable = Some(
            "the content-addressed store keeps the result and the hash of the resolved request, \
             not the request; a campaign row carries it"
                .into(),
        );
    }
    explained.row = Some(found.row);
    Ok(Some(explained))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_namespace_answers_and_unknown_codes_do_not() {
        let error = explain_code("mem_exceeded").unwrap();
        assert_eq!(error.kind, CodeKind::Error);
        assert_eq!(error.exit_code, Some(12));
        assert!(error.remediated);
        let guardrail = explain_code("GUARDRAIL_RATE").unwrap();
        assert_eq!(guardrail.kind, CodeKind::Guardrail);
        let warning = explain_code("CALIBRATION_OUT_OF_DOMAIN").unwrap();
        assert_eq!(warning.kind, CodeKind::Warning);
        assert!(explain_code("NO_SUCH_CODE").is_none());
    }

    #[test]
    fn the_warning_catalogue_is_sorted_and_unique() {
        for pair in WARNING_CODES.windows(2) {
            assert!(
                pair[0].code < pair[1].code,
                "{} then {}",
                pair[0].code,
                pair[1].code
            );
        }
        for entry in WARNING_CODES {
            assert!(
                !entry.meaning.is_empty() && !entry.raised_when.is_empty(),
                "{}",
                entry.code
            );
        }
    }
}
