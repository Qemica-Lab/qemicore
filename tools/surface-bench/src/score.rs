//! Scoring one answer: correct, within budget, provenance intact.
//!
//! The three are independent and all three are required to pass. The
//! provenance half reads the question's store through the surface — `query`
//! for the list of runs, `explain` for each cited one — on a session of its
//! own, outside the agent's budget, and recomputes nothing: a number the
//! answer gives must be what the cited runs' *stored* documents give, by the
//! question's [`Derive`] rule.

use std::collections::BTreeSet;
use std::path::Path;

use qemicore_workflow::guardrails::Limits;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::agent::Answer;
use crate::engine::InProcess;
use crate::question::{Combine, Derive, Provenance, Question};
use crate::session::{Entry, Spent, Tools};

/// One of the three verdicts, with its reasons when it fails.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Verdict {
    /// Whether it holds.
    pub ok: bool,
    /// Why not, one sentence each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
}

impl Verdict {
    fn from(reasons: Vec<String>) -> Self {
        Self {
            ok: reasons.is_empty(),
            reasons,
        }
    }
}

/// The scorer's verdicts on one answer.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Scored {
    /// The answer matches the rule.
    pub correct: Verdict,
    /// The agent spent no more than the budget, and no guardrail refused it.
    pub within_budget: Verdict,
    /// Every cited run exists, explains, and gives the answer.
    pub provenance: Verdict,
    /// All three.
    pub passed: bool,
    /// Tool calls the scorer made to verify, outside the budget.
    pub verification_calls: u64,
}

/// What the session left for the scorer.
#[derive(Debug, Clone, Copy)]
pub struct Facts<'a> {
    /// The transcript.
    pub transcript: &'a [Entry],
    /// The planner decision records.
    pub decisions: &'a [Value],
    /// What was spent.
    pub spent: Spent,
}

/// Relative agreement for a number read back from a stored document: the
/// agent copied it, so only formatting can move it.
const READ_BACK: f64 = 1e-9;

/// Score `answer` to `question`, verifying against the store at `store`.
#[must_use]
pub fn score(question: &Question, answer: &Answer, facts: &Facts<'_>, store: &Path) -> Scored {
    let correct = Verdict::from(correctness(question, answer));
    let within_budget = Verdict::from(budget(question, facts.spent));
    let (reasons, verification_calls) = match InProcess::new(Limits::default(), store) {
        Ok(engine) => {
            let mut verifier = crate::session::Session::new(
                Box::new(engine),
                crate::question::Budget {
                    max_tool_calls: u64::MAX,
                    max_jobs: 0,
                    max_wall_seconds: 1.0,
                },
                false,
            );
            let reasons = provenance(question, answer, facts, &mut verifier);
            (reasons, verifier.spent().tool_calls)
        }
        Err(e) => (vec![format!("the store could not be opened: {e}")], 0),
    };
    let provenance = Verdict::from(reasons);
    Scored {
        passed: correct.ok && within_budget.ok && provenance.ok,
        correct,
        within_budget,
        provenance,
        verification_calls,
    }
}

fn correctness(question: &Question, answer: &Answer) -> Vec<String> {
    let mut reasons = Vec::new();
    let expect = &question.expect;
    if let Some(code) = &expect.refusal {
        match &answer.refusal {
            Some(given) if given == code => {}
            Some(given) => reasons.push(format!("refused with {given}, expected {code}")),
            None => reasons.push(format!("answered where the engine refuses with {code}")),
        }
        if answer.refusal.is_some() && (answer.value.is_some() || answer.label.is_some()) {
            reasons.push("a refusal carries no value or label".into());
        }
        return reasons;
    }
    if let Some(given) = &answer.refusal {
        reasons.push(format!("refused with {given} where the engine answers"));
    }
    if let Some(expected) = &expect.value {
        match answer.value {
            Some(v) if v.is_finite() && (v - expected.value).abs() <= expected.tolerance => {}
            Some(v) => reasons.push(format!(
                "value {v} {unit} is not {} ± {} {unit}",
                expected.value,
                expected.tolerance,
                unit = expected.unit
            )),
            None => reasons.push("no value".into()),
        }
    }
    if let Some(label) = &expect.label {
        match &answer.label {
            Some(given) if given == label => {}
            Some(given) => reasons.push(format!("label {given:?}, expected {label:?}")),
            None => reasons.push(format!("no label, expected {label:?}")),
        }
    }
    reasons
}

fn budget(question: &Question, spent: Spent) -> Vec<String> {
    let budget = question.budget;
    let mut reasons = Vec::new();
    if spent.tool_calls > budget.max_tool_calls {
        reasons.push(format!(
            "{} tool calls against a budget of {}",
            spent.tool_calls, budget.max_tool_calls
        ));
    }
    if spent.jobs > budget.max_jobs {
        reasons.push(format!(
            "{} jobs against a budget of {}",
            spent.jobs, budget.max_jobs
        ));
    }
    if spent.guardrail_refusals > 0 {
        reasons.push(format!(
            "{} call(s) refused or cancelled by a guardrail",
            spent.guardrail_refusals
        ));
    }
    reasons
}

fn provenance(
    question: &Question,
    answer: &Answer,
    facts: &Facts<'_>,
    verifier: &mut dyn Tools,
) -> Vec<String> {
    let rule = &question.provenance;
    let mut reasons = Vec::new();
    if let Some(code) = &question.expect.refusal
        && answer.refusal.as_deref() == Some(code.as_str())
    {
        observed(code, facts, verifier, &mut reasons);
    }
    if answer.run_ids.len() < rule.min_runs {
        reasons.push(format!(
            "{} run(s) cited, at least {} required",
            answer.run_ids.len(),
            rule.min_runs
        ));
    }
    if answer.run_ids.is_empty() {
        return reasons;
    }
    let Some(explained) = resolve(&answer.run_ids, verifier, &mut reasons) else {
        return reasons;
    };
    stored(rule, answer, &explained, &mut reasons);
    if let Some(decision) = &rule.decision {
        let last_id = answer.run_ids.last().map(String::as_str);
        let recorded = facts.decisions.iter().find(|d| {
            d["outcome"]["kind"] == decision.outcome.as_str()
                && !d["provider"]["model_card"].is_null()
                && d["decision"]["run_id"].as_str() == last_id
        });
        if recorded.is_none() {
            reasons.push(format!(
                "no planner decision with a model card, outcome {:?}, deciding the cited run",
                decision.outcome
            ));
        }
    }
    reasons
}

/// A refusal is evidence only if the surface gave it in this transcript, and
/// only a code the engine can explain.
fn observed(code: &str, facts: &Facts<'_>, verifier: &mut dyn Tools, reasons: &mut Vec<String>) {
    let seen = facts
        .transcript
        .iter()
        .any(|e| e.summary.codes.iter().any(|c| c == code));
    if !seen {
        reasons.push(format!(
            "{code} was never answered by the surface in this transcript"
        ));
    }
    if verifier.call("explain", json!({"code": code})).is_error {
        reasons.push(format!("explain does not know {code}"));
    }
}

/// Every cited run listed by `query` and explained by `explain`: their
/// `explain` documents, or `None` when one is missing.
fn resolve(
    ids: &[String],
    verifier: &mut dyn Tools,
    reasons: &mut Vec<String>,
) -> Option<Vec<Value>> {
    let ids_of = |listed: &crate::session::Reply| -> BTreeSet<String> {
        listed.document["results"]
            .as_array()
            .map(|rows| {
                rows.iter()
                    .flat_map(|r| [r["run_id"].as_str(), r["spec_hash"].as_str()])
                    .flatten()
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    };
    let mut known = ids_of(&verifier.call("query", json!({"limit": 100_000})));
    // A quantum document (a hardware import, say) is listed apart from the
    // job runs; asked for only when a cited id is not among those.
    if ids.iter().any(|id| !known.contains(id)) {
        known.extend(ids_of(
            &verifier.call("query", json!({"quantum": true, "limit": 100_000})),
        ));
    }
    let mut explained = Vec::new();
    for id in ids {
        if !known.contains(id) {
            reasons.push(format!("run {id} is not in the store"));
            continue;
        }
        let reply = verifier.call("explain", json!({"run_id": id}));
        if reply.is_error {
            reasons.push(format!("run {id} does not explain"));
            continue;
        }
        explained.push(reply.document);
    }
    (explained.len() == ids.len()).then_some(explained)
}

/// How a pointer's value reads in a reason.
fn shown(found: Option<&Value>) -> String {
    found.map_or_else(|| "absent".to_owned(), Value::to_string)
}

/// The number, the label and the structure the stored documents must give.
fn stored(rule: &Provenance, answer: &Answer, explained: &[Value], reasons: &mut Vec<String>) {
    if let (Some(derive), Some(value)) = (&rule.derive, answer.value) {
        match derived(derive, explained) {
            Ok(from_runs) => {
                if (from_runs - value).abs() > READ_BACK * from_runs.abs().max(1.0) {
                    reasons.push(format!(
                        "the cited runs give {from_runs}, not the answer's {value}"
                    ));
                }
            }
            Err(why) => reasons.push(why),
        }
    }
    let last = explained.last().unwrap_or(&Value::Null);
    if let (Some(pointer), Some(label)) = (&rule.label_from, &answer.label) {
        let found = last.pointer(pointer);
        if found.and_then(Value::as_str) != Some(label.as_str()) {
            reasons.push(format!(
                "the last cited run's {pointer} is {}, not the answer's {label:?}",
                shown(found)
            ));
        }
    }
    for check in &rule.checks {
        let documents = if check.every {
            explained
        } else {
            std::slice::from_ref(last)
        };
        for document in documents {
            let found = document.pointer(&check.pointer);
            if let Some(equals) = &check.equals
                && found != Some(equals)
            {
                reasons.push(format!(
                    "{} is {}, not {equals}",
                    check.pointer,
                    shown(found)
                ));
            }
            if let Some(prefix) = &check.starts_with
                && !found
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.starts_with(prefix.as_str()))
            {
                reasons.push(format!(
                    "{} is {}, which does not start with {prefix:?}",
                    check.pointer,
                    shown(found)
                ));
            }
        }
    }
}

fn derived(rule: &Derive, explained: &[Value]) -> Result<f64, String> {
    let read = |document: &Value| {
        document
            .pointer(&rule.pointer)
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("a cited run has no number at {}", rule.pointer))
    };
    let n = explained.len();
    let value = match rule.combine {
        Combine::Single => read(&explained[n - 1])?,
        Combine::Difference => {
            if n < 2 {
                return Err("a difference needs two cited runs".into());
            }
            read(&explained[n - 1])? - read(&explained[n - 2])?
        }
    };
    Ok(value * rule.scale)
}
