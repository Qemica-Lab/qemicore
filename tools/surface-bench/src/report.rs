//! The report: per question and in total, as JSON and as Markdown — the
//! artefact published with each release beside the accuracy numbers.

use std::fmt::Write as _;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::agent::{AgentIdentity, Answer};
use crate::question::{Budget, Skill};
use crate::score::Scored;
use crate::session::{Entry, Spent};

/// Schema identifier of a [`Report`].
pub const REPORT_SCHEMA: &str = "surface-bench-report/0.1";

/// One run of the benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Report {
    /// [`REPORT_SCHEMA`].
    pub schema: String,
    /// The engine version the surface reported on `initialize`.
    pub engine_version: String,
    /// The question set's schema.
    pub questions_schema: String,
    /// The engine version the set's values were pinned with.
    pub questions_pinned_with: String,
    /// The set's content hash (BLAKE3 of its canonical JSON).
    pub questions_hash: String,
    /// The agent that sat it.
    pub agent: AgentIdentity,
    /// How the surface was reached: `in_process` or `served`.
    pub backend: String,
    /// The totals.
    pub totals: Totals,
    /// Every question, in the set's order.
    pub results: Vec<QuestionResult>,
}

/// Totals over the questions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Totals {
    /// Questions in the set.
    pub questions: usize,
    /// Questions scored: the set less the skipped.
    pub scored: usize,
    /// Questions skipped, each with its reason.
    pub skipped: usize,
    /// Answers correct.
    pub correct: usize,
    /// Answers within budget.
    pub within_budget: usize,
    /// Answers with provenance intact.
    pub provenance_intact: usize,
    /// Answers passing all three.
    pub passed: usize,
    /// `passed / scored`, or 0 when nothing was scored.
    pub score: f64,
    /// Tool calls the agent made over all questions.
    pub tool_calls: u64,
    /// Jobs the agent ran over all questions.
    pub jobs: u64,
}

/// One question's outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuestionResult {
    /// The question's id.
    pub id: String,
    /// What it exercises.
    pub skill: Skill,
    /// Why it was not asked, when it was not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
    /// The budget.
    pub budget: Budget,
    /// What the agent spent.
    pub spent: Spent,
    /// Measured wall time of the agent's answer, seconds. Reported, never
    /// scored: it depends on the machine.
    pub wall_seconds: f64,
    /// The answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<Answer>,
    /// The verdicts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scored: Option<Scored>,
    /// Planner decision records, with their model-card references.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decisions: Vec<Value>,
    /// The tool calls, in order.
    pub transcript: Vec<Entry>,
}

impl Totals {
    /// Sum `results`.
    #[must_use]
    pub fn of(results: &[QuestionResult]) -> Self {
        let mut totals = Self {
            questions: results.len(),
            ..Self::default()
        };
        for r in results {
            totals.tool_calls += r.spent.tool_calls;
            totals.jobs += r.spent.jobs;
            let Some(scored) = &r.scored else {
                totals.skipped += 1;
                continue;
            };
            totals.scored += 1;
            totals.correct += usize::from(scored.correct.ok);
            totals.within_budget += usize::from(scored.within_budget.ok);
            totals.provenance_intact += usize::from(scored.provenance.ok);
            totals.passed += usize::from(scored.passed);
        }
        if totals.scored > 0 {
            totals.score = totals.passed as f64 / totals.scored as f64;
        }
        totals
    }
}

fn mark(ok: bool) -> &'static str {
    if ok { "yes" } else { "**no**" }
}

impl Report {
    /// The Markdown rendering.
    #[must_use]
    pub fn markdown(&self) -> String {
        let t = &self.totals;
        let mut out = String::new();
        let _ = writeln!(out, "# Tool-surface benchmark\n");
        let _ = writeln!(
            out,
            "Agent **{}** {} — {}. Engine {} ({} surface); questions pinned with {}, hash `{}`.\n",
            self.agent.name,
            self.agent.version,
            self.agent.description,
            self.engine_version,
            self.backend.replace('_', "-"),
            self.questions_pinned_with,
            &self.questions_hash[..self.questions_hash.len().min(16)],
        );
        let _ = writeln!(
            out,
            "**{}/{} passed** ({:.0}%): {} correct, {} within budget, {} with provenance intact; {} skipped. {} tool calls, {} jobs.\n",
            t.passed,
            t.scored,
            t.score * 100.0,
            t.correct,
            t.within_budget,
            t.provenance_intact,
            t.skipped,
            t.tool_calls,
            t.jobs
        );
        let _ = writeln!(
            out,
            "| question | skill | correct | within budget | provenance | calls / budget | jobs / budget | passed |"
        );
        let _ = writeln!(out, "|---|---|---|---|---|---|---|---|");
        for r in &self.results {
            let skill = serde_json::to_value(r.skill)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            match &r.scored {
                Some(s) => {
                    let _ = writeln!(
                        out,
                        "| `{}` | {skill} | {} | {} | {} | {} / {} | {} / {} | {} |",
                        r.id,
                        mark(s.correct.ok),
                        mark(s.within_budget.ok),
                        mark(s.provenance.ok),
                        r.spent.tool_calls,
                        r.budget.max_tool_calls,
                        r.spent.jobs,
                        r.budget.max_jobs,
                        mark(s.passed),
                    );
                }
                None => {
                    let _ = writeln!(
                        out,
                        "| `{}` | {skill} | — | — | — | — | — | skipped |",
                        r.id
                    );
                }
            }
        }
        self.failures(&mut out);
        self.skips(&mut out);
        self.decisions(&mut out);
        out
    }

    /// Each failing question with every reason it failed.
    fn failures(&self, out: &mut String) {
        let failures: Vec<&QuestionResult> = self
            .results
            .iter()
            .filter(|r| r.scored.as_ref().is_some_and(|s| !s.passed))
            .collect();
        if !failures.is_empty() {
            let _ = writeln!(out, "\n## Why the failures failed\n");
            for r in failures {
                let Some(s) = &r.scored else { continue };
                let reasons: Vec<&String> = s
                    .correct
                    .reasons
                    .iter()
                    .chain(&s.within_budget.reasons)
                    .chain(&s.provenance.reasons)
                    .collect();
                let _ = writeln!(
                    out,
                    "- `{}`: {}",
                    r.id,
                    reasons
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join("; ")
                );
            }
        }
    }

    /// Each skipped question with its reason.
    fn skips(&self, out: &mut String) {
        let skipped: Vec<&QuestionResult> = self
            .results
            .iter()
            .filter(|r| r.skipped.is_some())
            .collect();
        if !skipped.is_empty() {
            let _ = writeln!(out, "\n## Skipped\n");
            for r in skipped {
                let _ = writeln!(
                    out,
                    "- `{}`: {}",
                    r.id,
                    r.skipped.as_deref().unwrap_or_default()
                );
            }
        }
    }

    /// The planner decision records.
    fn decisions(&self, out: &mut String) {
        let decisions: Vec<(&str, &Value)> = self
            .results
            .iter()
            .flat_map(|r| r.decisions.iter().map(move |d| (r.id.as_str(), d)))
            .collect();
        if !decisions.is_empty() {
            let _ = writeln!(out, "\n## Planner decisions\n");
            let _ = writeln!(
                out,
                "| question | provider | model card | outcome | plan used | overridden or refused |"
            );
            let _ = writeln!(out, "|---|---|---|---|---|---|");
            for (id, d) in decisions {
                let outcome = d["outcome"]["kind"].as_str().unwrap_or("?");
                let reason = d["outcome"]["reason"].as_str().unwrap_or("");
                let other = if outcome == "refused" {
                    format!(
                        "proposal {} refused: {reason}",
                        d["proposal"]["level"].as_str().unwrap_or("?")
                    )
                } else {
                    d["deterministic"]["level"]
                        .as_str()
                        .map(|l| format!("default {l}"))
                        .unwrap_or_default()
                };
                let _ = writeln!(
                    out,
                    "| `{id}` | {} {} ({}) | {} | {outcome} | {} | {other} |",
                    d["provider"]["id"].as_str().unwrap_or("?"),
                    d["provider"]["version"].as_str().unwrap_or("?"),
                    d["provider"]["kind"].as_str().unwrap_or("?"),
                    d["provider"]["model_card"]["model_id"]
                        .as_str()
                        .unwrap_or("none"),
                    d["decision"]["level"].as_str().unwrap_or("?"),
                );
            }
        }
    }
}
