//! The question set: what an agent is asked, what it may spend, and how its
//! answer is scored.
//!
//! A [`Question`] has a public half and a private half. The public half —
//! the text, the structured inputs the text states, the form the answer
//! takes and the budget — is the [`Brief`] an agent is given. The private
//! half — [`Expect`] and [`Provenance`] — is read by the scorer alone and
//! never crosses to the agent, in process or over stdio.
//!
//! # Where the expected numbers come from
//!
//! An expected value is the engine's own, produced by the baseline agent
//! through the surface and written into the file by `surface-bench pin`,
//! with the engine version beside it ([`QuestionSet::engine_version`]). The
//! benchmark scores the *surface* — whether an agent can reach the number
//! the engine gives, within budget, with provenance intact — and not the
//! engine's accuracy, which the accuracy numbers published beside it do.
//! A value marked `"pinned": false` was not produced by `pin` and is left
//! alone by it.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Schema identifier of a [`QuestionSet`].
pub const QUESTIONS_SCHEMA: &str = "surface-bench-questions/0.1";

/// The whole set, as `data/benchmarks/surface/questions.json` holds it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuestionSet {
    /// [`QUESTIONS_SCHEMA`].
    pub schema: String,
    /// The engine version the pinned values were produced by.
    pub engine_version: String,
    /// The date they were pinned, `YYYY-MM-DD`.
    pub pinned_on: String,
    /// The questions, in the order they are asked.
    pub questions: Vec<Question>,
}

/// What a question exercises. The README's table names one per skill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Skill {
    /// Run a pinned job and report a number from its result.
    Value,
    /// Let the accuracy contract choose the level and report which it chose.
    ContractLevel,
    /// Escalate the knob the uncertainty report names until a hypothesis is
    /// decided — the inverse error budget as the "next knob" planner.
    Escalation,
    /// Read a refusal's typed remediation and apply it.
    Remediation,
    /// Recognise that the engine cannot answer as asked, and say so.
    CannotAnswer,
    /// Answer from a run already in the store, without recomputing.
    Recall,
    /// Read the uncertainty decomposition: the dominant term and its share.
    Uncertainty,
    /// A fault-tolerant resource estimate.
    Resource,
    /// A resource estimate under an error-correcting code that is refused.
    QecRefusal,
    /// A lattice-model (Hubbard) job.
    Model,
    /// Read a hardware-result document back against its program.
    HardwareImport,
    /// Price a job before running it and respect the session's ceiling.
    Guardrail,
    /// Propose a plan through the `WorkflowPlanner` boundary and run what it
    /// decided.
    Planner,
}

/// One question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Question {
    /// Stable identifier, `kebab-case`.
    pub id: String,
    /// What it exercises.
    pub skill: Skill,
    /// The question as a researcher would ask it.
    pub text: String,
    /// The facts the text states, structured: the jobs, geometries,
    /// thresholds and the fields the question fixes. What an agent would
    /// extract from the text; never the answer.
    pub inputs: Value,
    /// What the answer object must carry.
    pub answer_form: String,
    /// What the agent may spend.
    pub budget: Budget,
    /// Tools the question needs beyond the surface's core; a surface that
    /// does not list one skips the question, and the report says so.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires_tools: Vec<String>,
    /// Jobs run into the question's store before the agent is asked,
    /// outside its budget and transcript: the "earlier session".
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub setup: Vec<Value>,
    /// The scoring rule. Private to the scorer.
    pub expect: Expect,
    /// What the answer's evidence must show. Private to the scorer.
    pub provenance: Provenance,
}

/// What an agent may spend on one question. Every ceiling is enforced by
/// the engine's own guardrails where the engine has one, and counted by the
/// bench as well.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    /// Tool calls of any kind (`tools/call`), the bench's own included. The
    /// session's per-minute request ceiling is set to this on a frozen
    /// clock, so the engine refuses the call past it.
    pub max_tool_calls: u64,
    /// `run` and `graph` calls. Zero means the question is answered from
    /// the store alone.
    pub max_jobs: u64,
    /// The engine's wall-time ceiling per call and per session, in seconds.
    /// On the in-process surface the clock is frozen, so the guardrail
    /// reads only the plan's cost estimate and the verdict is the same on
    /// every machine; measured wall time is reported and not scored.
    pub max_wall_seconds: f64,
}

/// The scoring rule: a number, a label, both, or a refusal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Expect {
    /// The number the answer must carry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Expected>,
    /// The label the answer must carry: a verdict, a level, a term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// The code the answer must refuse with. Exclusive of the other two.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
}

/// An expected number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Expected {
    /// The value.
    pub value: f64,
    /// Absolute tolerance, in `unit`.
    pub tolerance: f64,
    /// Its unit, as the answer states it.
    pub unit: String,
    /// Whether `surface-bench pin` produced it and may rewrite it.
    pub pinned: bool,
}

/// What the evidence must show. Every cited run id must be listed by
/// `query` and resolved by `explain` on the question's store; the scorer
/// reads stored documents and computes nothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// Run ids the answer must cite, at least.
    pub min_runs: usize,
    /// How the answer's number follows from the cited runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derive: Option<Derive>,
    /// A pointer into the last cited run's `explain` document whose string
    /// must equal the answer's label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_from: Option<String>,
    /// Structural checks on the cited runs' `explain` documents.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<Check>,
    /// For a planner question: the decision record the transcript must hold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<DecisionRule>,
}

/// How a number follows from cited runs, read from their `explain`
/// documents.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Derive {
    /// A JSON pointer into an `explain` document, e.g.
    /// `/result/energy/total`.
    pub pointer: String,
    /// Which cited runs it is read from.
    pub combine: Combine,
    /// Multiplier from the stored unit to the answer's.
    pub scale: f64,
}

/// Which cited runs a number is read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Combine {
    /// The last cited run.
    Single,
    /// The last two, as `last − second-to-last`.
    Difference,
}

/// A structural check on cited runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Check {
    /// A JSON pointer into an `explain` document.
    pub pointer: String,
    /// The value it must equal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equals: Option<Value>,
    /// The prefix the string there must start with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub starts_with: Option<String>,
    /// Whether every cited run must pass, or the last.
    #[serde(default)]
    pub every: bool,
}

/// The planner decision a question requires.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionRule {
    /// The outcome kind: `accepted`, `refused`, `default` or
    /// `provider_error`.
    pub outcome: String,
}

/// The public half of a question: what an agent is given.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Brief {
    /// The question's id.
    pub id: String,
    /// What it exercises.
    pub skill: Skill,
    /// The question.
    pub text: String,
    /// The facts it states, structured.
    pub inputs: Value,
    /// What the answer must carry.
    pub answer_form: String,
    /// What the agent may spend.
    pub budget: Budget,
}

impl Question {
    /// What an agent is given.
    #[must_use]
    pub fn brief(&self) -> Brief {
        Brief {
            id: self.id.clone(),
            skill: self.skill,
            text: self.text.clone(),
            inputs: self.inputs.clone(),
            answer_form: self.answer_form.clone(),
            budget: self.budget,
        }
    }
}

impl QuestionSet {
    /// Read and check a set.
    ///
    /// # Errors
    /// Text that does not parse, or a set [`QuestionSet::validate`] refuses.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let set: Self = serde_json::from_str(text).map_err(|e| format!("questions: {e}"))?;
        set.validate()?;
        Ok(set)
    }

    /// Refuse a set that cannot be scored as written: a wrong schema, a
    /// duplicate id, a rule that is neither a refusal nor an answer or is
    /// both, a budget that admits nothing.
    ///
    /// # Errors
    /// The first problem, naming the question.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != QUESTIONS_SCHEMA {
            return Err(format!(
                "questions: schema {:?}, expected {QUESTIONS_SCHEMA:?}",
                self.schema
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for q in &self.questions {
            let bad = |why: &str| Err(format!("question {:?}: {why}", q.id));
            if !seen.insert(q.id.as_str()) {
                return bad("duplicate id");
            }
            let answers = q.expect.value.is_some() || q.expect.label.is_some();
            match (&q.expect.refusal, answers) {
                (Some(_), true) => return bad("expects a refusal and an answer"),
                (None, false) => return bad("expects nothing"),
                _ => {}
            }
            if q.expect.refusal.is_none() && q.provenance.min_runs == 0 {
                return bad("an answer must cite at least one run");
            }
            if q.provenance.derive.is_some() && q.expect.value.is_none() {
                return bad("derives a number it does not expect");
            }
            if q.provenance.label_from.is_some() && q.expect.label.is_none() {
                return bad("reads a label it does not expect");
            }
            if q.budget.max_tool_calls == 0
                || !(q.budget.max_wall_seconds.is_finite() && q.budget.max_wall_seconds > 0.0)
            {
                return bad("a budget must admit a call and a positive wall time");
            }
            if let Some(expected) = &q.expect.value
                && !(expected.tolerance.is_finite() && expected.tolerance >= 0.0)
            {
                return bad("a tolerance must be finite and non-negative");
            }
        }
        Ok(())
    }
}
