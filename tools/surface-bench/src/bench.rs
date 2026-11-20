//! Sitting the benchmark: each question on a fresh session over its own
//! store, its setup run first, the agent given the brief, the answer
//! scored, the report assembled.

use std::path::{Path, PathBuf};
use std::time::Instant;

use qemicore_workflow::guardrails::Limits;
use serde_json::{Value, json};

use crate::agent::{Agent, Answer};
use crate::engine::{Backend, Engine, InProcess, limits};
use crate::question::{Question, QuestionSet};
use crate::report::{QuestionResult, REPORT_SCHEMA, Report, Totals};
use crate::score::{Facts, score};
use crate::session::{Session, Spent, Tools};

/// How to sit it.
#[derive(Debug, Clone)]
pub struct Options {
    /// How the surface is reached.
    pub backend: Backend,
    /// A directory for the questions' stores; each question's store is
    /// `<work>/<id>.qdb`, removed before the question and left after it.
    pub work: PathBuf,
    /// Keep every tool answer whole in the transcript.
    pub keep_documents: bool,
    /// Ask only these questions, when given.
    pub only: Option<Vec<String>>,
}

/// Remove a store and its journal files.
fn clear(store: &Path) {
    for suffix in ["", "-wal", "-shm", "-journal"] {
        let mut path = store.as_os_str().to_owned();
        path.push(suffix);
        let _ = std::fs::remove_file(PathBuf::from(path));
    }
}

/// Run the question's setup jobs into its store, on an unrestricted
/// in-process session that is not the agent's.
fn setup(question: &Question, store: &Path) -> Result<(), String> {
    if question.setup.is_empty() {
        return Ok(());
    }
    let engine = InProcess::new(Limits::default(), store)?;
    let mut session = Session::new(
        Box::new(engine),
        crate::question::Budget {
            max_tool_calls: u64::MAX,
            max_jobs: u64::MAX,
            max_wall_seconds: 3600.0,
        },
        false,
    );
    for job in &question.setup {
        let reply = session.call("run", json!({"job": job}));
        if reply.is_error {
            return Err(format!("a setup job failed: {}", reply.document));
        }
    }
    Ok(())
}

/// The tools the surface lists.
fn listed(session: &mut Session) -> Vec<String> {
    let response = session.rpc("tools/list", json!({}));
    response["result"]["tools"]
        .as_array()
        .map(|tools| {
            tools
                .iter()
                .filter_map(|t| t["name"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

/// The engine version the surface reports.
fn engine_version(engine: &mut dyn Engine) -> String {
    engine
        .send(&json!({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                       "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "surface-bench", "version": env!("CARGO_PKG_VERSION")}}}))
        .ok()
        .and_then(|r| r["result"]["serverInfo"]["version"].as_str().map(str::to_owned))
        .unwrap_or_else(|| "unknown".to_owned())
}

fn skipped(question: &Question, why: String) -> QuestionResult {
    QuestionResult {
        id: question.id.clone(),
        skill: question.skill,
        skipped: Some(why),
        budget: question.budget,
        spent: Spent::default(),
        wall_seconds: 0.0,
        answer: None,
        scored: None,
        decisions: Vec::new(),
        transcript: Vec::new(),
    }
}

/// Ask one question.
fn ask(
    question: &Question,
    agent: &mut dyn Agent,
    options: &Options,
    version: &mut Option<String>,
) -> QuestionResult {
    let store = options.work.join(format!("{}.qdb", question.id));
    clear(&store);
    if let Err(why) = setup(question, &store) {
        return skipped(question, why);
    }
    let mut engine = match options.backend.open(limits(&question.budget), &store) {
        Ok(engine) => engine,
        Err(why) => return skipped(question, format!("no session: {why}")),
    };
    if version.is_none() {
        *version = Some(engine_version(engine.as_mut()));
    }
    let mut session = Session::new(engine, question.budget, options.keep_documents);
    let tools = listed(&mut session);
    let missing: Vec<&String> = question
        .requires_tools
        .iter()
        .filter(|t| !tools.contains(t))
        .collect();
    if !missing.is_empty() {
        return skipped(
            question,
            format!(
                "the surface does not serve {}",
                missing
                    .iter()
                    .map(|t| format!("`{t}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }
    let started = Instant::now();
    let answer: Answer = agent.answer(&question.brief(), &mut session);
    let wall_seconds = started.elapsed().as_secs_f64();
    let transcript = session.transcript().to_vec();
    let decisions = session.decisions().to_vec();
    let spent = session.spent();
    drop(session);
    let scored = score(
        question,
        &answer,
        &Facts {
            transcript: &transcript,
            decisions: &decisions,
            spent,
        },
        &store,
    );
    QuestionResult {
        id: question.id.clone(),
        skill: question.skill,
        skipped: None,
        budget: question.budget,
        spent,
        wall_seconds,
        answer: Some(answer),
        scored: Some(scored),
        decisions,
        transcript,
    }
}

/// The content hash of a question set.
#[must_use]
pub fn questions_hash(set: &QuestionSet) -> String {
    qemicore_common::hash::content_hash(set, crate::question::QUESTIONS_SCHEMA)
        .map(qemicore_common::hash::ContentHash::to_hex)
        .unwrap_or_default()
}

/// Sit the benchmark.
///
/// # Errors
/// A work directory that cannot be made.
pub fn evaluate(
    set: &QuestionSet,
    agent: &mut dyn Agent,
    options: &Options,
) -> Result<Report, String> {
    std::fs::create_dir_all(&options.work)
        .map_err(|e| format!("{}: {e}", options.work.display()))?;
    let mut version = None;
    let results: Vec<QuestionResult> = set
        .questions
        .iter()
        .filter(|q| {
            options
                .only
                .as_ref()
                .is_none_or(|only| only.iter().any(|id| id == &q.id))
        })
        .map(|q| ask(q, agent, options, &mut version))
        .collect();
    Ok(Report {
        schema: REPORT_SCHEMA.to_owned(),
        engine_version: version.unwrap_or_else(|| "unknown".to_owned()),
        questions_schema: set.schema.clone(),
        questions_pinned_with: set.engine_version.clone(),
        questions_hash: questions_hash(set),
        agent: agent.identity(),
        backend: match options.backend {
            Backend::InProcess => "in_process",
            Backend::Served(_) => "served",
        }
        .to_owned(),
        totals: Totals::of(&results),
        results,
    })
}

/// Pin the expected numbers of `set` to the values `report`'s answers gave
/// — the engine's own, read back from cited runs — for every question whose
/// expected value is marked pinned and whose answer was within budget with
/// provenance intact (correctness is what is being reset, so it is not
/// asked). Labels and refusal codes are never pinned: they are written by
/// hand. Returns the ids pinned.
pub fn pin(
    set: &mut QuestionSet,
    report: &Report,
    engine_version: &str,
    date: &str,
) -> Vec<String> {
    let mut pinned = Vec::new();
    for question in &mut set.questions {
        let Some(result) = report.results.iter().find(|r| r.id == question.id) else {
            continue;
        };
        let (Some(answer), Some(scored)) = (&result.answer, &result.scored) else {
            continue;
        };
        if !(scored.within_budget.ok && scored.provenance.ok) {
            continue;
        }
        if let (Some(expected), Some(value)) = (question.expect.value.as_mut(), answer.value)
            && expected.pinned
        {
            expected.value = value;
            pinned.push(question.id.clone());
        }
    }
    engine_version.clone_into(&mut set.engine_version);
    date.clone_into(&mut set.pinned_on);
    pinned
}

/// A question set as pretty JSON with a trailing newline.
///
/// # Errors
/// A set that will not serialize.
pub fn to_pretty(value: &impl serde::Serialize) -> Result<String, String> {
    let mut text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    text.push('\n');
    Ok(text)
}

/// The JSON Schemas of the question set, the answer and the report.
#[must_use]
pub fn schemas() -> Vec<(&'static str, Value)> {
    let to_value = |schema: schemars::Schema| schema.to_value();
    vec![
        (
            "questions.schema.json",
            to_value(schemars::schema_for!(QuestionSet)),
        ),
        (
            "answer.schema.json",
            to_value(schemars::schema_for!(Answer)),
        ),
        (
            "report.schema.json",
            to_value(schemars::schema_for!(Report)),
        ),
    ]
}
