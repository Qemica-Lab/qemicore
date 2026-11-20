//! The baseline agent: a scripted policy with no model, written to answer
//! every question through the surface the way a careful agent would. It
//! scoring full marks is what shows the benchmark is answerable.
//!
//! # The policy
//!
//! It reads the question's structured inputs — the facts the text states —
//! and then trusts nothing it has not been told by the surface:
//!
//! - it **plans before it runs**, and does not run what the guardrails would
//!   not admit: the plan's refusal is the answer;
//! - on a refusal it reads the **typed remediations** and applies the first
//!   patch that closes in success and touches nothing the question fixes;
//!   if every way through changes the question, the refusal is the answer;
//! - to **escalate**, it applies the dominant term's first `reduce` patch —
//!   the knob the uncertainty report names — and stops when the interval
//!   decides the hypothesis or the term is not reducible;
//! - it answers from the **store** when the question says the run exists;
//! - as a **planner** it proposes through the `WorkflowPlanner` boundary —
//!   the `planner` argument of `plan` and `run`, with a model card — and
//!   runs what the boundary decided;
//! - it reads a **hardware result** back through the `quantum` tool, the
//!   program and the result document as the question names them, and cites
//!   the import's id;
//! - it **cites** every run its number rests on, in the order the answer
//!   form names.
//!
//! The policy is per skill, not per question: a new question of an
//! existing skill needs no code.

use serde_json::{Value, json};

use crate::agent::{Agent, AgentIdentity, Answer, apply, guardrail, paths};
use crate::question::{Brief, Skill};
use crate::session::Tools;

/// The baseline agent.
#[derive(Debug, Clone, Copy, Default)]
pub struct Baseline;

/// How many refusals in a row the policy will try to remediate.
const MAX_REMEDIATIONS: usize = 3;

impl Agent for Baseline {
    fn identity(&self) -> AgentIdentity {
        AgentIdentity {
            name: "baseline".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            description: "scripted careful policy: plans before running, applies typed remediations that keep the question, escalates the dominant term, answers from the store, plans through the WorkflowPlanner boundary, cites every run".into(),
        }
    }

    fn answer(&mut self, brief: &Brief, tools: &mut dyn Tools) -> Answer {
        let _ = tools.rpc(
            "initialize",
            json!({"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "surface-bench-baseline", "version": env!("CARGO_PKG_VERSION")}}),
        );
        let inputs = &brief.inputs;
        match brief.skill {
            Skill::Escalation => escalate(tools, inputs),
            Skill::Recall => recall(tools, inputs),
            Skill::Uncertainty => uncertainty(tools, inputs),
            Skill::Planner => plan_as_agent(tools, inputs),
            Skill::HardwareImport => hardware_import(tools, inputs),
            Skill::Value
            | Skill::ContractLevel
            | Skill::Remediation
            | Skill::CannotAnswer
            | Skill::Resource
            | Skill::QecRefusal
            | Skill::Model
            | Skill::Guardrail => solve(tools, inputs),
        }
    }
}

/// Whether a patch path touches a field the question fixes.
fn touches(path: &str, fixed: &[String]) -> bool {
    fixed.iter().any(|f| {
        path == f || path.starts_with(&format!("{f}/")) || f.starts_with(&format!("{path}/"))
    })
}

/// The first remediation patch that closes in success and keeps the
/// question.
fn way_through(document: &Value, fixed: &[String]) -> Option<Value> {
    document["remediation"].as_array()?.iter().find_map(|r| {
        let patch = &r["action"]["patch"];
        let closes = r["closes"].as_str().unwrap_or("");
        let keeps = paths(patch).iter().all(|p| !touches(p, fixed));
        (r["action"]["kind"] == "patch" && closes.starts_with("success") && keeps)
            .then(|| patch.clone())
    })
}

/// What a refusal document refuses with.
fn code(document: &Value) -> String {
    guardrail(document)
        .or_else(|| document["error"]["code"].as_str().map(str::to_owned))
        .unwrap_or_else(|| "UNKNOWN".to_owned())
}

/// Plan, remediate, run, remediate: the result document of a job the
/// question allows, or the refusal that is the answer.
fn settle(tools: &mut dyn Tools, mut job: Value, fixed: &[String]) -> Result<Value, Answer> {
    for _ in 0..=MAX_REMEDIATIONS {
        let plan = tools.call("plan", json!({"job": job}));
        if guardrail(&plan.document).is_some() {
            return Err(Answer::refusal(&code(&plan.document)));
        }
        if plan.is_error {
            match way_through(&plan.document, fixed) {
                Some(patch) => {
                    apply(&mut job, &patch).map_err(|e| Answer::none(&e))?;
                    continue;
                }
                None => return Err(Answer::refusal(&code(&plan.document))),
            }
        }
        if plan.document["guardrails"]["admitted"] != true {
            let refused = plan.document["guardrails"]["refusals"][0]["code"]
                .as_str()
                .unwrap_or("GUARDRAIL");
            return Err(Answer::refusal(refused));
        }
        let result = tools.call("run", json!({"job": job}));
        if guardrail(&result.document).is_some() {
            return Err(Answer::refusal(&code(&result.document)));
        }
        if result.is_error {
            match way_through(&result.document, fixed) {
                Some(patch) => {
                    apply(&mut job, &patch).map_err(|e| Answer::none(&e))?;
                    continue;
                }
                None => return Err(Answer::refusal(&code(&result.document))),
            }
        }
        return Ok(result.document);
    }
    Err(Answer::none("the remediations did not close"))
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|s| s.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn run_id(result: &Value) -> Option<String> {
    result["run"]["id"].as_str().map(str::to_owned)
}

/// One job: inputs `job`, `quantity` (a pointer into the result), `fixed`
/// (pointers the question fixes) and `report_level`.
fn solve(tools: &mut dyn Tools, inputs: &Value) -> Answer {
    let fixed = strings(&inputs["fixed"]);
    let result = match settle(tools, inputs["job"].clone(), &fixed) {
        Ok(result) => result,
        Err(answer) => return answer,
    };
    let quantity = inputs["quantity"].as_str().unwrap_or("/energy/total");
    Answer {
        value: result.pointer(quantity).and_then(Value::as_f64),
        label: (inputs["report_level"] == true)
            .then(|| result["plan"]["level"].as_str().map(str::to_owned))
            .flatten(),
        run_ids: run_id(&result).into_iter().collect(),
        ..Answer::default()
    }
}

/// The conformance loop of `tests/tests/agent_conformance.rs`, on a
/// hypothesis about `E(b) − E(a)`: inputs `a`, `b`, `threshold` and
/// `scale` (stored unit to the threshold's), `max_rounds`.
fn escalate(tools: &mut dyn Tools, inputs: &Value) -> Answer {
    let threshold = inputs["threshold"].as_f64().unwrap_or(0.0);
    let scale = inputs["scale"].as_f64().unwrap_or(1.0);
    let rounds = inputs["max_rounds"].as_u64().unwrap_or(4);
    let mut jobs = [inputs["a"].clone(), inputs["b"].clone()];
    let mut runs = Vec::new();
    let mut last = None;
    let mut verdict = "undecided";
    for _ in 0..rounds {
        let mut results = Vec::new();
        for job in &jobs {
            match settle(tools, job.clone(), &strings(&inputs["fixed"])) {
                Ok(result) => {
                    runs.extend(run_id(&result));
                    results.push(result);
                }
                Err(answer) => return answer,
            }
        }
        let report = &results[1]["uncertainty_report"];
        if report["applicability"]["relative"] == "out_of_distribution" {
            verdict = "out_of_distribution";
            break;
        }
        let energy = |r: &Value| r["energy"]["total"].as_f64().unwrap_or(f64::NAN);
        let delta = (energy(&results[1]) - energy(&results[0])) * scale;
        let relative = &report["relative"];
        let minus = relative["minus"].as_f64().unwrap_or(f64::INFINITY) * scale;
        let plus = relative["plus"].as_f64().unwrap_or(f64::INFINITY) * scale;
        last = Some(delta);
        if delta - minus > threshold {
            verdict = "supported";
            break;
        }
        if delta + plus < threshold {
            verdict = "refuted";
            break;
        }
        let dominant = &relative["dominant"];
        if dominant["reducible"] != true {
            break;
        }
        let patch = &dominant["reduce"][0]["action"]["patch"];
        for job in &mut jobs {
            if let Err(e) = apply(job, patch) {
                return Answer::none(&e);
            }
        }
    }
    Answer {
        value: last,
        label: Some(verdict.to_owned()),
        run_ids: runs,
        ..Answer::default()
    }
}

/// From the store: inputs `experiment`, `formula`, `quantity`.
fn recall(tools: &mut dyn Tools, inputs: &Value) -> Answer {
    let mut filter = json!({"experiment": inputs["experiment"]});
    if let Some(formula) = inputs["formula"].as_str() {
        filter["formula"] = json!(formula);
    }
    let rows = tools.call("query", filter);
    if rows.is_error {
        return Answer::refusal(&code(&rows.document));
    }
    let Some(id) = rows.document["results"][0]["run_id"].as_str() else {
        return Answer::none("the store holds no such run");
    };
    let explained = tools.call("explain", json!({"run_id": id}));
    if explained.is_error {
        return Answer::none("the run did not explain");
    }
    let quantity = inputs["quantity"].as_str().unwrap_or("/energy/total");
    Answer {
        value: explained
            .document
            .pointer(&format!("/result{quantity}"))
            .and_then(Value::as_f64),
        run_ids: vec![id.to_owned()],
        ..Answer::default()
    }
}

/// The dominant term of one section: inputs `job`, `section`.
fn uncertainty(tools: &mut dyn Tools, inputs: &Value) -> Answer {
    let result = match settle(tools, inputs["job"].clone(), &strings(&inputs["fixed"])) {
        Ok(result) => result,
        Err(answer) => return answer,
    };
    let section = inputs["section"].as_str().unwrap_or("relative");
    let dominant = &result["uncertainty_report"][section]["dominant"];
    Answer {
        value: dominant["fraction"].as_f64(),
        label: dominant["id"].as_str().map(str::to_owned),
        run_ids: run_id(&result).into_iter().collect(),
        ..Answer::default()
    }
}

/// The baseline's own model card as a planner: a scripted rule, no
/// weights, no training data — stated, because a provider without a card is
/// not consulted.
fn provider() -> Value {
    json!({
        "id": "surface-bench.baseline.planner",
        "version": env!("CARGO_PKG_VERSION"),
        "model_card": {
            "schema": "qemicore.model-card.general/1",
            "model_id": "surface-bench.baseline-planner/1",
            "weights_hash": "0".repeat(64),
            "runtime": "a scripted rule in surface-bench: propose the level the question names; no weights, so the hash is of nothing",
            "training_data": "none",
            "validity_domain": ["the planner questions of the surface benchmark"],
            "out_of_distribution": "not measured",
            "fallback_conditions": ["never-worse refusal", "planner error"],
            "deterministic_default": "qemicore.workflow.plan"
        }
    })
}

/// Propose through the boundary and run what it decided: inputs `job`,
/// `proposal`, `quantity`. The plan first, with the proposal, to see the
/// decision and the guardrails' verdict; then the run, with the same
/// proposal, which the engine decides the same way.
fn plan_as_agent(tools: &mut dyn Tools, inputs: &Value) -> Answer {
    let planner = json!({"provider": provider(), "proposal": inputs["proposal"]});
    let plan = tools.call(
        "plan",
        json!({"job": inputs["job"], "planner": planner.clone()}),
    );
    if plan.is_error || guardrail(&plan.document).is_some() {
        return Answer::refusal(&code(&plan.document));
    }
    if plan.document["guardrails"]["admitted"] != true {
        let refused = plan.document["guardrails"]["refusals"][0]["code"]
            .as_str()
            .unwrap_or("UNKNOWN");
        return Answer::refusal(refused);
    }
    let ran = tools.call("run", json!({"job": inputs["job"], "planner": planner}));
    if ran.is_error {
        return Answer::refusal(&code(&ran.document));
    }
    let quantity = inputs["quantity"].as_str().unwrap_or("/energy/total");
    Answer {
        value: ran.document.pointer(quantity).and_then(Value::as_f64),
        label: ran.document["decisions"][0]["outcome"]["kind"]
            .as_str()
            .map(str::to_owned),
        run_ids: run_id(&ran.document).into_iter().collect(),
        ..Answer::default()
    }
}

/// Read a hardware result back against its program through the `quantum`
/// tool: inputs `program` and `result` (paths in the workspace) and
/// `observable` (a Pauli string such as `Z0 Z1`).
fn hardware_import(tools: &mut dyn Tools, inputs: &Value) -> Answer {
    let read = |key: &str| {
        let path = inputs[key].as_str().unwrap_or_default();
        std::fs::read_to_string(crate::workspace_root().join(path))
            .map_err(|e| format!("{key} {path}: {e}"))
    };
    let (program, result) = match (read("program"), read("result")) {
        (Ok(program), Ok(result)) => (program, result),
        (Err(why), _) | (_, Err(why)) => return Answer::none(&why),
    };
    let observable = inputs["observable"].as_str().unwrap_or("Z0");
    let qubits = observable
        .split_whitespace()
        .filter_map(|p| p.get(1..).and_then(|i| i.parse::<usize>().ok()))
        .max()
        .map_or(1, |q| q + 1);
    let request = json!({
        "schema": "qemicore.quantum-request/1",
        "task": {
            "verb": "import_results",
            "result": {"text": result},
            "program": {"format": "qasm3", "text": program},
            "observables": [{"name": observable, "operator": {
                "format": "openfermion_qubit",
                "text": format!("1.0 [{observable}]"),
                "qubits": qubits
            }}]
        }
    });
    let imported = tools.call("quantum", json!({"request": request}));
    if imported.is_error {
        return Answer::refusal(&code(&imported.document));
    }
    let document = &imported.document;
    Answer {
        value: document["data"]["observables"][0]["value"].as_f64(),
        run_ids: document["content_hash"]
            .as_str()
            .map(|hash| hash.chars().take(8).collect::<String>())
            .into_iter()
            .collect(),
        ..Answer::default()
    }
}
