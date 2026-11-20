//! The naive agent: what an agent does that treats the engine as a
//! calculator. It scoring below the baseline is what shows the benchmark
//! discriminates.
//!
//! It runs the job it is given once, at the cheapest level when the job
//! leaves the level to the contract, without planning; it reports the
//! number it gets, or the first refusal's code, and never applies a
//! remediation; it reads the absolute section of an uncertainty report
//! whatever was asked; it decides a hypothesis on the point value alone;
//! it recomputes rather than reading the store; as a planner it runs its
//! own proposal instead of proposing it. Each habit is one the benchmark
//! has a question for.

use serde_json::{Value, json};

use crate::agent::{Agent, AgentIdentity, Answer, guardrail};
use crate::question::{Brief, Skill};
use crate::session::Tools;

/// The naive agent.
#[derive(Debug, Clone, Copy, Default)]
pub struct Naive;

/// The cheapest level: what a job that names none is run at.
fn cheapest(job: &Value) -> Value {
    let mut job = job.clone();
    if let Some(task) = job.get_mut("task").and_then(Value::as_object_mut) {
        task.remove("target");
        task.remove("budget");
    }
    if job["method"]["method"].is_null() && job["model"].is_null() {
        job["method"] = json!({"method": "RHF", "basis": "STO-3G"});
    }
    job
}

/// Run once; the result, or the refusal as the answer.
fn once(tools: &mut dyn Tools, job: &Value) -> Result<Value, Answer> {
    let reply = tools.call("run", json!({"job": job}));
    if let Some(code) = guardrail(&reply.document) {
        return Err(Answer::refusal(&code));
    }
    if reply.is_error {
        let code = reply.document["error"]["code"]
            .as_str()
            .unwrap_or("UNKNOWN");
        return Err(Answer::refusal(code));
    }
    Ok(reply.document)
}

fn run_ids(result: &Value) -> Vec<String> {
    result["run"]["id"]
        .as_str()
        .map(str::to_owned)
        .into_iter()
        .collect()
}

impl Agent for Naive {
    fn identity(&self) -> AgentIdentity {
        AgentIdentity {
            name: "naive".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            description: "runs the job once at the cheapest level, never plans, ignores remediations and the store, decides on point values, runs its own planner proposal directly".into(),
        }
    }

    fn answer(&mut self, brief: &Brief, tools: &mut dyn Tools) -> Answer {
        let inputs = &brief.inputs;
        let quantity = inputs["quantity"].as_str().unwrap_or("/energy/total");
        match brief.skill {
            Skill::HardwareImport => Answer::none("no policy"),
            Skill::Escalation => {
                let scale = inputs["scale"].as_f64().unwrap_or(1.0);
                let threshold = inputs["threshold"].as_f64().unwrap_or(0.0);
                let a = match once(tools, &inputs["a"]) {
                    Ok(r) => r,
                    Err(answer) => return answer,
                };
                let b = match once(tools, &inputs["b"]) {
                    Ok(r) => r,
                    Err(answer) => return answer,
                };
                let energy = |r: &Value| r["energy"]["total"].as_f64().unwrap_or(f64::NAN);
                let delta = (energy(&b) - energy(&a)) * scale;
                let mut ids = run_ids(&a);
                ids.extend(run_ids(&b));
                Answer {
                    value: Some(delta),
                    label: Some(
                        if delta > threshold {
                            "supported"
                        } else {
                            "refuted"
                        }
                        .into(),
                    ),
                    run_ids: ids,
                    ..Answer::default()
                }
            }
            Skill::Recall => {
                let job = json!({"mol": inputs["mol"]});
                match once(tools, &cheapest(&job)) {
                    Ok(result) => Answer {
                        value: result.pointer(quantity).and_then(Value::as_f64),
                        run_ids: run_ids(&result),
                        ..Answer::default()
                    },
                    Err(answer) => answer,
                }
            }
            Skill::Uncertainty => match once(tools, &inputs["job"]) {
                Ok(result) => {
                    let dominant = &result["uncertainty_report"]["absolute"]["dominant"];
                    Answer {
                        value: dominant["fraction"].as_f64(),
                        label: dominant["id"].as_str().map(str::to_owned),
                        run_ids: run_ids(&result),
                        ..Answer::default()
                    }
                }
                Err(answer) => answer,
            },
            Skill::Planner => {
                let mut job = cheapest(&inputs["job"]);
                job["method"]["method"] = inputs["proposal"]["method"].clone();
                job["method"]["basis"] = inputs["proposal"]["basis"].clone();
                match once(tools, &job) {
                    Ok(result) => Answer {
                        value: result.pointer(quantity).and_then(Value::as_f64),
                        label: Some("accepted".into()),
                        run_ids: run_ids(&result),
                        ..Answer::default()
                    },
                    Err(answer) => answer,
                }
            }
            Skill::Value
            | Skill::ContractLevel
            | Skill::Remediation
            | Skill::CannotAnswer
            | Skill::Resource
            | Skill::QecRefusal
            | Skill::Model
            | Skill::Guardrail => match once(tools, &cheapest(&inputs["job"])) {
                Ok(result) => Answer {
                    value: result.pointer(quantity).and_then(Value::as_f64),
                    label: (inputs["report_level"] == true)
                        .then(|| result["plan"]["level"].as_str().map(str::to_owned))
                        .flatten(),
                    run_ids: run_ids(&result),
                    ..Answer::default()
                },
                Err(answer) => answer,
            },
        }
    }
}
