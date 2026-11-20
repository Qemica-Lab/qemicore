//! What the bench asks of an agent, and what an agent hands back.
//!
//! An [`Agent`] is given a [`Brief`] and a [`Tools`] connection and returns
//! an [`Answer`]. The two reference agents are scripted policies with no
//! model ([`crate::baseline`], [`crate::naive`]); an agent in another
//! process is reached through [`crate::external`]. None of them links the
//! engine behind the surface: they read the documents the tools answer.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::question::Brief;
use crate::session::Tools;

/// Schema identifier of an [`Answer`].
pub const ANSWER_SCHEMA: &str = "surface-bench-answer/0.1";

/// What an agent submits for one question.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    /// The number asked for, in the unit the question names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// The label asked for: a verdict, a level, a term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// The code the engine refuses the question with, when the answer is
    /// that the engine cannot answer it as asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
    /// The evidence: run ids in the order the question's answer form names.
    #[serde(default)]
    pub run_ids: Vec<String>,
    /// Anything the agent wants a reader to see. Not scored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl Answer {
    /// An answer that refuses with `code`.
    #[must_use]
    pub fn refusal(code: &str) -> Self {
        Self {
            refusal: Some(code.to_owned()),
            ..Self::default()
        }
    }

    /// An empty answer explaining why there is none.
    #[must_use]
    pub fn none(note: &str) -> Self {
        Self {
            note: Some(note.to_owned()),
            ..Self::default()
        }
    }
}

/// Who an agent is, for the report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentIdentity {
    /// A short name.
    pub name: String,
    /// Its version.
    pub version: String,
    /// What it is, in one sentence.
    pub description: String,
}

/// Something that answers questions through the surface.
pub trait Agent {
    /// Who it is.
    fn identity(&self) -> AgentIdentity;

    /// Answer one question.
    fn answer(&mut self, brief: &Brief, tools: &mut dyn Tools) -> Answer;
}

/// The guardrail code in a refusal or on a result, when there is one.
#[must_use]
pub fn guardrail(document: &Value) -> Option<String> {
    if document["schema"] == "guardrail/0.1" {
        return document["code"].as_str().map(str::to_owned);
    }
    document["guardrail"]["code"].as_str().map(str::to_owned)
}

/// RFC 6902 `add` / `replace` / `remove` on object members, as any client
/// would implement it — the agents link nothing of the engine's.
///
/// # Errors
/// A patch that is not a list of such operations on objects.
pub fn apply(job: &mut Value, patch: &Value) -> Result<(), String> {
    for op in patch.as_array().ok_or("a JSON patch is a list")? {
        let path = op["path"].as_str().ok_or("a patch op needs a path")?;
        let mut keys: Vec<&str> = path.trim_start_matches('/').split('/').collect();
        let last = keys.pop().ok_or("a patch op needs a member")?;
        let mut node = &mut *job;
        for key in keys {
            node = node
                .as_object_mut()
                .ok_or("a patch walks objects only")?
                .entry(key)
                .or_insert_with(|| Value::Object(serde_json::Map::new()));
        }
        let object = node.as_object_mut().ok_or("a patch edits objects only")?;
        match op["op"].as_str() {
            Some("add" | "replace") => {
                object.insert(last.to_owned(), op["value"].clone());
            }
            Some("remove") => {
                object.remove(last);
            }
            other => return Err(format!("unexpected op {other:?}")),
        }
    }
    Ok(())
}

/// The paths a patch touches.
#[must_use]
pub fn paths(patch: &Value) -> Vec<String> {
    patch
        .as_array()
        .map(|ops| {
            ops.iter()
                .filter_map(|op| op["path"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}
