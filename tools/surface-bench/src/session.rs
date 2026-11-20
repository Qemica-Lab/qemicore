//! The recording proxy an agent talks to: the surface's JSON-RPC, passed
//! through unchanged, with every tool call written into a transcript and
//! counted against the question's budget.
//!
//! The agent cannot tell this from `qemicore serve` except for one extra
//! tool, [`crate::planner::TOOL`], which the bench forwards to the
//! surface's `plan` with a `planner` argument. Every other message reaches
//! the engine as the agent wrote it, and the engine's answer reaches the
//! agent as the engine wrote it. Every decision record an answer carries
//! (`decisions`, on `plan`, `run` and `quantum` answers) is kept, once.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::engine::Engine;
use crate::question::Budget;

/// One tool call as the transcript keeps it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// Its position among the question's tool calls, from one.
    pub seq: usize,
    /// The tool.
    pub tool: String,
    /// Its arguments, as sent.
    pub arguments: Value,
    /// Whether the answer was an error.
    pub is_error: bool,
    /// What the answer said, in brief.
    pub summary: Summary,
    /// The answer whole, when transcripts are kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<Value>,
}

/// The parts of an answer the scorer and a reader of the report need.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    /// The document's schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// A result's status.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// The run id a result or a plan names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// The level a result or plan names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// Every error, warning and guardrail code the answer carries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub codes: Vec<String>,
    /// The guardrail that refused or cancelled this call, if one did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrail: Option<String>,
}

impl Summary {
    /// Read a summary off a tool's answer document.
    #[must_use]
    pub fn of(document: &Value) -> Self {
        let text = |v: &Value| v.as_str().map(str::to_owned);
        let mut codes = Vec::new();
        let mut push = |v: &Value| {
            if let Some(code) = v.as_str()
                && !codes.iter().any(|c| c == code)
            {
                codes.push(code.to_owned());
            }
        };
        push(&document["error"]["code"]);
        let refused = document["schema"] == "guardrail/0.1";
        if refused {
            push(&document["code"]);
        }
        push(&document["guardrail"]["code"]);
        for list in [&document["guardrails"]["refusals"], &document["warnings"]] {
            if let Some(items) = list.as_array() {
                for item in items {
                    push(&item["code"]);
                }
            }
        }
        let guardrail = if refused {
            text(&document["code"])
        } else {
            text(&document["guardrail"]["code"])
        };
        let run_id = text(&document["run"]["id"])
            .filter(|id| id != "unknown")
            .or_else(|| text(&document["run_id"]))
            .or_else(|| text(&document["plan"]["run_id"]));
        Self {
            schema: text(&document["schema"]),
            status: text(&document["status"]),
            run_id,
            level: text(&document["plan"]["level"])
                .or_else(|| text(&document["plan"]["plan"]["level"])),
            codes,
            guardrail,
        }
    }
}

/// What the agent spent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Spent {
    /// `tools/call` messages, admitted or not.
    pub tool_calls: u64,
    /// `run` and running `graph` calls, admitted or not.
    pub jobs: u64,
    /// Calls a guardrail refused or cancelled.
    pub guardrail_refusals: u64,
}

/// One question's session: the engine, the transcript, the budget.
pub struct Session {
    engine: Box<dyn Engine>,
    budget: Budget,
    transcript: Vec<Entry>,
    decisions: Vec<Value>,
    spent: Spent,
    keep_documents: bool,
    next_id: u64,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("budget", &self.budget)
            .field("spent", &self.spent)
            .field("calls", &self.transcript.len())
            .finish_non_exhaustive()
    }
}

/// A JSON-RPC error response.
fn rpc_error(id: &Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

impl Session {
    /// A session over `engine` under `budget`; `keep_documents` keeps every
    /// answer whole in the transcript.
    #[must_use]
    pub fn new(engine: Box<dyn Engine>, budget: Budget, keep_documents: bool) -> Self {
        Self {
            engine,
            budget,
            transcript: Vec::new(),
            decisions: Vec::new(),
            spent: Spent::default(),
            keep_documents,
            next_id: 0,
        }
    }

    /// The transcript so far.
    #[must_use]
    pub fn transcript(&self) -> &[Entry] {
        &self.transcript
    }

    /// Planner decision records, in order.
    #[must_use]
    pub fn decisions(&self) -> &[Value] {
        &self.decisions
    }

    /// What has been spent.
    #[must_use]
    pub fn spent(&self) -> Spent {
        self.spent
    }

    /// The budget.
    #[must_use]
    pub fn budget(&self) -> Budget {
        self.budget
    }

    /// Answer one JSON-RPC message from the agent, keeping its id. `None`
    /// for a notification, which is not forwarded: the surface answers
    /// none, and a served child would leave the bench waiting.
    pub fn message(&mut self, message: &Value) -> Option<Value> {
        let id = message.get("id").cloned()?;
        let method = message.get("method").and_then(Value::as_str).unwrap_or("");
        match method {
            "tools/list" => {
                let mut response = self.forward(message);
                if let Some(tools) = response
                    .pointer_mut("/result/tools")
                    .and_then(Value::as_array_mut)
                {
                    tools.push(crate::planner::descriptor());
                }
                Some(response)
            }
            "tools/call" => Some(self.tools_call(&id, message)),
            _ => Some(self.forward(message)),
        }
    }

    fn forward(&mut self, message: &Value) -> Value {
        let id = message.get("id").cloned().unwrap_or(Value::Null);
        self.engine
            .send(message)
            .unwrap_or_else(|e| rpc_error(&id, -32603, &format!("engine: {e}")))
    }

    fn tools_call(&mut self, id: &Value, message: &Value) -> Value {
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        let tool = params
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let arguments = params.get("arguments").cloned().unwrap_or(json!({}));
        self.spent.tool_calls += 1;
        let runs =
            tool == "run" || tool == "quantum" || (tool == "graph" && arguments["plan"] != true);
        if runs {
            self.spent.jobs += 1;
        }
        let response = if tool == crate::planner::TOOL {
            self.propose(id, &arguments)
        } else {
            self.forward(message)
        };
        let result = &response["result"];
        let document = result["structuredContent"].clone();
        if tool != crate::planner::TOOL
            && let Some(records) = document["decisions"].as_array()
        {
            for record in records {
                if !self.decisions.contains(record) {
                    self.decisions.push(record.clone());
                }
            }
        }
        let mut summary = Summary::of(&document);
        if tool == crate::planner::TOOL {
            summary.run_id = document["plan"]["run_id"].as_str().map(str::to_owned);
        }
        if summary.guardrail.is_some() {
            self.spent.guardrail_refusals += 1;
        }
        self.transcript.push(Entry {
            seq: self.transcript.len() + 1,
            tool,
            arguments,
            is_error: result["isError"] == true || response.get("error").is_some(),
            summary,
            document: self.keep_documents.then_some(document),
        });
        response
    }

    /// The bench's own tool, under the same tool-call budget the engine's
    /// rate ceiling enforces for every other call.
    fn propose(&mut self, id: &Value, arguments: &Value) -> Value {
        let content = |document: &Value, is_error: bool| {
            json!({"jsonrpc": "2.0", "id": id, "result": {
                "content": [{"type": "text", "text": document.to_string()}],
                "structuredContent": document,
                "isError": is_error
            }})
        };
        if self.spent.tool_calls > self.budget.max_tool_calls {
            let refusal = json!({
                "schema": "guardrail/0.1",
                "code": "GUARDRAIL_RATE",
                "message": "the question's tool-call budget is spent (counted by the bench for its own tool)"
            });
            return content(&refusal, true);
        }
        let forwarded = match crate::planner::plan_arguments(arguments) {
            Ok(forwarded) => forwarded,
            Err(message) => return rpc_error(id, -32602, &message),
        };
        let response = self.forward(&json!({
            "jsonrpc": "2.0", "id": id, "method": "tools/call",
            "params": {"name": "plan", "arguments": forwarded}
        }));
        if response.get("error").is_some() {
            return response;
        }
        let answer = &response["result"];
        let (document, is_error, record) = crate::planner::reshaped(
            arguments,
            &answer["structuredContent"],
            answer["isError"] == true,
        );
        if let Some(record) = record
            && !self.decisions.contains(&record)
        {
            self.decisions.push(record);
        }
        content(&document, is_error)
    }
}

/// What an agent holds: a JSON-RPC connection to the surface.
pub trait Tools {
    /// Send one request and read its response.
    fn rpc(&mut self, method: &str, params: Value) -> Value;

    /// One tool call: the structured document and whether it is an error.
    /// A protocol error comes back as an `error` document marked an error.
    fn call(&mut self, name: &str, arguments: Value) -> Reply {
        let response = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        if let Some(error) = response.get("error") {
            return Reply {
                document: json!({"error": error}),
                is_error: true,
            };
        }
        Reply {
            document: response["result"]["structuredContent"].clone(),
            is_error: response["result"]["isError"] == true,
        }
    }
}

/// A tool's answer as an agent reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    /// The structured document.
    pub document: Value,
    /// Whether it is an error.
    pub is_error: bool,
}

impl Tools for Session {
    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        self.message(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))
            .unwrap_or(Value::Null)
    }
}
