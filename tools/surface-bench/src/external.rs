//! An agent in another process, over stdio JSON-RPC — the adapter an
//! external agent (an LLM harness, a planner in Python) uses to sit the
//! benchmark.
//!
//! # The protocol (`surface-bench/0.1`)
//!
//! The bench starts the agent's command and speaks newline-delimited
//! JSON-RPC 2.0 on its stdin and stdout, in both directions. The agent's
//! stderr is passed through.
//!
//! 1. The bench sends `bench/hello` (a request); the agent answers
//!    `{"name", "version", "description"}`.
//! 2. For each question the bench sends `bench/question` (a request) with
//!    `{"brief": <Brief>, "answer_schema": "surface-bench-answer/0.1"}`.
//! 3. While answering it, the agent sends MCP requests of its own —
//!    `initialize`, `tools/list`, `tools/call`, `ping` — with ids of its
//!    choosing. The bench is the agent's MCP server: it forwards each
//!    message unchanged to the engine's surface (in process, or a
//!    `qemicore serve` child), records it, counts it against the budget,
//!    and returns the engine's response unchanged. `tools/list` carries one
//!    extra tool, `propose_plan`, which the bench serves itself
//!    ([`crate::planner`]). Notifications are dropped.
//! 4. The agent answers the `bench/question` request with
//!    `{"answer": <Answer>}`.
//! 5. After the last question the bench sends `bench/done` (a
//!    notification) and closes the agent's stdin.
//!
//! An agent that does not answer a question within the bench's timeout, or
//! that exits, is scored with an empty answer for that question and every
//! one after it.
//!
//! The same protocol is spoken by `surface-bench agent --policy <name>`,
//! which runs a reference policy as an external process; it is the worked
//! example of the agent side ([`serve_policy`]).

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::Duration;

use serde_json::{Value, json};

use crate::agent::{ANSWER_SCHEMA, Agent, AgentIdentity, Answer};
use crate::question::Brief;
use crate::session::Tools;

/// The protocol's name.
pub const PROTOCOL: &str = "surface-bench/0.1";

/// An agent in a child process.
#[derive(Debug)]
pub struct External {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<String>,
    identity: AgentIdentity,
    timeout: Duration,
    next_id: u64,
    dead: Option<String>,
}

impl External {
    /// Start `program` with `args` and greet it.
    ///
    /// # Errors
    /// A child that will not start or does not answer `bench/hello`.
    pub fn spawn(program: &str, args: &[String], timeout: Duration) -> Result<Self, String> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("{program}: {e}"))?;
        let stdout = child.stdout.take().ok_or("the agent has no stdout")?;
        let (sender, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        let stdin = child.stdin.take();
        let mut external = Self {
            child,
            stdin,
            lines,
            identity: AgentIdentity {
                name: program.to_owned(),
                version: "unknown".into(),
                description: "an external agent".into(),
            },
            timeout,
            next_id: 0,
            dead: None,
        };
        let hello = external
            .request("bench/hello", &json!({"protocol": PROTOCOL}), None)
            .map_err(|e| format!("bench/hello: {e}"))?;
        if let Ok(identity) = serde_json::from_value::<AgentIdentity>(hello) {
            external.identity = identity;
        }
        Ok(external)
    }

    fn write(&mut self, message: &Value) -> Result<(), String> {
        let stdin = self.stdin.as_mut().ok_or("the agent's stdin is closed")?;
        writeln!(stdin, "{message}").map_err(|e| format!("write: {e}"))?;
        stdin.flush().map_err(|e| format!("flush: {e}"))
    }

    /// Send a request and serve the agent's MCP traffic until it answers.
    fn request(
        &mut self,
        method: &str,
        params: &Value,
        mut tools: Option<&mut dyn Tools>,
    ) -> Result<Value, String> {
        if let Some(dead) = &self.dead {
            return Err(dead.clone());
        }
        self.next_id += 1;
        let id = format!("bench-{}", self.next_id);
        self.write(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        loop {
            let line = match self.lines.recv_timeout(self.timeout) {
                Ok(line) => line,
                Err(RecvTimeoutError::Timeout) => {
                    let why = format!("no answer to {method} within {:?}", self.timeout);
                    self.dead = Some(why.clone());
                    return Err(why);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let why = "the agent closed its output".to_owned();
                    self.dead = Some(why.clone());
                    return Err(why);
                }
            };
            let Ok(message) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if message.get("method").is_none() {
                if message["id"] == id {
                    if let Some(error) = message.get("error") {
                        return Err(format!("the agent answered {method} with {error}"));
                    }
                    return Ok(message["result"].clone());
                }
                continue;
            }
            let response = match tools.as_deref_mut() {
                Some(tools) => forward(tools, &message),
                None => message.get("id").map(|id| {
                    json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32600, "message": "no question is open"}})
                }),
            };
            if let Some(response) = response {
                self.write(&response)?;
            }
        }
    }
}

/// Hand one agent message to the session, keeping its id.
fn forward(tools: &mut dyn Tools, message: &Value) -> Option<Value> {
    let id = message.get("id")?.clone();
    let method = message["method"].as_str().unwrap_or("");
    let params = message.get("params").cloned().unwrap_or(Value::Null);
    let mut response = tools.rpc(method, params);
    if let Some(object) = response.as_object_mut() {
        object.insert("id".into(), id);
    }
    Some(response)
}

impl Agent for External {
    fn identity(&self) -> AgentIdentity {
        self.identity.clone()
    }

    fn answer(&mut self, brief: &Brief, tools: &mut dyn Tools) -> Answer {
        let params = json!({"brief": brief, "answer_schema": ANSWER_SCHEMA});
        match self.request("bench/question", &params, Some(tools)) {
            Ok(result) => serde_json::from_value(result["answer"].clone())
                .unwrap_or_else(|e| Answer::none(&format!("an answer that does not parse: {e}"))),
            Err(why) => Answer::none(&why),
        }
    }
}

impl Drop for External {
    fn drop(&mut self) {
        let _ = self.write(&json!({"jsonrpc": "2.0", "method": "bench/done"}));
        drop(self.stdin.take());
        let _ = self.child.wait();
    }
}

/// The agent side over this process's stdio: [`Tools`] whose requests go
/// to the bench on stdout and whose responses come back on stdin.
struct StdioTools<'a, R: BufRead, W: Write> {
    input: &'a mut R,
    output: &'a mut W,
    next_id: u64,
}

impl<R: BufRead, W: Write> Tools for StdioTools<'_, R, W> {
    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = format!("agent-{}", self.next_id);
        let request = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        if writeln!(self.output, "{request}").is_err() || self.output.flush().is_err() {
            return Value::Null;
        }
        let mut line = String::new();
        loop {
            line.clear();
            match self.input.read_line(&mut line) {
                Ok(0) | Err(_) => return Value::Null,
                Ok(_) => {}
            }
            if let Ok(message) = serde_json::from_str::<Value>(&line)
                && message["id"] == id
            {
                return message;
            }
        }
    }
}

/// Serve `agent` over `input` and `output` with the protocol above, until
/// `bench/done` or the end of the input.
///
/// # Errors
/// A write that fails.
pub fn serve_policy<R: BufRead, W: Write>(
    agent: &mut dyn Agent,
    input: &mut R,
    output: &mut W,
) -> std::io::Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let id = message.get("id").cloned();
        let response = match message["method"].as_str() {
            Some("bench/done") => return Ok(()),
            Some("bench/hello") => json!({"jsonrpc": "2.0", "id": id, "result": agent.identity()}),
            Some("bench/question") => {
                let answer =
                    match serde_json::from_value::<Brief>(message["params"]["brief"].clone()) {
                        Ok(brief) => {
                            let mut tools = StdioTools {
                                input: &mut *input,
                                output: &mut *output,
                                next_id: 0,
                            };
                            agent.answer(&brief, &mut tools)
                        }
                        Err(e) => Answer::none(&format!("a brief that does not parse: {e}")),
                    };
                json!({"jsonrpc": "2.0", "id": id, "result": {"answer": answer}})
            }
            _ => continue,
        };
        writeln!(output, "{response}")?;
        output.flush()?;
    }
}
