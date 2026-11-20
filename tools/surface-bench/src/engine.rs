//! How the bench reaches the engine's surface: in process, or over the
//! stdio of a `qemicore serve` child. One JSON-RPC message in, one response
//! out; the bench never calls the library behind the surface.

use std::io::{BufRead, BufReader, Lines, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;

use qemicore_workflow::guardrails::{Limits, ManualClock};
use qemicore_workflow::surface::Surface;
use serde_json::Value;

use crate::question::Budget;

/// A connection to the surface.
pub trait Engine {
    /// Send one JSON-RPC request and read its response.
    ///
    /// # Errors
    /// A transport failure, in words.
    fn send(&mut self, request: &Value) -> Result<Value, String>;
}

/// Where sessions come from: one fresh session per question, over the
/// question's own store.
#[derive(Debug, Clone)]
pub enum Backend {
    /// [`Surface::handle`] in this process, on a frozen clock.
    InProcess,
    /// `qemicore serve` at this path, one child per question, on the
    /// machine's clock.
    Served(PathBuf),
}

/// The guardrails a budget sets: the per-minute request ceiling is the
/// tool-call budget (the clock is frozen, so every call falls in one
/// minute), the job ceilings the job budget, the wall-time ceilings the
/// time budget. A job budget of zero is held at one here, because the
/// engine refuses a zero ceiling, and the bench counts the job instead.
#[must_use]
pub fn limits(budget: &Budget) -> Limits {
    let jobs = budget.max_jobs.max(1);
    Limits {
        call_seconds: budget.max_wall_seconds,
        session_seconds: Some(budget.max_wall_seconds),
        session_jobs: Some(jobs),
        jobs_per_minute: Some(jobs),
        requests_per_minute: Some(budget.max_tool_calls),
        ..Limits::default()
    }
}

impl Backend {
    /// A session under `limits` over the store at `store`.
    ///
    /// # Errors
    /// Limits the engine refuses, or a child that will not start.
    pub fn open(&self, limits: Limits, store: &Path) -> Result<Box<dyn Engine>, String> {
        match self {
            Backend::InProcess => Ok(Box::new(InProcess::new(limits, store)?)),
            Backend::Served(binary) => Ok(Box::new(Served::spawn(binary, &limits, store)?)),
        }
    }
}

/// The surface in this process, on a frozen clock.
#[derive(Debug)]
pub struct InProcess {
    surface: Surface,
}

impl InProcess {
    /// A surface under `limits` over the store at `store`.
    ///
    /// # Errors
    /// Limits the engine refuses.
    pub fn new(limits: Limits, store: &Path) -> Result<Self, String> {
        let surface = Surface::new(
            limits,
            Arc::new(ManualClock::new()),
            Some(store.to_path_buf()),
        )
        .map_err(|e| format!("surface: {e}"))?;
        Ok(Self { surface })
    }
}

impl Engine for InProcess {
    fn send(&mut self, request: &Value) -> Result<Value, String> {
        self.surface
            .handle(request)
            .ok_or_else(|| "the surface did not answer a request".to_owned())
    }
}

/// A `qemicore serve` child: one request and one response per line.
#[derive(Debug)]
pub struct Served {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Lines<BufReader<ChildStdout>>,
    limits_file: PathBuf,
}

impl Served {
    /// Start `binary serve --store <store> --limits <file>`.
    ///
    /// # Errors
    /// A limits file that cannot be written, or a child that will not start.
    pub fn spawn(binary: &Path, limits: &Limits, store: &Path) -> Result<Self, String> {
        let limits_file = store.with_extension("limits.json");
        let text = serde_json::to_string(limits).map_err(|e| e.to_string())?;
        std::fs::write(&limits_file, text)
            .map_err(|e| format!("{}: {e}", limits_file.display()))?;
        let mut child = Command::new(binary)
            .arg("serve")
            .arg("--store")
            .arg(store)
            .arg("--limits")
            .arg(&limits_file)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("{}: {e}", binary.display()))?;
        let stdout = child.stdout.take().ok_or("the child has no stdout")?;
        let stdin = child.stdin.take();
        Ok(Self {
            child,
            stdin,
            lines: BufReader::new(stdout).lines(),
            limits_file,
        })
    }
}

impl Engine for Served {
    fn send(&mut self, request: &Value) -> Result<Value, String> {
        let stdin = self.stdin.as_mut().ok_or("the child's stdin is closed")?;
        writeln!(stdin, "{request}").map_err(|e| format!("write: {e}"))?;
        stdin.flush().map_err(|e| format!("flush: {e}"))?;
        loop {
            let line = self
                .lines
                .next()
                .ok_or("the server closed its output")?
                .map_err(|e| format!("read: {e}"))?;
            let message: Value =
                serde_json::from_str(&line).map_err(|e| format!("not JSON-RPC: {e}"))?;
            // Progress notifications are not answers.
            if message.get("id").is_some() {
                return Ok(message);
            }
        }
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        drop(self.stdin.take());
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.limits_file);
    }
}
