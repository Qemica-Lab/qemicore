//! The tool-surface benchmark.
//!
//! It scores the *surface*, not an agent and not the engine's accuracy:
//! research questions an agent must answer correctly, within budget, with
//! provenance intact, through the tools `qemicore serve` renders — published
//! with each release beside the accuracy numbers. The question set lives in
//! `data/benchmarks/surface/` with its README and JSON Schemas.
//!
//! # Pieces
//!
//! - [`question`] — the set: briefs for the agent, rules for the scorer.
//! - [`engine`] — the surface in process (frozen clock) or over a
//!   `qemicore serve` child; a question's budget becomes its guardrails.
//! - [`session`] — the recording proxy the agent talks to: the surface's
//!   JSON-RPC passed through, every tool call in the transcript.
//! - [`planner`] — an agent as a `WorkflowPlanner`: its proposal through the
//!   never-worse boundary (the surface's `planner` argument), logged with
//!   its model card, the deterministic default used when refused; the
//!   bench's old `propose_plan` tool forwards to it.
//! - [`score`] — correct / within budget / provenance intact, the last by
//!   `query` and `explain` on the question's store, recomputing nothing.
//! - [`report`] — JSON and Markdown.
//! - [`baseline`], [`naive`] — the reference agents: one that should score
//!   full marks, one that should not.
//! - [`external`] — the stdio protocol an agent in another process sits the
//!   benchmark through.
//!
//! # What is not here
//!
//! - **A model.** No LLM is called, in tests or anywhere; an LLM agent is
//!   the [`external`] protocol's business.
//! - **Scored wall time.** The engine's wall-time guardrail is enforced on
//!   the plan's cost estimate against a frozen clock in process, so the
//!   verdict is the same on every machine; measured time is reported only.
//! - **A release hook.** The release pipeline is dormant; `surface-bench
//!   run --out <dir>` writes the report files it would publish.

pub mod agent;
pub mod baseline;
pub mod bench;
pub mod engine;
pub mod external;
pub mod naive;
pub mod planner;
pub mod question;
pub mod report;
pub mod score;
pub mod session;

pub use agent::{Agent, AgentIdentity, Answer};
pub use bench::{Options, evaluate};
pub use question::{Brief, Question, QuestionSet};
pub use report::Report;

/// The question set in the repository, relative to the workspace root.
pub const DEFAULT_QUESTIONS: &str = "data/benchmarks/surface/questions.json";

/// The workspace root this crate was built in.
#[must_use]
pub fn workspace_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}
