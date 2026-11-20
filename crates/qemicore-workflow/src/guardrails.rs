//! Guardrails enforced by the engine, because agents loop.
//!
//! A [`Session`] carries the ceilings one caller works under and the counters
//! that make them cumulative. The served interface (`qemicore serve`) builds one
//! per process and passes every tool call through it, but nothing here is about
//! a protocol: the checks are on the library entry points the surface calls
//! ([`Session::admit_request`], [`Session::plan`], [`Session::admit_run`],
//! [`Ticket::execute`], and for a workflow graph [`Session::admit_graph`] and
//! [`GraphTicket::execute`]), so a caller that embeds the library and a caller
//! that speaks MCP are held to the same policy.
//!
//! # The ceilings
//!
//! | limit | per call | per session |
//! |---|---|---|
//! | wall time | `call_seconds` | `session_seconds` (cumulative run time) |
//! | memory | the call's ceiling, through the context's budget | `session_memory_bytes`, which no call may exceed |
//! | jobs | one `run` call is one job; a `graph` call is one per step | `session_jobs`, and `jobs_per_minute` |
//! | disk | `call_disk_bytes` of result document recorded | `session_disk_bytes` |
//!
//! plus two on the interface itself: `requests_per_minute` over every tool
//! call, and `concurrent_calls`, the calls admitted and not yet answered.
//! Every ceiling has a finite default ([`Limits::default`]); an operator may
//! lift a session or rate ceiling only by saying so (`null` in a limits
//! document, `unlimited` on the command line). The defaults are part of the
//! capabilities document, so an agent can read them before it is refused.
//!
//! # Time: refused on the estimate where there is one, cancelled where not
//!
//! `qemicore plan` prices a job with the contract's cost model when one covers
//! it — a heuristic good to a factor of about three on the reference machine,
//! the same number on every machine. Where it gives a number above the
//! remaining ceiling the run is refused before anything is computed, and the
//! refusal carries the number and its confidence. Where the plan says
//! `not_yet`, nothing can be refused in advance: the run starts and a watchdog
//! cancels it through the context at the ceiling. The job unwinds through the
//! ordinary path, so the answer is a complete `CANCELLED` result document,
//! never a half-written one, marked `cancelled_by_guardrail`. The same
//! watchdog backs a numerical estimate that turns out short.
//!
//! # Memory is the context's budget
//!
//! The memory ceiling is not a second accountant: it is the limit the job's
//! [`Ctx`] is built with, which every large allocation already admits against.
//! What this module adds is that the call cannot raise it past the session's,
//! and that a plan whose memory verdict is "does not fit" is refused before the
//! run with the engine's own `MEM_EXCEEDED` ways through, re-keyed to the
//! guardrail.
//!
//! # Disk is the store's growth
//!
//! The served interface writes nothing but its store. Its growth is metered as
//! the bytes of the result documents recorded — a deterministic measure, and a
//! lower bound on the file's growth (SQLite pages, indexes and the term rows
//! add to it). A result that would pass a ceiling is returned to the caller but
//! not recorded, and the answer says so; a session whose store budget is spent
//! refuses further runs.
//!
//! # Rates are a token bucket on an injected clock
//!
//! [`TokenBucket`] is the generic cell-rate form of a token bucket in integer
//! nanoseconds: `capacity` tokens a window, refilled continuously, so a burst of
//! `capacity` is admitted and then one every `window / capacity`. It reads
//! time only from a [`Clock`] the caller supplies, so a test drives it with a
//! [`ManualClock`] and never sleeps.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::plan::{CostEstimate, PlanDocument};
use qemicore_common::schema::remediation::{PatchOp, Remediation};
use qemicore_common::schema::result::CalcResult;
use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::store::{CacheKey, ResultStore};

mod document;
mod graph;

pub use document::{DocumentTicket, GuardedDocument};
pub use graph::{GraphTicket, GuardedGraph};

/// Schema identifier of a [`GuardrailReport`].
pub const GUARDRAIL_SCHEMA: &str = "guardrail/0.1";
/// Schema identifier of [`Session::document`].
pub const SESSION_SCHEMA: &str = "session/0.1";

/// Default per-call wall-time ceiling, seconds.
pub const DEFAULT_CALL_SECONDS: f64 = 3600.0;
/// Default cumulative run time a session may spend, seconds.
pub const DEFAULT_SESSION_SECONDS: f64 = 86_400.0;
/// Default memory ceiling, bytes: the CLI's `--memory-gib` default.
pub const DEFAULT_MEMORY_BYTES: u64 = 4 << 30;
/// Default bytes of result document one call may add to the store.
pub const DEFAULT_CALL_DISK_BYTES: u64 = 64 << 20;
/// Default bytes of result document one session may add to the store.
pub const DEFAULT_SESSION_DISK_BYTES: u64 = 1 << 30;
/// Default number of `run` calls one session may make.
pub const DEFAULT_SESSION_JOBS: u64 = 1000;
/// Default `run` calls admitted in any sixty seconds.
pub const DEFAULT_JOBS_PER_MINUTE: u64 = 60;
/// Default tool calls of any kind admitted in any sixty seconds.
pub const DEFAULT_REQUESTS_PER_MINUTE: u64 = 600;
/// Default tool calls admitted and not yet answered at once.
pub const DEFAULT_CONCURRENT_CALLS: u64 = 64;

/// Largest rate a bucket accepts, per minute: beyond it the refill interval
/// would round to nothing and the limit would silently stop limiting.
pub const MAX_RATE_PER_MINUTE: u64 = 1_000_000;

const MINUTE: Duration = Duration::from_mins(1);

/// The ceilings of one session. `None` is an explicitly lifted ceiling, never
/// a default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Limits {
    /// Wall time of any one `run`, in seconds.
    pub call_seconds: f64,
    /// Cumulative wall time of the session's runs, in seconds.
    pub session_seconds: Option<f64>,
    /// Memory ceiling of a call that does not name one, in bytes.
    pub call_memory_bytes: u64,
    /// Memory ceiling no call may exceed, in bytes. Jobs run one at a time,
    /// so it is also the session's peak.
    pub session_memory_bytes: u64,
    /// Bytes of result document one call may add to the store.
    pub call_disk_bytes: u64,
    /// Bytes of result document the session may add to the store.
    pub session_disk_bytes: Option<u64>,
    /// `run` calls the session may make.
    pub session_jobs: Option<u64>,
    /// `run` calls admitted in any sixty seconds.
    pub jobs_per_minute: Option<u64>,
    /// Tool calls of any kind admitted in any sixty seconds.
    pub requests_per_minute: Option<u64>,
    /// Tool calls admitted and not yet answered.
    pub concurrent_calls: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            call_seconds: DEFAULT_CALL_SECONDS,
            session_seconds: Some(DEFAULT_SESSION_SECONDS),
            call_memory_bytes: DEFAULT_MEMORY_BYTES,
            session_memory_bytes: DEFAULT_MEMORY_BYTES,
            call_disk_bytes: DEFAULT_CALL_DISK_BYTES,
            session_disk_bytes: Some(DEFAULT_SESSION_DISK_BYTES),
            session_jobs: Some(DEFAULT_SESSION_JOBS),
            jobs_per_minute: Some(DEFAULT_JOBS_PER_MINUTE),
            requests_per_minute: Some(DEFAULT_REQUESTS_PER_MINUTE),
            concurrent_calls: DEFAULT_CONCURRENT_CALLS,
        }
    }
}

impl Limits {
    /// Refuse a set of ceilings that cannot be enforced as written.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a non-positive or non-finite time, a zero
    /// byte, job or call ceiling, a call memory above the session's, or a rate
    /// above [`MAX_RATE_PER_MINUTE`].
    pub fn validate(&self) -> Result<()> {
        let bad = |field: &str, message: String| QError::InvalidInput {
            field: format!("limits.{field}"),
            message,
        };
        let seconds = |field: &str, value: f64| {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(bad(
                    field,
                    format!("wants a positive number of seconds, got {value}"),
                ))
            }
        };
        seconds("call_seconds", self.call_seconds)?;
        if let Some(value) = self.session_seconds {
            seconds("session_seconds", value)?;
        }
        for (field, value) in [
            ("call_memory_bytes", Some(self.call_memory_bytes)),
            ("session_memory_bytes", Some(self.session_memory_bytes)),
            ("call_disk_bytes", Some(self.call_disk_bytes)),
            ("session_disk_bytes", self.session_disk_bytes),
            ("session_jobs", self.session_jobs),
            ("concurrent_calls", Some(self.concurrent_calls)),
        ] {
            if value == Some(0) {
                return Err(bad(field, "wants a positive integer, got 0".into()));
            }
        }
        if self.call_memory_bytes > self.session_memory_bytes {
            return Err(bad(
                "call_memory_bytes",
                format!(
                    "{} B is above the session's ceiling of {} B, which no call may exceed",
                    self.call_memory_bytes, self.session_memory_bytes
                ),
            ));
        }
        for (field, value) in [
            ("jobs_per_minute", self.jobs_per_minute),
            ("requests_per_minute", self.requests_per_minute),
        ] {
            match value {
                Some(0) => return Err(bad(field, "wants a positive integer, got 0".into())),
                Some(rate) if rate > MAX_RATE_PER_MINUTE => {
                    return Err(bad(
                        field,
                        format!(
                            "{rate} is above {MAX_RATE_PER_MINUTE}; lift the limit with null \
                             (`unlimited`) rather than with a number it cannot enforce"
                        ),
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Which ceiling a report is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Limit {
    /// Wall time.
    WallTime,
    /// Memory.
    Memory,
    /// Number of jobs.
    Jobs,
    /// Store growth.
    Disk,
    /// Requests or jobs in a window.
    Rate,
    /// Calls admitted and not yet answered.
    Concurrency,
}

/// Whose ceiling it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    /// One call.
    Call,
    /// The session's running total.
    Session,
    /// The served interface's rate and concurrency.
    Interface,
}

/// What the guardrail did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// Nothing ran.
    Refused,
    /// The job ran and was cancelled at the ceiling; its result document is a
    /// complete `CANCELLED` document.
    CancelledByGuardrail,
    /// The job ran and its result is returned, but was not recorded in the
    /// store.
    NotRecorded,
}

/// Where a time estimate came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    /// `plan.cost`.
    pub source: String,
    /// The estimate's own confidence, as the plan states it.
    pub confidence: String,
    /// The cost model in one line.
    pub model: String,
}

/// A guardrail's answer: a refusal before anything ran, or what it did to a
/// run. Typed, so an agent branches on `code`, `limit` and `outcome` and reads
/// the numbers rather than a sentence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardrailReport {
    /// [`GUARDRAIL_SCHEMA`].
    pub schema: String,
    /// `GUARDRAIL_WALL_TIME`, `GUARDRAIL_MEMORY`, `GUARDRAIL_JOBS`,
    /// `GUARDRAIL_DISK`, `GUARDRAIL_RATE` or `GUARDRAIL_CONCURRENCY`.
    pub code: String,
    /// The ceiling.
    pub limit: Limit,
    /// Whose ceiling.
    pub scope: Scope,
    /// What happened.
    pub outcome: Outcome,
    /// Units of `ceiling`, `used` and `requested`.
    pub units: String,
    /// The ceiling in force.
    pub ceiling: f64,
    /// What the session had used of it before this call, or what the call
    /// had used when it was stopped.
    pub used: f64,
    /// What the call asked for or was estimated to need, where known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested: Option<f64>,
    /// The estimate behind `requested`, for a time refusal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<Estimate>,
    /// Seconds until the same call would be admitted, for a rate refusal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_seconds: Option<u64>,
    /// The refusal in one sentence.
    pub error: String,
    /// The ways through, in the result document's remediation schema.
    pub remediation: Vec<Remediation>,
}

/// The guardrail codes, what each means, and when it is raised — for
/// `explain` and the structured manual.
pub const GUARDRAIL_CODES: &[(&str, &str, &str)] = &[
    (
        "GUARDRAIL_WALL_TIME",
        "A wall-time ceiling refused or stopped the job.",
        "The plan's cost estimate is above the call's ceiling or the session's remaining time (refused), the session's time is spent (refused), or the job ran to the ceiling and was cancelled through its context (cancelled_by_guardrail, with a complete CANCELLED result).",
    ),
    (
        "GUARDRAIL_MEMORY",
        "The memory ceiling refused the job.",
        "The call asked for more memory than the session's ceiling, or the plan's memory verdict says the job's representation does not fit the call's ceiling.",
    ),
    (
        "GUARDRAIL_JOBS",
        "The session's job count is spent.",
        "The session has admitted as many `run` calls as its ceiling allows, or a `graph` call's steps, each a job, would pass it.",
    ),
    (
        "GUARDRAIL_DISK",
        "The store's growth ceiling refused the job or kept its result out of the store.",
        "The session has recorded its ceiling of result-document bytes (refused), or this result's document is larger than the per-call or remaining session allowance (not_recorded: the result is returned but not stored).",
    ),
    (
        "GUARDRAIL_RATE",
        "A rate limit refused the call; retry after the stated wait.",
        "More tool calls, or more `run` calls, arrived in the window than the session's rate admits; the token bucket names the wait.",
    ),
    (
        "GUARDRAIL_CONCURRENCY",
        "Too many calls are waiting for an answer.",
        "A call arrived while the session already had its ceiling of calls admitted and not yet answered.",
    ),
];

/// Monotonic time, injectable so that tests of rates and ceilings never sleep.
pub trait Clock: Send + Sync + std::fmt::Debug {
    /// Time since an arbitrary fixed origin.
    fn now(&self) -> Duration;
}

/// The machine's monotonic clock.
#[derive(Debug)]
pub struct SystemClock {
    origin: Instant,
}

impl SystemClock {
    /// A clock whose origin is now.
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Duration {
        self.origin.elapsed()
    }
}

/// A clock that moves only when told to, and optionally by a fixed step on
/// every reading.
#[derive(Debug, Default)]
pub struct ManualClock {
    nanos: AtomicU64,
    step_nanos: AtomicU64,
}

impl ManualClock {
    /// A clock at zero that does not move on its own.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A clock at zero that advances by `step` after every reading.
    #[must_use]
    pub fn stepping(step: Duration) -> Self {
        let clock = Self::default();
        clock
            .step_nanos
            .store(nanos_of(step), std::sync::atomic::Ordering::SeqCst);
        clock
    }

    /// Move the clock forward.
    pub fn advance(&self, by: Duration) {
        self.nanos
            .fetch_add(nanos_of(by), std::sync::atomic::Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Duration {
        let step = self.step_nanos.load(std::sync::atomic::Ordering::SeqCst);
        Duration::from_nanos(
            self.nanos
                .fetch_add(step, std::sync::atomic::Ordering::SeqCst),
        )
    }
}

fn nanos_of(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// A token bucket of `capacity` tokens a window, in the generic cell-rate
/// form: one theoretical arrival time in integer nanoseconds, so admission is
/// exact and reproducible for a given sequence of clock readings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBucket {
    window: u128,
    interval: u128,
    arrival: u128,
}

impl TokenBucket {
    /// A full bucket of `capacity` tokens refilled over `window`.
    #[must_use]
    pub fn new(capacity: u64, window: Duration) -> Self {
        let window = window.as_nanos();
        Self {
            window,
            interval: (window / u128::from(capacity.max(1))).max(1),
            arrival: 0,
        }
    }

    /// Take a token at `now`, or the wait until one is available.
    ///
    /// # Errors
    /// The time until the bucket would admit the call, which is at least one
    /// nanosecond.
    pub fn take(&mut self, now: Duration) -> std::result::Result<(), Duration> {
        let now = now.as_nanos();
        let next = self.arrival.max(now) + self.interval;
        if next - now > self.window {
            let wait = next - self.window - now;
            Err(Duration::from_nanos(
                u64::try_from(wait).unwrap_or(u64::MAX).max(1),
            ))
        } else {
            self.arrival = next;
            Ok(())
        }
    }
}

/// What a session has done, for its ceilings and for the caller to read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    /// Tool calls admitted.
    pub requests: u64,
    /// Calls admitted and not yet answered.
    pub in_flight: u64,
    /// `run` calls admitted.
    pub jobs: u64,
    /// Wall seconds the session's runs took, on the session's clock.
    pub seconds: f64,
    /// Bytes of result document recorded in the store.
    pub disk_bytes: u64,
    /// Whether a result has been kept out of the store because the session's
    /// remaining allowance could not hold it; later runs are then refused.
    pub disk_spent: bool,
    /// Runs the wall-time guardrail cancelled.
    pub cancelled: u64,
    /// Refusals so far, by guardrail code.
    pub refused: BTreeMap<String, u64>,
}

#[derive(Debug)]
struct State {
    usage: Usage,
    requests: Option<TokenBucket>,
    jobs: Option<TokenBucket>,
}

#[derive(Debug)]
struct Inner {
    limits: Limits,
    clock: Arc<dyn Clock>,
    state: Mutex<State>,
}

/// One caller's ceilings and counters. Cloning shares the session.
#[derive(Debug, Clone)]
pub struct Session {
    inner: Arc<Inner>,
}

/// A refusal of a plan or a run: by a guardrail, or by the engine itself.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// A ceiling refused it before anything ran.
    Guardrail(Box<GuardrailReport>),
    /// The engine refused the request, as `plan` and `run` would.
    Engine(QError),
}

/// A plan, and what the session's guardrails would answer to running it now.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardedPlan {
    /// The plan, as `qemicore plan` gives it.
    pub plan: PlanDocument,
    /// The guardrails' verdict on running it.
    pub admission: Admission,
}

/// The guardrails' verdict on a plan, before running it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Admission {
    /// Whether `run` would be admitted now.
    pub admitted: bool,
    /// How the wall-time ceiling would be enforced: `estimate` when the plan
    /// prices the job (refused in advance above the ceiling, cancelled at it
    /// otherwise), `cancellation` when it does not.
    pub time_enforcement: String,
    /// The wall-time ceiling the run would have, seconds.
    pub deadline_seconds: f64,
    /// The memory ceiling the run would have, bytes.
    pub memory_bytes: u64,
    /// What `run` would answer instead of running, when not admitted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refusals: Vec<GuardrailReport>,
}

/// A held tool-call slot: the call counts against the concurrency ceiling
/// until this is dropped, which is when it has been answered.
#[derive(Debug)]
pub struct Permit {
    session: Session,
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut state = self.session.state();
        state.usage.in_flight = state.usage.in_flight.saturating_sub(1);
    }
}

/// A `run` the guardrails admitted, to be executed on whatever thread the
/// caller chooses.
#[derive(Debug)]
pub struct Ticket {
    session: Session,
    spec: JobSpec,
    memory_bytes: u64,
    deadline_seconds: f64,
    scope: Scope,
    estimate: Option<(f64, Estimate)>,
    providers: crate::providers::Providers,
}

/// A run's result and what the guardrails did to it.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardedRun {
    /// The result document — a failed one for a refusal of the engine's own.
    pub result: CalcResult,
    /// What a guardrail did to the run, when it did anything.
    pub guardrail: Option<GuardrailReport>,
}

impl Session {
    /// A session under `limits`, reading time from `clock`.
    ///
    /// # Errors
    /// As [`Limits::validate`].
    pub fn new(limits: Limits, clock: Arc<dyn Clock>) -> Result<Self> {
        limits.validate()?;
        let requests = limits
            .requests_per_minute
            .map(|rate| TokenBucket::new(rate, MINUTE));
        let jobs = limits
            .jobs_per_minute
            .map(|rate| TokenBucket::new(rate, MINUTE));
        Ok(Self {
            inner: Arc::new(Inner {
                limits,
                clock,
                state: Mutex::new(State {
                    usage: Usage::default(),
                    requests,
                    jobs,
                }),
            }),
        })
    }

    /// The ceilings.
    #[must_use]
    pub fn limits(&self) -> &Limits {
        &self.inner.limits
    }

    /// The counters, as they stand.
    #[must_use]
    pub fn usage(&self) -> Usage {
        self.state().usage.clone()
    }

    /// The ceilings and counters as one document, for the `session` tool.
    #[must_use]
    pub fn document(&self) -> Value {
        json!({
            "schema": SESSION_SCHEMA,
            "limits": self.limits(),
            "usage": self.usage(),
            "time_enforcement": TIME_ENFORCEMENT,
            "disk_measure": DISK_MEASURE,
        })
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn now(&self) -> Duration {
        self.inner.clock.now()
    }

    fn refused(&self, report: GuardrailReport) -> Box<GuardrailReport> {
        *self
            .state()
            .usage
            .refused
            .entry(report.code.clone())
            .or_insert(0) += 1;
        Box::new(report)
    }

    /// Admit one tool call against the interface's rate and concurrency
    /// ceilings. The returned permit holds the call's slot until dropped.
    ///
    /// # Errors
    /// A `GUARDRAIL_RATE` refusal naming the wait, or a
    /// `GUARDRAIL_CONCURRENCY` refusal.
    pub fn admit_request(&self) -> std::result::Result<Permit, Box<GuardrailReport>> {
        let now = self.now();
        let limits = self.limits();
        let mut state = self.state();
        if state.usage.in_flight >= limits.concurrent_calls {
            let used = state.usage.in_flight;
            drop(state);
            return Err(self.refused(report(
                "GUARDRAIL_CONCURRENCY",
                Limit::Concurrency,
                Scope::Interface,
                "calls",
                count(limits.concurrent_calls),
                count(used),
                format!(
                    "the session already has {used} call{} admitted and not yet answered, its \
                     ceiling; wait for an answer before sending another",
                    plural(used)
                ),
                vec![Remediation::alternative(
                    "GUARDRAIL_CONCURRENCY",
                    "wait for an outstanding call to be answered, then send this one again",
                    "admits the call once a slot is free; nothing about the job changes",
                )],
            )));
        }
        if let Some(bucket) = state.requests.as_mut()
            && let Err(wait) = bucket.take(now)
        {
            let used = state.usage.requests;
            drop(state);
            let rate = limits.requests_per_minute.unwrap_or_default();
            return Err(self.refused(rate_report(
                "tool calls",
                rate,
                used,
                wait,
                "requests_per_minute",
            )));
        }
        state.usage.requests += 1;
        state.usage.in_flight += 1;
        drop(state);
        Ok(Permit {
            session: self.clone(),
        })
    }

    /// The memory a call may use: what it asked for, refused above the
    /// session's ceiling.
    fn call_memory(
        &self,
        requested: Option<u64>,
    ) -> std::result::Result<u64, Box<GuardrailReport>> {
        let limits = self.limits();
        match requested {
            None => Ok(limits.call_memory_bytes),
            Some(bytes) if bytes <= limits.session_memory_bytes => Ok(bytes),
            Some(bytes) => Err(self.refused(report(
                "GUARDRAIL_MEMORY",
                Limit::Memory,
                Scope::Session,
                "bytes",
                count(limits.session_memory_bytes),
                0.0,
                format!(
                    "the call asked for {bytes} B of memory and the session's ceiling is {} B, \
                     which no call may exceed",
                    limits.session_memory_bytes
                ),
                vec![Remediation::alternative(
                    "GUARDRAIL_MEMORY",
                    &format!(
                        "ask for at most {} GiB, or omit memory_gib for the session's default",
                        limits.session_memory_bytes >> 30
                    ),
                    "runs under the session's ceiling; a job that does not fit there is refused \
                     with the engine's own ways through",
                )],
            ))),
        }
    }

    /// Plan a job under the session: the plan `qemicore plan` gives, and what
    /// the guardrails would answer to running it now. Nothing is counted.
    ///
    /// # Errors
    /// [`Refusal::Guardrail`] for a memory request above the session's
    /// ceiling; [`Refusal::Engine`] for whatever `plan` refuses.
    pub fn plan(
        &self,
        spec: &JobSpec,
        memory_request: Option<u64>,
    ) -> std::result::Result<GuardedPlan, Refusal> {
        let memory = self
            .call_memory(memory_request)
            .map_err(Refusal::Guardrail)?;
        let plan = crate::plan(spec, memory).map_err(Refusal::Engine)?;
        let checks = self.checks(spec, memory, Some(&plan), true);
        let (deadline_seconds, _) = self.deadline();
        let admission = Admission {
            admitted: checks.is_empty(),
            time_enforcement: time_mode(&plan).into(),
            deadline_seconds,
            memory_bytes: memory,
            refusals: checks,
        };
        Ok(GuardedPlan { plan, admission })
    }

    /// The wall-time ceiling a run started now would have, and whose it is.
    fn deadline(&self) -> (f64, Scope) {
        let limits = self.limits();
        let remaining = limits
            .session_seconds
            .map(|ceiling| ceiling - self.state().usage.seconds);
        match remaining {
            Some(left) if left < limits.call_seconds => (left.max(0.0), Scope::Session),
            _ => (limits.call_seconds, Scope::Call),
        }
    }

    /// Every ceiling a run of `spec` would meet now, as the refusals it would
    /// get, in the order `run` applies them. The rate is left to the caller,
    /// which takes a token only when everything else admits the run.
    fn checks(
        &self,
        spec: &JobSpec,
        memory: u64,
        plan: Option<&PlanDocument>,
        has_store: bool,
    ) -> Vec<GuardrailReport> {
        let mut out = self.session_checks(has_store);
        if let Some(plan) = plan {
            out.extend(self.plan_checks(spec, memory, plan));
        }
        out
    }

    /// The session's running totals: jobs, time and store bytes spent.
    fn session_checks(&self, has_store: bool) -> Vec<GuardrailReport> {
        let limits = self.limits();
        let usage = self.usage();
        let mut out = Vec::new();
        if let Some(ceiling) = limits.session_jobs
            && usage.jobs >= ceiling
        {
            out.push(report(
                "GUARDRAIL_JOBS",
                Limit::Jobs,
                Scope::Session,
                "jobs",
                count(ceiling),
                count(usage.jobs),
                format!(
                    "the session's ceiling of {ceiling} job{} is reached",
                    plural(ceiling)
                ),
                vec![Remediation::alternative(
                    "GUARDRAIL_JOBS",
                    "a new session, or `serve --max-jobs` raised by the operator",
                    "admits further runs; the ceiling is the operator's, not the job's",
                )],
            ));
        }
        let (deadline, scope) = self.deadline();
        if scope == Scope::Session && deadline <= 0.0 {
            out.push(report(
                "GUARDRAIL_WALL_TIME",
                Limit::WallTime,
                Scope::Session,
                "s",
                limits.session_seconds.unwrap_or_default(),
                usage.seconds,
                format!(
                    "the session has spent its {} s of run time",
                    limits.session_seconds.unwrap_or_default()
                ),
                vec![Remediation::alternative(
                    "GUARDRAIL_WALL_TIME",
                    "a new session, or `serve --max-session-seconds` raised by the operator",
                    "admits further runs; the ceiling is the operator's, not the job's",
                )],
            ));
        }
        if has_store
            && let Some(ceiling) = limits.session_disk_bytes
            && (usage.disk_bytes >= ceiling || usage.disk_spent)
        {
            out.push(report(
                "GUARDRAIL_DISK",
                Limit::Disk,
                Scope::Session,
                "bytes",
                count(ceiling),
                count(usage.disk_bytes),
                format!(
                    "the session has recorded {} B of result documents and its {ceiling} B \
                     ceiling cannot hold another",
                    usage.disk_bytes
                ),
                vec![Remediation::alternative(
                    "GUARDRAIL_DISK",
                    "a new session, or `serve --max-disk-mib` raised by the operator",
                    "admits further runs into the store",
                )],
            ));
        }
        out
    }

    /// What the plan's estimates say against the call's ceilings.
    fn plan_checks(
        &self,
        spec: &JobSpec,
        memory: u64,
        plan: &PlanDocument,
    ) -> Vec<GuardrailReport> {
        let limits = self.limits();
        let usage = self.usage();
        let (deadline, scope) = self.deadline();
        let mut out = Vec::new();
        if let CostEstimate::Predicted {
            seconds,
            model,
            confidence,
        } = &plan.cost
            && *seconds > deadline
        {
            let used = if scope == Scope::Session {
                usage.seconds
            } else {
                0.0
            };
            let ceiling = if scope == Scope::Session {
                limits.session_seconds.unwrap_or_default()
            } else {
                limits.call_seconds
            };
            out.push(GuardrailReport {
                requested: Some(*seconds),
                estimate: Some(Estimate {
                    source: "plan.cost".into(),
                    confidence: confidence.clone(),
                    model: model.clone(),
                }),
                ..report(
                    "GUARDRAIL_WALL_TIME",
                    Limit::WallTime,
                    scope,
                    "s",
                    ceiling,
                    used,
                    format!(
                        "the plan prices this job at {seconds:.3} s ({confidence}), above the \
                         {deadline:.3} s the {} ceiling leaves",
                        if scope == Scope::Session {
                            "session's"
                        } else {
                            "call's"
                        }
                    ),
                    time_remediation(spec, deadline),
                )
            });
        }
        if !plan.memory.fits {
            let engine = QError::MemoryExceeded {
                requested_bytes: plan.memory.required_bytes,
                available_bytes: memory,
            };
            let mut ways: Vec<Remediation> = crate::remediation::for_error(&engine, spec)
                .into_iter()
                .map(|mut way| {
                    way.trigger = "GUARDRAIL_MEMORY".into();
                    way
                })
                .collect();
            ways.push(Remediation::alternative(
                "GUARDRAIL_MEMORY",
                "`serve --memory-gib` raised by the operator",
                "runs the same job under a larger ceiling",
            ));
            out.push(GuardrailReport {
                requested: Some(count(plan.memory.required_bytes)),
                ..report(
                    "GUARDRAIL_MEMORY",
                    Limit::Memory,
                    Scope::Call,
                    "bytes",
                    count(memory),
                    0.0,
                    format!(
                        "the plan needs {} B for its {} representation and workspaces; the call's \
                         ceiling is {memory} B",
                        plan.memory.required_bytes, plan.memory.fock
                    ),
                    ways,
                )
            });
        }
        out
    }

    /// Admit a `run` of `spec`: the session's ceilings, the plan's estimates,
    /// then the job rate. An admitted run is counted as a job here.
    ///
    /// A spec the planner refuses is not refused here: the run gives the
    /// engine's own refusal, with its remediations, as it always has. Such a
    /// run is admitted without an estimate and its time is enforced by
    /// cancellation.
    ///
    /// # Errors
    /// The first guardrail that refuses the run.
    pub fn admit_run(
        &self,
        spec: &JobSpec,
        memory_request: Option<u64>,
        has_store: bool,
    ) -> std::result::Result<Ticket, Box<GuardrailReport>> {
        self.admit_run_priced(spec, spec, memory_request, has_store)
    }

    /// [`Session::admit_run`] for a run of `spec` whose plan estimates are
    /// those of `priced`: the job a planner decided `spec` will run (see
    /// [`crate::providers`]). The ticket runs `spec`.
    ///
    /// # Errors
    /// As [`Session::admit_run`].
    pub fn admit_run_priced(
        &self,
        spec: &JobSpec,
        priced: &JobSpec,
        memory_request: Option<u64>,
        has_store: bool,
    ) -> std::result::Result<Ticket, Box<GuardrailReport>> {
        let memory = self.call_memory(memory_request)?;
        // Session ceilings first: a spent session should not pay for a plan.
        if let Some(first) = self
            .checks(spec, memory, None, has_store)
            .into_iter()
            .next()
        {
            return Err(self.refused(first));
        }
        let ctx = Ctx::new().with_memory_limit(memory);
        let plan = crate::plan_with_ctx(&ctx, priced).ok();
        if let Some(first) = self
            .checks(priced, memory, plan.as_ref(), has_store)
            .into_iter()
            .next()
        {
            return Err(self.refused(first));
        }
        let now = self.now();
        let mut state = self.state();
        if let Some(bucket) = state.jobs.as_mut()
            && let Err(wait) = bucket.take(now)
        {
            let used = state.usage.jobs;
            drop(state);
            let rate = self.limits().jobs_per_minute.unwrap_or_default();
            return Err(self.refused(rate_report("jobs", rate, used, wait, "jobs_per_minute")));
        }
        state.usage.jobs += 1;
        drop(state);
        let (deadline_seconds, scope) = self.deadline();
        let estimate = plan.as_ref().and_then(|plan| match &plan.cost {
            CostEstimate::Predicted {
                seconds,
                model,
                confidence,
            } => Some((
                *seconds,
                Estimate {
                    source: "plan.cost".into(),
                    confidence: confidence.clone(),
                    model: model.clone(),
                },
            )),
            CostEstimate::NotYet { .. } => None,
        });
        Ok(Ticket {
            session: self.clone(),
            spec: spec.clone(),
            memory_bytes: memory,
            deadline_seconds,
            scope,
            estimate,
            providers: crate::providers::Providers::none(),
        })
    }
}

/// The two ways the wall-time ceiling is enforced, as the session document
/// and the capabilities document state them.
pub const TIME_ENFORCEMENT: &str = "A run the plan prices (plan.cost.seconds, a heuristic) above \
     the remaining ceiling is refused before anything is computed. Every admitted run has a \
     watchdog on the session's clock that cancels it through its context at the ceiling; the \
     answer is then a complete CANCELLED result marked cancelled_by_guardrail. A plan whose cost \
     is not_yet can only be enforced the second way.";

/// What the disk ceilings measure.
pub const DISK_MEASURE: &str = "Bytes of result document recorded in the session's store \
     (deterministic; a lower bound on the file's growth). The served interface writes no \
     export files.";

fn time_mode(plan: &PlanDocument) -> &'static str {
    match plan.cost {
        CostEstimate::Predicted { .. } => "estimate",
        CostEstimate::NotYet { .. } => "cancellation",
    }
}

impl Ticket {
    /// The memory ceiling the run's context must carry, bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// The job.
    #[must_use]
    pub fn spec(&self) -> &JobSpec {
        &self.spec
    }

    /// The run with `providers` deciding its adaptive steps
    /// ([`crate::execute_with`]).
    #[must_use]
    pub fn with_providers(mut self, providers: crate::providers::Providers) -> Self {
        self.providers = providers;
        self
    }

    /// A context for the run: the admitted memory ceiling and nothing else.
    /// A caller adds its progress sink and keeps a clone for cancellation.
    #[must_use]
    pub fn context(&self) -> Ctx {
        Ctx::new().with_memory_limit(self.memory_bytes)
    }

    /// A context whose memory ceiling is above the admitted one, refused.
    fn oversized(&self, ctx: &Ctx) -> Option<GuardedRun> {
        (ctx.memory().limit() > self.memory_bytes).then(|| {
            let error = QError::InvalidInput {
                field: "ctx.memory".into(),
                message: format!(
                    "the run's context allows {} B, above the {} B its admission granted",
                    ctx.memory().limit(),
                    self.memory_bytes
                ),
            };
            GuardedRun {
                result: failed_document(ctx, error, &self.spec),
                guardrail: None,
            }
        })
    }

    /// Run the admitted job under a watchdog on the session's clock, through
    /// `store` when there is one, and settle the session's time and disk.
    ///
    /// `ctx` must not carry a memory ceiling above [`Ticket::memory_bytes`];
    /// one that does is refused rather than trusted.
    #[must_use]
    pub fn execute(self, ctx: &Ctx, store: Option<&mut dyn ResultStore>) -> GuardedRun {
        let session = self.session.clone();
        if let Some(refused) = self.oversized(ctx) {
            return refused;
        }
        let spec = &self.spec;
        let providers = &self.providers;
        let watch = watched(
            &session,
            self.deadline_seconds,
            ctx,
            store,
            |store| match store {
                None => crate::execute_with(ctx, spec, providers),
                Some(metered) => {
                    crate::store::execute_cached_providers(ctx, spec, Some(metered), providers)
                }
            },
        );
        let mut result = match watch.outcome {
            Ok(result) => result,
            Err(error) => failed_document(ctx, error, &self.spec),
        };
        let cancelled = watch.tripped
            && result
                .error
                .as_ref()
                .is_some_and(|e| matches!(e, QError::Cancelled { .. }));
        session.settle(watch.elapsed, watch.metered, cancelled);
        let mut guardrail = None;
        if cancelled {
            let ways = time_remediation(&self.spec, self.deadline_seconds);
            result.remediation.extend(ways.iter().cloned());
            let used = match self.scope {
                Scope::Session => session.usage().seconds,
                _ => watch.elapsed,
            };
            guardrail = Some(cancelled_report(
                self.scope,
                session.limits(),
                self.deadline_seconds,
                used,
                self.estimate,
                ways,
            ));
        } else if let Some((_, Some((bytes, scope, ceiling)))) = watch.metered {
            guardrail = Some(not_recorded_report(bytes, scope, ceiling, watch.disk_used));
        }
        GuardedRun { result, guardrail }
    }
}

/// What a store wrapped by the disk ceilings recorded: bytes written, and
/// the first record kept out with its bytes, whose ceiling and that ceiling.
type Metered = (u64, Option<(u64, Scope, u64)>);

/// What a run under the watchdog left behind.
struct Watched<T> {
    /// What the run returned.
    outcome: T,
    /// Seconds it took on the session's clock.
    elapsed: f64,
    /// Whether the watchdog cancelled it.
    tripped: bool,
    /// What the metered store recorded, when there was a store.
    metered: Option<Metered>,
    /// The session's store bytes before the run.
    disk_used: u64,
}

/// Run `run` under a watchdog on the session's clock that cancels `ctx` at
/// `deadline_seconds`, lending it `store` wrapped by the disk ceilings.
fn watched<T>(
    session: &Session,
    deadline_seconds: f64,
    ctx: &Ctx,
    store: Option<&mut dyn ResultStore>,
    run: impl FnOnce(Option<&mut dyn ResultStore>) -> T,
) -> Watched<T> {
    let start = session.now();
    let deadline = start + Duration::from_secs_f64(deadline_seconds);
    let tripped = AtomicBool::new(false);
    let done = AtomicBool::new(false);
    let limits = session.limits().clone();
    let disk_used = session.usage().disk_bytes;
    let session_disk_left = limits
        .session_disk_bytes
        .map(|ceiling| ceiling.saturating_sub(disk_used));
    let mut metered = None;
    let outcome = std::thread::scope(|scope| {
        // Checked once before the job starts, so a ceiling already passed
        // on the session's clock cancels deterministically.
        if session.now() >= deadline {
            tripped.store(true, Ordering::Release);
            ctx.cancel_token().cancel();
        }
        scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                if session.now() >= deadline {
                    tripped.store(true, Ordering::Release);
                    ctx.cancel_token().cancel();
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        });
        let outcome = match store {
            None => run(None),
            Some(inner) => {
                let mut wrapper = MeteredStore {
                    inner,
                    call_ceiling: limits.call_disk_bytes,
                    session_left: session_disk_left,
                    written: 0,
                    skipped: None,
                };
                let outcome = run(Some(&mut wrapper));
                metered = Some((wrapper.written, wrapper.skipped));
                outcome
            }
        };
        done.store(true, Ordering::Release);
        outcome
    });
    Watched {
        outcome,
        elapsed: session.now().saturating_sub(start).as_secs_f64(),
        tripped: tripped.load(Ordering::Acquire),
        metered,
        disk_used,
    }
}

impl Session {
    /// Add a finished run's time, store bytes and cancellation to the
    /// session's counters.
    fn settle(&self, elapsed: f64, metered: Option<Metered>, cancelled: bool) {
        let mut state = self.state();
        state.usage.seconds += elapsed;
        if let Some((written, skipped)) = metered {
            state.usage.disk_bytes += written;
            if matches!(skipped, Some((_, Scope::Session, _))) {
                state.usage.disk_spent = true;
            }
        }
        if cancelled {
            state.usage.cancelled += 1;
        }
    }
}

/// The report on a run the wall-time watchdog cancelled.
fn cancelled_report(
    scope: Scope,
    limits: &Limits,
    deadline_seconds: f64,
    used: f64,
    estimate: Option<(f64, Estimate)>,
    ways: Vec<Remediation>,
) -> GuardrailReport {
    let ceiling = match scope {
        Scope::Session => limits.session_seconds.unwrap_or_default(),
        _ => limits.call_seconds,
    };
    let (requested, estimate) = estimate.map_or((None, None), |(seconds, estimate)| {
        (Some(seconds), Some(estimate))
    });
    GuardrailReport {
        outcome: Outcome::CancelledByGuardrail,
        requested,
        estimate,
        ..report(
            "GUARDRAIL_WALL_TIME",
            Limit::WallTime,
            scope,
            "s",
            ceiling,
            used,
            format!(
                "the job reached the {deadline_seconds:.3} s wall-time ceiling and was cancelled \
                 through its context; the result is the complete CANCELLED document"
            ),
            ways,
        )
    }
}

/// The report on a result kept out of the store.
fn not_recorded_report(bytes: u64, scope: Scope, ceiling: u64, disk_used: u64) -> GuardrailReport {
    GuardrailReport {
        outcome: Outcome::NotRecorded,
        requested: Some(count(bytes)),
        ..report(
            "GUARDRAIL_DISK",
            Limit::Disk,
            scope,
            "bytes",
            count(ceiling),
            count(disk_used),
            format!(
                "the result's {bytes} B document is above what the {} disk ceiling leaves; it is \
                 returned here and was not recorded in the store",
                if scope == Scope::Session {
                    "session's"
                } else {
                    "call's"
                }
            ),
            vec![Remediation::alternative(
                "GUARDRAIL_DISK",
                "`serve --max-call-disk-mib` or `--max-disk-mib` raised by the operator",
                "records results of this size",
            )],
        )
    }
}

/// The ways through a wall-time refusal: a budget the contract can choose a
/// level within, when the job asked the contract for one, and the operator's
/// ceiling.
fn time_remediation(spec: &JobSpec, deadline: f64) -> Vec<Remediation> {
    let mut ways = Vec::new();
    if spec.task.target.is_some() && deadline >= 1.0 {
        ways.push(
            Remediation::patch(
                "GUARDRAIL_WALL_TIME",
                vec![PatchOp::add(
                    "/task/budget",
                    format!("{} s", deadline.floor()),
                )],
                "the accuracy contract chooses the most accurate level predicted to finish \
                 inside the ceiling (a heuristic prediction, not a bound)",
            )
            .closing_with(
                "success, or TARGET_UNREACHABLE when no level meets the target within it",
            ),
        );
    }
    ways.push(Remediation::alternative(
        "GUARDRAIL_WALL_TIME",
        "`serve --max-seconds` (per call) or `--max-session-seconds` raised by the operator",
        "runs the same job under a longer ceiling",
    ));
    ways
}

#[allow(clippy::too_many_arguments)]
fn report(
    code: &str,
    limit: Limit,
    scope: Scope,
    units: &str,
    ceiling: f64,
    used: f64,
    error: String,
    remediation: Vec<Remediation>,
) -> GuardrailReport {
    GuardrailReport {
        schema: GUARDRAIL_SCHEMA.into(),
        code: code.into(),
        limit,
        scope,
        outcome: Outcome::Refused,
        units: units.into(),
        ceiling,
        used,
        requested: None,
        estimate: None,
        retry_after_seconds: None,
        error,
        remediation,
    }
}

fn rate_report(what: &str, rate: u64, used: u64, wait: Duration, field: &str) -> GuardrailReport {
    let seconds = wait.as_secs() + u64::from(wait.subsec_nanos() > 0);
    let seconds = seconds.max(1);
    GuardrailReport {
        retry_after_seconds: Some(seconds),
        ..report(
            "GUARDRAIL_RATE",
            Limit::Rate,
            if what == "jobs" {
                Scope::Session
            } else {
                Scope::Interface
            },
            &format!("{what} per minute"),
            count(rate),
            count(used),
            format!(
                "the session's rate of {rate} {what} per minute is reached ({field}); retry in \
                 {seconds} s"
            ),
            vec![Remediation::alternative(
                "GUARDRAIL_RATE",
                &format!("retry after {seconds} s"),
                "the token bucket has refilled by then; nothing about the job changes",
            )],
        )
    }
}

fn count(value: u64) -> f64 {
    value as f64
}

fn plural(n: u64) -> &'static str {
    if n == 1 { "" } else { "s" }
}

/// The failed document for an error raised before a run id existed, with the
/// engine's remediations — what `qemicore run` writes for a refusal.
#[must_use]
pub fn failed_document(ctx: &Ctx, error: QError, spec: &JobSpec) -> CalcResult {
    let remediation = crate::remediation::for_error(&error, spec);
    let mut failed = CalcResult::failed(crate::run_info(ctx, "unknown", 0.0), String::new(), error);
    failed.remediation = remediation;
    failed
}

/// A store that meters what it records against the disk ceilings and keeps
/// out what would pass them.
struct MeteredStore<'a> {
    inner: &'a mut dyn ResultStore,
    call_ceiling: u64,
    session_left: Option<u64>,
    written: u64,
    /// The first record kept out: its bytes, whose ceiling, and that ceiling.
    skipped: Option<(u64, Scope, u64)>,
}

impl ResultStore for MeteredStore<'_> {
    fn lookup(&self, key: &CacheKey) -> Result<Option<CalcResult>> {
        self.inner.lookup(key)
    }

    fn lookup_bounded(&self, key: &CacheKey, max_payload_bytes: u64) -> Result<Option<CalcResult>> {
        self.inner.lookup_bounded(key, max_payload_bytes)
    }

    fn record(
        &mut self,
        key: &CacheKey,
        result: &CalcResult,
        of_record: Option<&std::path::Path>,
    ) -> Result<()> {
        let bytes = result.to_json()?.len() as u64;
        let call_left = self.call_ceiling.saturating_sub(self.written);
        if bytes > call_left {
            self.skipped
                .get_or_insert((bytes, Scope::Call, self.call_ceiling));
            return Ok(());
        }
        if let Some(left) = self.session_left
            && bytes > left.saturating_sub(self.written)
        {
            self.skipped.get_or_insert((bytes, Scope::Session, left));
            return Ok(());
        }
        self.inner.record(key, result, of_record)?;
        self.written += bytes;
        Ok(())
    }

    fn record_spec(&mut self, key: &CacheKey, spec: &JobSpec) -> Result<()> {
        self.inner.record_spec(key, spec)
    }

    fn backend(&self) -> &'static str {
        self.inner.backend()
    }
}

/// The guardrails as the capabilities document and the manual describe them:
/// every ceiling with its default, scope, units and command-line flag, the
/// codes, and how time and disk are measured.
#[must_use]
pub fn capabilities() -> Value {
    let defaults = Limits::default();
    let mib = |bytes: u64| bytes >> 20;
    json!({
        "schema": GUARDRAIL_SCHEMA,
        "enforced_by": "the library entry points the served interface calls (qemicore_workflow::guardrails::Session), not the protocol loop",
        "limits": [
            {"name": "call_seconds", "flag": "--max-seconds", "scope": "call", "limit": "wall_time", "units": "s", "default": defaults.call_seconds},
            {"name": "session_seconds", "flag": "--max-session-seconds", "scope": "session", "limit": "wall_time", "units": "s", "default": defaults.session_seconds},
            {"name": "call_memory_bytes", "flag": "--call-memory-gib", "scope": "call", "limit": "memory", "units": "bytes", "default": defaults.call_memory_bytes},
            {"name": "session_memory_bytes", "flag": "--memory-gib", "scope": "session", "limit": "memory", "units": "bytes", "default": defaults.session_memory_bytes},
            {"name": "call_disk_bytes", "flag": "--max-call-disk-mib", "scope": "call", "limit": "disk", "units": "bytes", "default": defaults.call_disk_bytes, "default_mib": mib(defaults.call_disk_bytes)},
            {"name": "session_disk_bytes", "flag": "--max-disk-mib", "scope": "session", "limit": "disk", "units": "bytes", "default": defaults.session_disk_bytes},
            {"name": "session_jobs", "flag": "--max-jobs", "scope": "session", "limit": "jobs", "units": "jobs", "default": defaults.session_jobs},
            {"name": "jobs_per_minute", "flag": "--max-jobs-per-minute", "scope": "session", "limit": "rate", "units": "jobs per minute", "default": defaults.jobs_per_minute},
            {"name": "requests_per_minute", "flag": "--max-requests-per-minute", "scope": "interface", "limit": "rate", "units": "tool calls per minute", "default": defaults.requests_per_minute},
            {"name": "concurrent_calls", "flag": "--max-concurrent-calls", "scope": "interface", "limit": "concurrency", "units": "calls", "default": defaults.concurrent_calls}
        ],
        "lifting": "A session or rate ceiling is lifted only explicitly: `unlimited` on the command line, null in a `--limits` document. Nothing defaults to unlimited.",
        "limits_document": "serve --limits <file.json>: a JSON object with any of the limit names above; absent names keep their defaults",
        "codes": GUARDRAIL_CODES.iter().map(|(code, meaning, raised_when)| json!({"code": code, "meaning": meaning, "raised_when": raised_when})).collect::<Vec<_>>(),
        "outcomes": ["refused", "cancelled_by_guardrail", "not_recorded"],
        "time_enforcement": TIME_ENFORCEMENT,
        "disk_measure": DISK_MEASURE,
        "rate_algorithm": "token bucket (generic cell-rate form) in integer nanoseconds on the session's monotonic clock: a burst of the full rate, then one every 60 s / rate",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bucket_admits_its_burst_then_one_per_interval() {
        let mut bucket = TokenBucket::new(3, Duration::from_mins(1));
        for _ in 0..3 {
            assert!(bucket.take(Duration::ZERO).is_ok());
        }
        assert_eq!(
            bucket.take(Duration::ZERO),
            Err(Duration::from_secs(20)),
            "the fourth waits one interval, 60 s / 3"
        );
        assert!(bucket.take(Duration::from_secs(20)).is_ok());
        assert_eq!(
            bucket.take(Duration::from_secs(20)),
            Err(Duration::from_secs(20))
        );
        // A long pause refills the bucket to its capacity and no further.
        let later = Duration::from_secs(10_000);
        for _ in 0..3 {
            assert!(bucket.take(later).is_ok());
        }
        assert!(bucket.take(later).is_err());
    }

    #[test]
    fn defaults_are_finite_and_valid() {
        let limits = Limits::default();
        limits.validate().unwrap();
        assert!(limits.session_jobs.is_some() && limits.requests_per_minute.is_some());
    }

    #[test]
    fn a_limits_document_lifts_a_ceiling_only_by_saying_null() {
        let limits: Limits = serde_json::from_str(r#"{"session_jobs": null}"#).unwrap();
        assert_eq!(limits.session_jobs, None);
        assert_eq!(limits.jobs_per_minute, Some(DEFAULT_JOBS_PER_MINUTE));
        assert!(serde_json::from_str::<Limits>(r#"{"session_job": 3}"#).is_err());
        let zero = Limits {
            concurrent_calls: 0,
            ..Limits::default()
        };
        assert!(zero.validate().is_err());
    }

    #[test]
    fn concurrency_counts_unanswered_calls() {
        let session = Session::new(
            Limits {
                concurrent_calls: 2,
                ..Limits::default()
            },
            Arc::new(ManualClock::new()),
        )
        .unwrap();
        let a = session.admit_request().unwrap();
        let _b = session.admit_request().unwrap();
        let refused = session.admit_request().unwrap_err();
        assert_eq!(refused.code, "GUARDRAIL_CONCURRENCY");
        drop(a);
        assert!(session.admit_request().is_ok());
        assert_eq!(session.usage().refused["GUARDRAIL_CONCURRENCY"], 1);
    }
}
