//! Quantum documents under the session's ceilings: what
//! the served `quantum` tool passes through.
//!
//! A quantum request — compile, simulate, prepare, estimate, solve, import a
//! hardware result — is not a `JobSpec` and has no plan to price it, so it
//! is held to the ceilings a `run` whose plan cannot price it is:
//!
//! - **jobs**: one job against `session_jobs` and one token of the job rate;
//! - **memory**: the call's ceiling is the request's context, which every
//!   module below enforces against its own workspace;
//! - **wall time**: enforced by cancellation only — the watchdog a `run`
//!   has cancels the request through its context at the ceiling, and the
//!   answer is the request's own `CANCELLED` result;
//! - **disk**: the result document recorded in the session's store (the
//!   table [`crate::quantum::store`] keeps) is metered against the store's
//!   growth ceilings; one that would pass them is returned and not recorded.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::remediation::Remediation;
use qemicore_common::{QError, Result};
use serde_json::Value;

use super::{
    GuardrailReport, Scope, Session, cancelled_report, not_recorded_report, rate_report, watched,
};
use crate::store::SqliteStore;

/// A quantum request the guardrails admitted, to be executed on whatever
/// thread the caller chooses.
#[derive(Debug)]
pub struct DocumentTicket {
    session: Session,
    memory_bytes: u64,
    deadline_seconds: f64,
    scope: Scope,
}

/// A quantum result and what the guardrails did to it.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardedDocument {
    /// The result document.
    pub document: Value,
    /// What a guardrail did to the request, when it did anything.
    pub guardrail: Option<GuardrailReport>,
}

fn operator_time() -> Remediation {
    Remediation::alternative(
        "GUARDRAIL_WALL_TIME",
        "`serve --max-seconds` (per call) or `--max-session-seconds` raised by the operator",
        "runs the same request under a longer ceiling",
    )
}

impl Session {
    /// Admit a quantum request: the session's ceilings, then the job rate.
    /// An admitted request is counted as one job here.
    ///
    /// # Errors
    /// The first guardrail that refuses the request.
    pub fn admit_document(
        &self,
        memory_request: Option<u64>,
        has_store: bool,
    ) -> std::result::Result<DocumentTicket, Box<GuardrailReport>> {
        let memory = self.call_memory(memory_request)?;
        if let Some(first) = self.session_checks(has_store).into_iter().next() {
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
        Ok(DocumentTicket {
            session: self.clone(),
            memory_bytes: memory,
            deadline_seconds,
            scope,
        })
    }
}

impl DocumentTicket {
    /// The memory ceiling the request's context must carry, bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// A context for the request: the admitted memory ceiling and nothing
    /// else.
    #[must_use]
    pub fn context(&self) -> Ctx {
        Ctx::new().with_memory_limit(self.memory_bytes)
    }

    /// Run `request` under a watchdog on the session's clock, record its
    /// result document in `store` when there is one and it fits the disk
    /// ceilings, and settle the session's time and disk.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a context whose memory ceiling is above
    /// [`DocumentTicket::memory_bytes`]; `request`'s own error (one raised
    /// before the request has an identity); a store that cannot be written.
    pub fn execute(
        self,
        ctx: &Ctx,
        store: Option<&SqliteStore>,
        request: impl FnOnce(&Ctx) -> Result<Value>,
    ) -> Result<GuardedDocument> {
        if ctx.memory().limit() > self.memory_bytes {
            return Err(QError::InvalidInput {
                field: "ctx.memory".into(),
                message: format!(
                    "the request's context allows {} B, above the {} B its admission granted",
                    ctx.memory().limit(),
                    self.memory_bytes
                ),
            });
        }
        let session = self.session.clone();
        let watch = watched(&session, self.deadline_seconds, ctx, None, |_| request(ctx));
        let cancelled_before = |error: &QError| watch.tripped && error.code() == "CANCELLED";
        let document = match watch.outcome {
            Ok(document) => document,
            Err(error) => {
                session.settle(watch.elapsed, None, cancelled_before(&error));
                return Err(error);
            }
        };
        let cancelled = watch.tripped
            && document.get("error_code").and_then(Value::as_str) == Some("CANCELLED");
        let mut metered = None;
        if let Some(sqlite) = store {
            let bytes = document.to_string().len() as u64;
            let limits = session.limits();
            let session_allowance = limits
                .session_disk_bytes
                .map(|ceiling| ceiling.saturating_sub(watch.disk_used));
            metered = Some(if bytes > limits.call_disk_bytes {
                (0, Some((bytes, Scope::Call, limits.call_disk_bytes)))
            } else if let Some(allowance) = session_allowance
                && bytes > allowance
            {
                (0, Some((bytes, Scope::Session, allowance)))
            } else {
                (crate::quantum::store::record(sqlite, &document)?, None)
            });
        }
        session.settle(watch.elapsed, metered, cancelled);
        let guardrail = if cancelled {
            let used = match self.scope {
                Scope::Session => session.usage().seconds,
                _ => watch.elapsed,
            };
            let mut stopped = cancelled_report(
                self.scope,
                session.limits(),
                self.deadline_seconds,
                used,
                None,
                vec![operator_time()],
            );
            "the request reached the wall-time ceiling and was cancelled through its context; \
             the result is the request's complete CANCELLED document"
                .clone_into(&mut stopped.error);
            Some(stopped)
        } else if let Some((_, Some((bytes, scope, ceiling)))) = metered {
            Some(not_recorded_report(bytes, scope, ceiling, watch.disk_used))
        } else {
            None
        };
        Ok(GuardedDocument {
            document,
            guardrail,
        })
    }
}
