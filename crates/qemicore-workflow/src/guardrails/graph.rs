//! Workflow graphs under the session's ceilings: what the served `graph` tool
//! passes through.
//!
//! A graph is several jobs, so it is held to the same ceilings a `run` is,
//! counted the way they are spent:
//!
//! - **jobs**: every step of the graph is a job against `session_jobs`, and
//!   a graph whose steps would pass the ceiling is refused whole rather than
//!   run part-way; a network that climbs counts the most further jobs its
//!   climb can run (`climb_jobs` of the plan) as well, since which of them
//!   run is known only after the first pass; the rate takes one token per
//!   graph call, since the rate limits how often an agent loops, not how
//!   large one request is;
//! - **memory**: the call's ceiling is the graph's context, which every step
//!   runs under one at a time, and a graph whose largest step the plan says
//!   does not fit is refused;
//! - **wall time**: the graph's plan sums its steps' own predictions (each a
//!   heuristic). A sum above the remaining ceiling is refused before
//!   anything runs — a step the plan cannot price only adds to a sum already
//!   too large — and every admitted graph runs under the same watchdog a
//!   `run` does, which cancels it through its context at the ceiling. A
//!   cancelled graph still returns its document: the steps not reached are
//!   blocked by `[cancelled]`. A step the store already holds is priced as
//!   if it ran, as a cached `run` is;
//! - **disk**: every step's result, and then the graph's result and
//!   document, are metered against the store's growth ceilings; what would
//!   pass one is returned and not recorded.
//!
//! The document a graph call answers with is [`crate::graph::execute`]'s,
//! the same one `qemicore graph` prints; the guardrails add nothing to it
//! but a `guardrail` report when one acted.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::graph::{GraphPlan, GraphResult, GraphSpec};
use qemicore_common::schema::plan::CostEstimate;
use qemicore_common::schema::remediation::Remediation;
use qemicore_common::{QError, Result};

use super::{
    Estimate, GuardrailReport, Limit, Refusal, Scope, Session, cancelled_report, count,
    not_recorded_report, plural, report, watched,
};
use crate::store::{ResultStore, SqliteStore};

/// A graph run the guardrails admitted, to be executed on whatever thread the
/// caller chooses.
#[derive(Debug)]
pub struct GraphTicket {
    session: Session,
    spec: GraphSpec,
    steps: u64,
    memory_bytes: u64,
    deadline_seconds: f64,
    scope: Scope,
    estimate: Option<(f64, Estimate)>,
}

/// A graph run's result and what the guardrails did to it.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardedGraph {
    /// The graph's result document, as `qemicore graph` gives it.
    pub result: GraphResult,
    /// What a guardrail did to the run, when it did anything.
    pub guardrail: Option<GuardrailReport>,
}

/// The way through a wall-time ceiling the operator holds.
fn operator_time() -> Remediation {
    Remediation::alternative(
        "GUARDRAIL_WALL_TIME",
        "`serve --max-seconds` (per call) or `--max-session-seconds` raised by the operator",
        "runs the same graph under a longer ceiling",
    )
}

/// The estimate a graph plan gives for the whole graph, when it prices any
/// step: the sum, and where it came from.
fn graph_estimate(plan: &GraphPlan) -> Option<(f64, Estimate)> {
    let mut confidences: Vec<&str> = plan
        .steps
        .iter()
        .filter_map(|step| match &step.cost {
            Some(CostEstimate::Predicted { confidence, .. }) => Some(confidence.as_str()),
            _ => None,
        })
        .collect();
    if confidences.is_empty() {
        return None;
    }
    confidences.sort_unstable();
    confidences.dedup();
    Some((
        plan.predicted_seconds,
        Estimate {
            source: "graph_plan.predicted_seconds".into(),
            confidence: confidences.join(", "),
            model: format!(
                "the sum of the steps' own plan.cost over {} priced step{} of {}; steps run one \
                 at a time",
                plan.steps.len() - plan.unpriced.len(),
                plural((plan.steps.len() - plan.unpriced.len()) as u64),
                plan.steps.len()
            ),
        },
    ))
}

/// The jobs a graph is counted as: its steps, and the most a climb can add.
fn jobs_of(plan: &GraphPlan) -> u64 {
    (plan.steps.len() + plan.climb_jobs.unwrap_or(0)) as u64
}

/// The graph's largest step against the call's memory ceiling.
fn memory_check(plan: &GraphPlan, memory: u64) -> Option<GuardrailReport> {
    if plan.peak_memory_bytes <= memory {
        return None;
    }
    let largest = plan
        .steps
        .iter()
        .find(|step| step.memory_bytes == Some(plan.peak_memory_bytes))
        .map_or("?", |step| step.name.as_str());
    Some(GuardrailReport {
        requested: Some(count(plan.peak_memory_bytes)),
        ..report(
            "GUARDRAIL_MEMORY",
            Limit::Memory,
            Scope::Call,
            "bytes",
            count(memory),
            0.0,
            format!(
                "the graph's largest step, {largest:?}, needs {} B by its plan; the call's \
                 ceiling is {memory} B",
                plan.peak_memory_bytes
            ),
            vec![
                Remediation::alternative(
                    "GUARDRAIL_MEMORY",
                    "plan that step as a job (`plan` with its job) for the engine's own ways \
                     through, and apply them to the step",
                    "the step fits under the call's ceiling",
                ),
                Remediation::alternative(
                    "GUARDRAIL_MEMORY",
                    "`serve --memory-gib` raised by the operator",
                    "runs the same graph under a larger ceiling",
                ),
            ],
        )
    })
}

impl Session {
    /// Plan a graph under the session's memory ceiling for a call: the
    /// document `qemicore graph --plan` gives. Nothing is counted.
    ///
    /// # Errors
    /// [`Refusal::Guardrail`] for a memory request above the session's
    /// ceiling; [`Refusal::Engine`] for a graph [`crate::graph::check`]
    /// refuses.
    pub fn plan_graph(
        &self,
        spec: &GraphSpec,
        memory_request: Option<u64>,
    ) -> std::result::Result<GraphPlan, Refusal> {
        let memory = self
            .call_memory(memory_request)
            .map_err(Refusal::Guardrail)?;
        crate::graph::plan(&Ctx::new().with_memory_limit(memory), spec).map_err(Refusal::Engine)
    }

    /// What the graph's plan says against the call's and session's ceilings.
    fn graph_checks(&self, plan: &GraphPlan, memory: u64) -> Vec<GuardrailReport> {
        [
            self.jobs_check(plan),
            self.time_check(plan),
            memory_check(plan, memory),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Every step is a job, and so is every job a climb may add: refused
    /// whole when they would pass the session's ceiling.
    fn jobs_check(&self, plan: &GraphPlan) -> Option<GuardrailReport> {
        let ceiling = self.limits().session_jobs?;
        let used = self.usage().jobs;
        let steps = jobs_of(plan);
        if used.saturating_add(steps) <= ceiling {
            return None;
        }
        let left = ceiling.saturating_sub(used);
        Some(GuardrailReport {
            requested: Some(count(steps)),
            ..report(
                "GUARDRAIL_JOBS",
                Limit::Jobs,
                Scope::Session,
                "jobs",
                count(ceiling),
                count(used),
                format!(
                    "the graph has {steps} step{}{}, each a job, and the session's ceiling of \
                     {ceiling} leaves {left}",
                    plural(steps),
                    if plan.climb_jobs.is_some() {
                        " counting the most its climb can add"
                    } else {
                        ""
                    }
                ),
                vec![Remediation::alternative(
                    "GUARDRAIL_JOBS",
                    "a graph of fewer steps, a new session, or `serve --max-jobs` raised by the \
                     operator",
                    "admits the graph; the ceiling is the operator's, not the graph's",
                )],
            )
        })
    }

    /// The plan's summed estimate against the wall time left.
    fn time_check(&self, plan: &GraphPlan) -> Option<GuardrailReport> {
        let (deadline, scope) = self.deadline();
        let (seconds, estimate) = graph_estimate(plan)?;
        if seconds <= deadline {
            return None;
        }
        let limits = self.limits();
        let (ceiling, used) = if scope == Scope::Session {
            (
                limits.session_seconds.unwrap_or_default(),
                self.usage().seconds,
            )
        } else {
            (limits.call_seconds, 0.0)
        };
        Some(GuardrailReport {
            requested: Some(seconds),
            estimate: Some(estimate),
            ..report(
                "GUARDRAIL_WALL_TIME",
                Limit::WallTime,
                scope,
                "s",
                ceiling,
                used,
                format!(
                    "the graph's plan prices its steps at {seconds:.3} s together, above the \
                     {deadline:.3} s the {} ceiling leaves",
                    if scope == Scope::Session {
                        "session's"
                    } else {
                        "call's"
                    }
                ),
                vec![operator_time()],
            )
        })
    }

    /// Admit a graph: the session's ceilings, then the graph's plan against
    /// the job count, the wall time and the memory, then the job rate. Every
    /// step of an admitted graph is counted as a job here.
    ///
    /// # Errors
    /// [`Refusal::Guardrail`] with the first guardrail that refuses the
    /// graph; [`Refusal::Engine`] for a graph [`crate::graph::check`]
    /// refuses, as `qemicore graph` would.
    pub fn admit_graph(
        &self,
        spec: &GraphSpec,
        memory_request: Option<u64>,
        has_store: bool,
    ) -> std::result::Result<GraphTicket, Refusal> {
        let memory = self
            .call_memory(memory_request)
            .map_err(Refusal::Guardrail)?;
        // Session ceilings first: a spent session should not pay for a plan.
        if let Some(first) = self.session_checks(has_store).into_iter().next() {
            return Err(Refusal::Guardrail(self.refused(first)));
        }
        let plan = crate::graph::plan(&Ctx::new().with_memory_limit(memory), spec)
            .map_err(Refusal::Engine)?;
        if let Some(first) = self.graph_checks(&plan, memory).into_iter().next() {
            return Err(Refusal::Guardrail(self.refused(first)));
        }
        let now = self.now();
        let mut state = self.state();
        if let Some(bucket) = state.jobs.as_mut()
            && let Err(wait) = bucket.take(now)
        {
            let used = state.usage.jobs;
            drop(state);
            let rate = self.limits().jobs_per_minute.unwrap_or_default();
            return Err(Refusal::Guardrail(self.refused(super::rate_report(
                "jobs",
                rate,
                used,
                wait,
                "jobs_per_minute",
            ))));
        }
        let steps = jobs_of(&plan);
        state.usage.jobs += steps;
        drop(state);
        let (deadline_seconds, scope) = self.deadline();
        Ok(GraphTicket {
            session: self.clone(),
            spec: spec.clone(),
            steps,
            memory_bytes: memory,
            deadline_seconds,
            scope,
            estimate: graph_estimate(&plan),
        })
    }
}

/// Record the graph's result and document in the store under the same
/// allowances its steps were recorded under, and only when every step's
/// document was: the store keeps a graph only whole.
fn record_graph(
    session: &Session,
    sqlite: &SqliteStore,
    result: &GraphResult,
    spec: &GraphSpec,
    disk_used: u64,
    (written, skipped): &mut super::Metered,
) -> Result<()> {
    if skipped.is_some() {
        return Ok(());
    }
    let bytes = (result.to_json()?.len() + spec.to_json()?.len()) as u64;
    let limits = session.limits();
    let call_left = limits.call_disk_bytes.saturating_sub(*written);
    let session_allowance = limits
        .session_disk_bytes
        .map(|ceiling| ceiling.saturating_sub(disk_used));
    if bytes > call_left {
        *skipped = Some((bytes, Scope::Call, limits.call_disk_bytes));
    } else if let Some(allowance) = session_allowance
        && bytes > allowance.saturating_sub(*written)
    {
        *skipped = Some((bytes, Scope::Session, allowance));
    } else {
        crate::graph::store::record(sqlite, result)?;
        crate::graph::store::record_spec(sqlite, result, spec)?;
        *written += bytes;
    }
    Ok(())
}

impl GraphTicket {
    /// The memory ceiling the run's context must carry, bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// The graph.
    #[must_use]
    pub fn spec(&self) -> &GraphSpec {
        &self.spec
    }

    /// How many jobs the graph was counted as: its steps, and the most a
    /// climb can add.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// A context for the run: the admitted memory ceiling and nothing else.
    #[must_use]
    pub fn context(&self) -> Ctx {
        Ctx::new().with_memory_limit(self.memory_bytes)
    }

    /// Run the admitted graph under a watchdog on the session's clock,
    /// through `store` when there is one — every step's result, then the
    /// graph's result and document, metered against the disk ceilings — and
    /// settle the session's time and disk.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a context whose memory ceiling is above
    /// [`GraphTicket::memory_bytes`], and as [`crate::graph::execute`]. A
    /// step that fails, a graph that is cancelled and a document kept out of
    /// the store are all in the answer, not errors.
    pub fn execute(self, ctx: &Ctx, store: Option<&mut SqliteStore>) -> Result<GuardedGraph> {
        if ctx.memory().limit() > self.memory_bytes {
            return Err(QError::InvalidInput {
                field: "ctx.memory".into(),
                message: format!(
                    "the graph's context allows {} B, above the {} B its admission granted",
                    ctx.memory().limit(),
                    self.memory_bytes
                ),
            });
        }
        let session = self.session.clone();
        let spec = &self.spec;
        let (watch, store) = match store {
            Some(sqlite) => {
                let lent: &mut dyn ResultStore = &mut *sqlite;
                let watch = watched(&session, self.deadline_seconds, ctx, Some(lent), |store| {
                    crate::graph::execute(ctx, spec, store)
                });
                (watch, Some(sqlite))
            }
            None => (
                watched(&session, self.deadline_seconds, ctx, None, |store| {
                    crate::graph::execute(ctx, spec, store)
                }),
                None,
            ),
        };
        let result = match watch.outcome {
            Ok(result) => result,
            Err(error) => {
                session.settle(watch.elapsed, watch.metered, false);
                return Err(error);
            }
        };
        let mut metered = watch.metered;
        if let (Some(sqlite), Some(record)) = (store, metered.as_mut()) {
            record_graph(&session, sqlite, &result, spec, watch.disk_used, record)?;
        }
        let cancelled = watch.tripped
            && result.steps.iter().any(|step| {
                step.blocked_by
                    .iter()
                    .any(|by| by == &format!("[{}]", crate::graph::CANCELLED))
                    || matches!(step.error, Some(QError::Cancelled { .. }))
            });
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
                self.estimate,
                vec![operator_time()],
            );
            "the graph reached the wall-time ceiling and was cancelled through its context; the \
             result is the graph's complete document, the steps not reached blocked by \
             [cancelled]"
                .clone_into(&mut stopped.error);
            Some(stopped)
        } else if let Some((_, Some((bytes, scope, ceiling)))) = metered {
            let mut kept = not_recorded_report(bytes, scope, ceiling, watch.disk_used);
            kept.error = format!(
                "a {bytes} B document of this graph is above what the {} disk ceiling leaves and \
                 was not recorded; the graph's result is returned here, and the graph itself is \
                 recorded only when every one of its documents fits",
                if scope == Scope::Session {
                    "session's"
                } else {
                    "call's"
                }
            );
            Some(kept)
        } else {
            None
        };
        Ok(GuardedGraph { result, guardrail })
    }
}
