//! `WorkflowPlanner`: the trait a planning model or an outside agent
//! implements, with the deterministic planner as its
//! default.
//!
//! [`crate::plan::plan_with_ctx`] is [`Deterministic`] — every plan this
//! engine makes goes through the trait. A planner of any other kind goes
//! through [`recorded`], which applies the never-worse check below and falls
//! back to the deterministic plan when the proposal fails it or the planner
//! fails.
//!
//! # The never-worse check
//!
//! A proposal is a [`PlanDocument`]: the job the planner would run, planned.
//! It is held to the deterministic plan of the same request, and to the
//! accuracy contract's own accounting of the level it names:
//!
//! - **Honest.** The deterministic planner, given the proposal's own spec,
//!   returns the proposal exactly: a plan is the promise the run keeps, and
//!   a proposal that is not what its spec would run is no plan.
//! - **Pinned stays pinned.** When the request pins its level (the default
//!   plan carries no contract), the proposal must *be* the default plan. A
//!   pinned level is the caller's decision, and a planner may not overrule it.
//! - **Same question.** When the contract chose the level, the proposal may
//!   change `method` and nothing else: the molecule, the task, the engine and
//!   every other block are the default spec's.
//! - **Meets the contract.** The level is a rung of [`crate::contract::LADDER`]
//!   whose calibrated error for the job's spin class
//!   ([`crate::contract::effective_error_for`]) is within the target, whose
//!   predicted cost is finite and, when the request gave a budget, within it —
//!   the contract's own condition for a rung, so the planner may choose any
//!   rung the contract would have accepted, not only its cheapest.
//! - **Fits** whenever the default fits.
//!
//! A learned-rung plan is never re-planned: its proposal must be the default.
//!
//! # Running a decision
//!
//! [`crate::execute_with`] with a planner in its [`crate::providers::Providers`]
//! consults it through [`recorded`] before anything is resolved and runs an
//! accepted proposal's `spec` — a pinned job, under the job's provider
//! names — with the record in the result's `decisions` block. [`Proposed`]
//! is the planner an outside agent is: one proposed level, judged here.
//!
//! # What is not here
//!
//! - **The legacy [`crate::plan::plan`].** The CLI's memory-ceiling entry
//!   keeps its own order of checks and is not routed through the trait.
//! - **A planning model.** [`Deterministic`] and [`Proposed`] are the
//!   planners in this crate; `qemicore-ai` holds a learned one and the
//!   bindings a Python one.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::{
    Boundary, Compare, DecisionSite, InputHash, Judge, ProviderIdentity, Recorded, Value, Verdict,
    decide, json,
};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::plan::{CostEstimate, PlanDocument};
use serde::{Deserialize, Serialize};

/// Provider id of the deterministic planner.
pub const DETERMINISTIC_ID: &str = "qemicore.workflow.plan";

/// Schema the request is hashed under.
const REQUEST_SCHEMA: &str = "workflow-planner-request/1";

/// What a planner is asked: one job, against this build's capabilities.
#[derive(Debug, Clone, Copy)]
pub struct PlanningRequest<'a> {
    /// The job as submitted.
    pub spec: &'a JobSpec,
}

impl PlanningRequest<'_> {
    /// The capability manifest of this build, for a planner
    /// that chooses among methods. Built on request: the deterministic
    /// planner does not read it.
    ///
    /// # Errors
    /// As [`crate::capabilities_document`].
    pub fn capabilities(&self) -> Result<Value> {
        crate::capabilities_document()
    }
}

/// Something that decides what a job will run.
pub trait WorkflowPlanner: Send + Sync {
    /// Who this is; fixed for the planner's lifetime.
    fn identity(&self) -> &ProviderIdentity;

    /// Plan the request. Callers other than [`crate::plan::plan_with_ctx`]
    /// should use [`recorded`], which checks and records the plan.
    ///
    /// # Errors
    /// Whatever stopped the plan; [`recorded`] falls back on any error but a
    /// cancellation.
    fn plan(&self, ctx: &Ctx, request: &PlanningRequest<'_>) -> Result<PlanDocument>;
}

/// The deterministic planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deterministic {
    identity: ProviderIdentity,
}

impl Default for Deterministic {
    fn default() -> Self {
        Self {
            identity: ProviderIdentity::deterministic(DETERMINISTIC_ID),
        }
    }
}

impl WorkflowPlanner for Deterministic {
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn plan(&self, ctx: &Ctx, request: &PlanningRequest<'_>) -> Result<PlanDocument> {
        crate::plan::deterministic(ctx, request.spec)
    }
}

/// A level an outside agent proposes for a job: the method, the basis and,
/// for a density functional, its name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    /// `method.method`.
    pub method: String,
    /// `method.basis`.
    pub basis: String,
    /// `method.functional`, for a density-functional level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub functional: Option<String>,
}

/// An outside agent as a planner: one proposed level, written into the
/// deterministic plan's own spec and planned. Honest by construction — the
/// never-worse check's other conditions are what a proposal can fail.
#[derive(Debug, Clone)]
pub struct Proposed {
    identity: ProviderIdentity,
    proposal: Proposal,
}

impl Proposed {
    /// `proposal`, by the agent `identity` names (an external provider with
    /// its model card, or it is not consulted).
    #[must_use]
    pub fn new(identity: ProviderIdentity, proposal: Proposal) -> Self {
        Self { identity, proposal }
    }

    /// The level proposed.
    #[must_use]
    pub fn proposal(&self) -> &Proposal {
        &self.proposal
    }
}

impl WorkflowPlanner for Proposed {
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn plan(&self, ctx: &Ctx, request: &PlanningRequest<'_>) -> Result<PlanDocument> {
        let default = crate::plan::deterministic(ctx, request.spec)?;
        let mut spec = default.spec;
        spec.method.method.clone_from(&self.proposal.method);
        spec.method.basis.clone_from(&self.proposal.basis);
        spec.method.functional = self.proposal.functional.clone().unwrap_or_default();
        spec.method.xc = None;
        crate::plan::deterministic(ctx, &spec)
    }
}

/// Run `planner` under the never-worse check of this module, falling back to
/// the deterministic plan, and record the decision.
///
/// # Errors
/// A cancellation; the deterministic planner's own refusal; or a spec that
/// cannot be hashed.
pub fn recorded(
    ctx: &Ctx,
    planner: &dyn WorkflowPlanner,
    spec: &JobSpec,
) -> Result<Recorded<PlanDocument>> {
    let default = Deterministic::default();
    let request = PlanningRequest { spec };
    let input_hash = InputHash::new(DecisionSite::WorkflowPlan)
        .document(spec, REQUEST_SCHEMA)?
        .finish();
    decide(
        ctx,
        &Boundary {
            site: DecisionSite::WorkflowPlan,
            provider: planner.identity(),
            default: default.identity(),
            input_hash,
        },
        &Check { ctx },
        |ctx| planner.plan(ctx, &request),
        |ctx| default.plan(ctx, &request),
    )
}

struct Check<'a> {
    ctx: &'a Ctx,
}

impl Judge<PlanDocument> for Check<'_> {
    fn compare(&self) -> Compare {
        Compare::Always
    }

    fn never_worse(
        &self,
        proposal: &PlanDocument,
        deterministic: Option<&PlanDocument>,
    ) -> Result<Verdict> {
        let Some(default) = deterministic else {
            return Ok(Verdict::Refuse(
                "no deterministic plan to compare with".into(),
            ));
        };
        if proposal == default {
            return Ok(Verdict::Accept);
        }
        let Some(contract) = default.plan.contract.as_ref() else {
            return Ok(Verdict::Refuse(
                "the job pins its level; a planner may not change a pinned job".into(),
            ));
        };
        if contract.learned.is_some() {
            return Ok(Verdict::Refuse(
                "a learned-rung plan is the contract's own and is not re-planned".into(),
            ));
        }
        let mut probe = proposal.spec.clone();
        probe.method = default.spec.method.clone();
        if probe != default.spec {
            return Ok(Verdict::Refuse(
                "the proposal changes more than the level: only `method` may differ".into(),
            ));
        }
        let rung = crate::contract::LADDER.iter().find(|rung| {
            let mut applied = default.spec.clone();
            rung.apply_to(&mut applied);
            applied.method == proposal.spec.method
        });
        let Some(rung) = rung else {
            return Ok(Verdict::Refuse(
                "the proposed level is not a rung of the accuracy ladder".into(),
            ));
        };
        let error = crate::contract::effective_error_for(
            rung,
            crate::contract::SpinClass::of(&default.spec),
        );
        if error.is_nan() || error > contract.target {
            return Ok(Verdict::Refuse(format!(
                "the contract's calibrated error for {}/{} is {error:e} Ha, past the target of \
                 {:e} Ha",
                rung.model_method(),
                rung.basis,
                contract.target
            )));
        }
        let seconds = crate::settings::rung_predictor(&default.spec)(rung);
        if !(seconds.is_finite() && seconds >= 0.0) {
            return Ok(Verdict::Refuse(
                "the contract's cost model has no prediction for the proposed level".into(),
            ));
        }
        if let Some(budget) = contract.budget_seconds
            && seconds > budget
        {
            return Ok(Verdict::Refuse(format!(
                "the proposed level is predicted to take {seconds} s, past the budget of {budget} s"
            )));
        }
        if default.memory.fits && !proposal.memory.fits {
            return Ok(Verdict::Refuse(
                "the proposal does not fit the memory ceiling the default fits".into(),
            ));
        }
        let replanned = crate::plan::deterministic(self.ctx, &proposal.spec)?;
        if replanned != *proposal {
            return Ok(Verdict::Refuse(
                "the proposal is not the plan its own spec gives".into(),
            ));
        }
        Ok(Verdict::Accept)
    }

    fn summary(&self, value: &PlanDocument) -> Value {
        let seconds = match &value.cost {
            CostEstimate::Predicted { seconds, .. } => Some(*seconds),
            CostEstimate::NotYet { .. } => None,
        };
        json!({
            "run_id": value.run_id,
            "level": value.plan.level,
            "rationale": value.plan.rationale,
            "fits": value.memory.fits,
            "predicted_seconds": seconds,
        })
    }
}

#[cfg(test)]
mod tests;
