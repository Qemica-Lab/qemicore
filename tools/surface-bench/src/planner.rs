//! An agent as a planner, through the
//! `WorkflowPlanner` boundary.
//!
//! An agent that wants to *choose* a level rather than accept the
//! deterministic ladder proposes one. The surface's `plan` and `run` take
//! the proposal as a `planner` argument — the agent's identity, its model
//! card and the level — wrap it in a planner of kind `external` and hand it
//! to the engine's own never-worse check, which accepts it or refuses it
//! and runs the deterministic default, and records the decision in the
//! answer's `decisions`. The session collects those records for the report;
//! the baseline agent plans and runs with the argument directly.
//!
//! # The bench's tool, now a forwarding rule
//!
//! Before the surface took the argument the bench served an extra tool,
//! [`TOOL`], and answered it from the library. It is still listed, so an
//! external agent written against it keeps working, but it is a forwarding
//! rule now: [`plan_arguments`] turns its arguments into a `plan` call with
//! a `planner`, the engine answers, and [`reshaped`] gives the agent the
//! document the tool always answered with. Its calls count against the
//! budget like any other.
//!
//! # What is not here
//!
//! - **A prompt hash.** The planner contract names model identity, prompt hash and
//!   the overridden choice. The model card has no prompt field; an agent
//!   that is a prompted model states the hash of its model id and prompt as
//!   the card's `weights_hash` and says so in `runtime`. The decision
//!   record carries the overridden deterministic choice itself.
//! - **The other boundaries.** The SCF guess, active space and overlap
//!   sites are named in a job's `task.providers` and resolved by the
//!   engine's registry; an agent does not supply them as code.

use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::model_card::ModelCard;
use qemicore_common::provenance::record::{ProviderIdentity, ProviderKind};
use qemicore_common::schema::job::JobSpec;
use qemicore_workflow::planner::{self, Proposal, Proposed};
use serde::Deserialize;
use serde_json::{Value, json};

/// The bench's planner tool.
pub const TOOL: &str = "propose_plan";

/// Schema identifier of the tool's answer.
pub const DECISION_SCHEMA: &str = "surface-bench-planner-decision/0.1";

/// Who answers the tool now.
const SERVED_BY: &str =
    "surface-bench, forwarding to the surface's `plan` with a `planner` argument";

/// The tool as `tools/list` reports it.
#[must_use]
pub fn descriptor() -> Value {
    json!({
        "name": TOOL,
        "x-served-by": SERVED_BY,
        "description": "Propose the level a job should run at, as a WorkflowPlanner of kind external — the same as `plan` with a `planner` argument, which this forwards to. The engine's never-worse check judges the proposal against the deterministic plan of the same job: accepted, or refused with the deterministic default used in its place. Answers the decision record (provider, model card reference, outcome, the plan used and, when refused, the proposal) and the plan document decided on. Run the job with the same `planner` argument on `run` to compute it. A provider without a model card is not consulted.",
        "inputSchema": {"type": "object", "properties": {
            "job": {"type": "object", "description": "the job document, as `plan` takes it"},
            "proposal": {"type": "object", "properties": {
                "method": {"type": "string"},
                "basis": {"type": "string"},
                "functional": {"type": "string"}
            }, "required": ["method", "basis"]},
            "provider": {"type": "object", "properties": {
                "id": {"type": "string"},
                "version": {"type": "string"},
                "model_card": {"type": "object", "description": "a qemicore.model-card.general/1 document"}
            }, "required": ["id", "version"]}
        }, "required": ["job", "proposal", "provider"]}
    })
}

/// Who proposes.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Provider {
    id: String,
    version: String,
    #[serde(default)]
    model_card: Option<ModelCard>,
}

/// The `plan` call [`TOOL`]'s arguments stand for.
///
/// # Errors
/// Arguments without a job, a proposal or a provider.
pub fn plan_arguments(arguments: &Value) -> Result<Value, String> {
    let get = |key: &str| {
        arguments
            .get(key)
            .cloned()
            .ok_or_else(|| format!("propose_plan needs a `{key}`"))
    };
    Ok(json!({
        "job": get("job")?,
        "planner": {"provider": get("provider")?, "proposal": get("proposal")?},
    }))
}

/// The surface's `plan` answer as [`TOOL`] answers: the decision record,
/// the card, the plan decided on — and the record for the transcript.
#[must_use]
pub fn reshaped(arguments: &Value, plan: &Value, is_error: bool) -> (Value, bool, Option<Value>) {
    if is_error {
        return (
            json!({
                "schema": DECISION_SCHEMA,
                "served_by": SERVED_BY,
                "error": plan.get("error").cloned().unwrap_or_else(|| plan.clone()),
            }),
            true,
            None,
        );
    }
    let record = plan["decisions"][0].clone();
    let mut decided = plan.clone();
    if let Some(object) = decided.as_object_mut() {
        object.remove("decisions");
    }
    (
        json!({
            "schema": DECISION_SCHEMA,
            "served_by": SERVED_BY,
            "decision": record,
            "model_card": arguments["provider"]["model_card"],
            "plan": decided,
        }),
        false,
        (!record.is_null()).then_some(record),
    )
}

/// Answer [`TOOL`] from the library alone, with no surface: the boundary
/// the surface's `planner` argument reaches, for a caller holding no
/// session.
///
/// # Errors
/// Arguments that do not parse, as a JSON-RPC `-32602` message.
pub fn propose(arguments: &Value) -> Result<(Value, bool, Option<Value>), String> {
    let job = arguments.get("job").ok_or("propose_plan needs a `job`")?;
    let spec = JobSpec::from_json(&job.to_string()).map_err(|e| format!("job: {e}"))?;
    let proposal: Proposal = serde_json::from_value(
        arguments
            .get("proposal")
            .cloned()
            .ok_or("propose_plan needs a `proposal`")?,
    )
    .map_err(|e| format!("proposal: {e}"))?;
    let provider: Provider = serde_json::from_value(
        arguments
            .get("provider")
            .cloned()
            .ok_or("propose_plan needs a `provider`")?,
    )
    .map_err(|e| format!("provider: {e}"))?;
    let model_card = provider
        .model_card
        .as_ref()
        .map(ModelCard::reference)
        .transpose()
        .map_err(|e| format!("model card: {e}"))?;
    let planner = Proposed::new(
        ProviderIdentity {
            id: provider.id,
            version: provider.version,
            kind: ProviderKind::External,
            model_card,
        },
        proposal,
    );
    Ok(match planner::recorded(&Ctx::new(), &planner, &spec) {
        Ok(recorded) => {
            let (plan, record) = recorded.into_parts();
            let record = serde_json::to_value(&record).map_err(|e| e.to_string())?;
            let document = json!({
                "schema": DECISION_SCHEMA,
                "served_by": "surface-bench, from the library",
                "decision": record,
                "model_card": provider.model_card,
                "plan": plan,
            });
            (document, false, Some(record))
        }
        // The deterministic planner's own refusal: the job is refused
        // whoever plans it, and the agent reads it as it would from `plan`.
        Err(error) => (
            json!({
                "schema": DECISION_SCHEMA,
                "served_by": "surface-bench, from the library",
                "error": serde_json::to_value(&error).unwrap_or_else(|_| json!(error.to_string())),
            }),
            true,
            None,
        ),
    })
}
