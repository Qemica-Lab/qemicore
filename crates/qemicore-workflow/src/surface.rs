//! The served agent surface: the tools, their arguments and their documents,
//! under one guarded [`Session`].
//!
//! The protocol is a rendering; the operations are the API. `qemicore serve`
//! owns the transport — JSON-RPC lines on stdio, a job thread, progress and
//! cancellation notifications — and this module owns everything a tool call
//! means: which tools exist ([`tools`]), what each takes, what each answers,
//! and which ceilings each passes through. [`Surface::handle`] answers a whole
//! JSON-RPC message synchronously, running a job inline, so a caller with no
//! transport (a test's fixed-policy agent, an embedding program) speaks to
//! exactly the surface an MCP client reaches over a pipe.
//!
//! Every document an agent branches on is typed elsewhere and only assembled
//! here: plans with the guardrails' admission and the uncertainty report,
//! results with the same report and any guardrail report, refusals as
//! [`GuardrailReport`]s or as failed result documents with remediations.

use std::path::PathBuf;
use std::sync::Arc;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::graph::GraphSpec;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::Status;
use serde_json::{Value, json};

use crate::explain;
use crate::guardrails::{
    Clock, DocumentTicket, GraphTicket, GuardedGraph, GuardedRun, GuardrailReport, Limits, Permit,
    Refusal, Session, Ticket,
};
use crate::providers::{Named, Providers, Registry};

/// The protocol revisions the served interface answers to, newest first.
pub const PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// What the server says about itself on `initialize`.
pub const INSTRUCTIONS: &str = "A quantum-chemistry engine. Call `capabilities` first to learn the methods, the accuracy ladder, the codes and this session's guardrails; `plan` a job before `run` to see its level, identity, cost, uncertainty report and whether the guardrails admit it; every refusal and warning carries typed `remediation` patches against the job; `plan` and `run` take a `planner` (your proposed level, judged by the engine's never-worse check and recorded in `decisions`); `graph` runs jobs that read each other's results as one workflow; `quantum` runs the quantum document verbs (compile, simulate, prepare, estimate, solve, import_results, measurement_programs); `explain` answers any code or stored run id; `manual` is the structured manual.";

/// One tool call's answer: a document, and whether it is an error.
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    /// The document, the same JSON the CLI's equal path prints.
    pub document: Value,
    /// Whether the call failed: a refusal, a failed result.
    pub is_error: bool,
}

impl Answer {
    fn ok(document: Value) -> Self {
        Self {
            document,
            is_error: false,
        }
    }

    fn error(document: Value) -> Self {
        Self {
            document,
            is_error: true,
        }
    }

    fn refusal(report: &GuardrailReport) -> Self {
        Self::error(
            serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()})),
        )
    }

    /// The MCP `tools/call` result: the JSON as text for a client that reads
    /// text, and as `structuredContent` for one that reads data.
    #[must_use]
    pub fn content(&self) -> Value {
        json!({
            "content": [{"type": "text", "text": self.document.to_string()}],
            "structuredContent": self.document,
            "isError": self.is_error
        })
    }
}

/// What a tool call leads to.
#[derive(Debug)]
pub enum Call {
    /// An answer now.
    Answer(Answer),
    /// A run the guardrails admitted, to execute where the caller chooses.
    Run(Box<PendingRun>),
}

/// What an admitted run is: a job, a workflow graph or a quantum request.
#[derive(Debug)]
enum Admitted {
    Job(Box<Ticket>),
    Graph(Box<GraphTicket>),
    Quantum(Box<QuantumRun>),
}

/// An admitted quantum request and the providers it named.
#[derive(Debug)]
struct QuantumRun {
    ticket: DocumentTicket,
    request: crate::quantum::Request,
    providers: Providers,
}

/// An admitted run: a job (`run`) or a workflow graph (`graph`).
#[derive(Debug)]
pub struct PendingRun {
    admitted: Admitted,
    store: Option<PathBuf>,
}

/// How to answer for a run whose thread never returned: kept apart from the
/// run, which the thread owns.
#[derive(Debug, Clone)]
pub struct Failure {
    spec: Option<JobSpec>,
}

impl Failure {
    /// The answer for a run that ended with `error` and no document of its
    /// own: a failed result document with the engine's remediations for a
    /// job, an error document for a graph.
    #[must_use]
    pub fn answer(&self, ctx: &Ctx, error: qemicore_common::QError) -> Answer {
        match &self.spec {
            Some(spec) => Answer::error(
                serde_json::to_value(crate::guardrails::failed_document(ctx, error, spec))
                    .unwrap_or(Value::Null),
            ),
            None => error_document(&error),
        }
    }
}

impl PendingRun {
    /// The job, for a `run`; `None` for a graph.
    #[must_use]
    pub fn spec(&self) -> Option<&JobSpec> {
        match &self.admitted {
            Admitted::Job(ticket) => Some(ticket.spec()),
            Admitted::Graph(_) | Admitted::Quantum(_) => None,
        }
    }

    /// How to answer if the run's thread dies before it answers.
    #[must_use]
    pub fn failure(&self) -> Failure {
        Failure {
            spec: self.spec().cloned(),
        }
    }

    /// A context with the admitted memory ceiling; the caller may add a
    /// progress sink and keep a clone to cancel through.
    #[must_use]
    pub fn context(&self) -> Ctx {
        match &self.admitted {
            Admitted::Job(ticket) => ticket.context(),
            Admitted::Graph(ticket) => ticket.context(),
            Admitted::Quantum(run) => run.ticket.context(),
        }
    }

    /// Run it under the guardrails and answer: for a job, the result document
    /// with its uncertainty report and any guardrail report; for a graph, the
    /// graph's result document with any guardrail report.
    #[must_use]
    pub fn execute(self, ctx: &Ctx) -> Answer {
        let store = match &self.store {
            None => None,
            Some(path) => match crate::store::SqliteStore::open(path) {
                Ok(store) => Some(store),
                Err(error) => return self.failure().answer(ctx, error),
            },
        };
        match self.admitted {
            Admitted::Job(ticket) => {
                let mut store = store;
                run_answer(
                    &ticket.execute(
                        ctx,
                        store
                            .as_mut()
                            .map(|held| held as &mut dyn crate::store::ResultStore),
                    ),
                )
            }
            Admitted::Graph(ticket) => {
                let mut store = store;
                match ticket.execute(ctx, store.as_mut()) {
                    Ok(guarded) => graph_answer(&guarded),
                    Err(error) => error_document(&error),
                }
            }
            Admitted::Quantum(run) => {
                let QuantumRun {
                    ticket,
                    request,
                    providers,
                } = *run;
                let outcome = ticket.execute(ctx, store.as_ref(), |ctx| {
                    let response = crate::quantum::execute_with(ctx, &request, &providers)?;
                    serde_json::to_value(&response).map_err(|e| qemicore_common::QError::Internal {
                        location: "surface::quantum".into(),
                        message: e.to_string(),
                    })
                });
                match outcome {
                    Ok(guarded) => {
                        let is_error =
                            guarded.document.get("status").and_then(Value::as_str) == Some("fail");
                        let mut document = guarded.document;
                        if let Some(guardrail) = &guarded.guardrail
                            && let Some(object) = document.as_object_mut()
                            && let Ok(report) = serde_json::to_value(guardrail)
                        {
                            object.insert("guardrail".into(), report);
                        }
                        Answer { document, is_error }
                    }
                    Err(error) => error_document(&error),
                }
            }
        }
    }
}

/// The document an engine refusal outside a job answers with: the error,
/// typed as every result document types it.
fn error_document(error: &qemicore_common::QError) -> Answer {
    Answer::error(json!({
        "error": serde_json::to_value(error).unwrap_or_else(|_| json!(error.to_string()))
    }))
}

/// The document a graph run answers with: the graph's result document, the
/// one `qemicore graph` prints, and a `guardrail` report when one acted.
fn graph_answer(run: &GuardedGraph) -> Answer {
    let mut document = match serde_json::to_value(&run.result) {
        Ok(document) => document,
        Err(error) => return Answer::error(json!({"error": error.to_string()})),
    };
    if let Some(guardrail) = &run.guardrail
        && let Some(object) = document.as_object_mut()
        && let Ok(report) = serde_json::to_value(guardrail)
    {
        object.insert("guardrail".into(), report);
    }
    Answer {
        document,
        is_error: run.result.status == Status::Fail,
    }
}

/// The document a run answers with.
fn run_answer(run: &GuardedRun) -> Answer {
    let mut document = match serde_json::to_value(&run.result) {
        Ok(document) => document,
        Err(error) => return Answer::error(json!({"error": error.to_string()})),
    };
    if let Some(object) = document.as_object_mut() {
        if let Ok(report) = serde_json::to_value(explain::uncertainty::for_result(&run.result)) {
            object.insert("uncertainty_report".into(), report);
        }
        if let Some(guardrail) = &run.guardrail
            && let Ok(report) = serde_json::to_value(guardrail)
        {
            object.insert("guardrail".into(), report);
        }
    }
    Answer {
        document,
        is_error: run.result.status == Status::Fail,
    }
}

/// The served surface: a session's guardrails, its store, the CLI's
/// command table for the manual, and the provider registry the entry point
/// installed.
#[derive(Clone)]
pub struct Surface {
    session: Session,
    store: Option<PathBuf>,
    commands: Value,
    registry: Option<Arc<dyn Registry>>,
}

impl std::fmt::Debug for Surface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Surface")
            .field("session", &self.session)
            .field("store", &self.store)
            .field("registry", &self.registry.is_some())
            .finish_non_exhaustive()
    }
}

/// Where a call's providers come from, or the answer that refuses them.
enum Resolved {
    Providers(Box<Providers>),
    Refused(Answer),
}

impl Surface {
    /// A surface under `limits`, on `clock`, over `store` when there is one.
    ///
    /// # Errors
    /// As [`Limits::validate`].
    pub fn new(limits: Limits, clock: Arc<dyn Clock>, store: Option<PathBuf>) -> Result<Self> {
        Ok(Self {
            session: Session::new(limits, clock)?,
            store,
            commands: Value::Array(Vec::new()),
            registry: None,
        })
    }

    /// With a provider registry: the names a job's `task.providers` (and a
    /// quantum request's `overlap.provider`) may give, resolved to providers
    /// (see [`crate::providers`]). Without one only the defaults run.
    #[must_use]
    pub fn with_registry(mut self, registry: Arc<dyn Registry>) -> Self {
        self.registry = Some(registry);
        self
    }

    /// The providers a call runs with: the job's named providers through
    /// the registry, and the call's `planner`, an outside agent's proposal.
    fn providers_for(
        &self,
        names: Option<&qemicore_common::schema::providers::ProvidersSpec>,
        arguments: &Value,
        spec: Option<&JobSpec>,
    ) -> std::result::Result<Resolved, (i64, String)> {
        let refused = |error: qemicore_common::QError| {
            Resolved::Refused(match spec {
                Some(spec) => Answer::error(
                    serde_json::to_value(crate::guardrails::failed_document(
                        &Ctx::new(),
                        error,
                        spec,
                    ))
                    .unwrap_or(Value::Null),
                ),
                None => error_document(&error),
            })
        };
        let mut providers = Providers::none();
        if let (Some(names), Some(registry)) = (names, self.registry.as_ref())
            && !names.is_default()
        {
            match registry.resolve(&Ctx::new(), names) {
                Ok(resolved) => providers = resolved,
                Err(error) => return Ok(refused(error)),
            }
        }
        if let Some(planner) = planner_argument(arguments)? {
            providers.planner = Some(planner);
        }
        Ok(Resolved::Providers(Box::new(providers)))
    }

    /// With the CLI's commands, for the `manual` tool.
    #[must_use]
    pub fn with_commands(mut self, commands: Value) -> Self {
        self.commands = commands;
        self
    }

    /// The session.
    #[must_use]
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Admit one tool call against the interface's rate and concurrency.
    ///
    /// # Errors
    /// The refusal, as the answer to send.
    pub fn admit(&self) -> std::result::Result<Permit, Answer> {
        self.session
            .admit_request()
            .map_err(|report| Answer::refusal(&report))
    }

    /// The capabilities document with this session's ceilings in force.
    ///
    /// # Errors
    /// As [`crate::capabilities_document`].
    pub fn capabilities(&self) -> Result<Value> {
        let mut document = crate::capabilities_document()?;
        if let Some(registry) = self.registry.as_ref()
            && let Some(object) = document.as_object_mut()
        {
            object.insert(
                "providers".into(),
                crate::providers::capabilities(Some(registry.as_ref())),
            );
        }
        if let Some(guardrails) = document
            .get_mut("guardrails")
            .and_then(Value::as_object_mut)
        {
            guardrails.insert(
                "in_force".into(),
                serde_json::to_value(self.session.limits()).unwrap_or(Value::Null),
            );
        }
        Ok(document)
    }

    /// One tool call. Protocol errors — an unknown tool, malformed arguments —
    /// are `Err((json_rpc_code, message))`; everything else is a document.
    ///
    /// # Errors
    /// `-32602` for an unknown tool or arguments that do not parse, `-32603`
    /// for a document that will not serialize.
    pub fn call(&self, name: &str, arguments: &Value) -> std::result::Result<Call, (i64, String)> {
        let internal = |e: &dyn std::fmt::Display| (-32603, e.to_string());
        let answer = match name {
            "capabilities" => Answer::ok(self.capabilities().map_err(|e| internal(&e))?),
            "codes" => Answer::ok(
                serde_json::to_value(crate::code_catalogue_document()).map_err(|e| internal(&e))?,
            ),
            "manual" => {
                Answer::ok(crate::manual::document(&self.commands).map_err(|e| internal(&e))?)
            }
            "session" => Answer::ok(self.session.document()),
            "explain" => self.explain(arguments)?,
            "query" => self.query(arguments)?,
            "plan" => self.plan_tool(arguments)?,
            "run" => {
                let (spec, memory) = job_arguments(arguments)?;
                let providers = match self.providers_for(
                    spec.task.providers.as_ref(),
                    arguments,
                    Some(&spec),
                )? {
                    Resolved::Providers(providers) => *providers,
                    Resolved::Refused(answer) => return Ok(Call::Answer(answer)),
                };
                // Priced at what the planner will decide the job runs; the
                // run itself takes the decision again, the same way.
                let priced = if providers.planner.is_some() {
                    crate::providers::decide(&Ctx::new(), &spec, &providers)
                        .map_or_else(|_| spec.clone(), |(decided, _)| decided)
                } else {
                    spec.clone()
                };
                return match self.session.admit_run_priced(
                    &spec,
                    &priced,
                    memory,
                    self.store.is_some(),
                ) {
                    Ok(ticket) => Ok(Call::Run(Box::new(PendingRun {
                        admitted: Admitted::Job(Box::new(ticket.with_providers(providers))),
                        store: self.store.clone(),
                    }))),
                    Err(report) => Ok(Call::Answer(Answer::refusal(&report))),
                };
            }
            "graph" => return self.graph(arguments),
            "quantum" => return self.quantum(arguments),
            other => return Err((-32602, format!("unknown tool {other:?}"))),
        };
        Ok(Call::Answer(answer))
    }

    /// `plan`: the job's plan under the session, with the planner the call
    /// or the job names consulted first and its decision beside the plan.
    fn plan_tool(&self, arguments: &Value) -> std::result::Result<Answer, (i64, String)> {
        let internal = |e: &dyn std::fmt::Display| (-32603, e.to_string());
        let (spec, memory) = job_arguments(arguments)?;
        let providers =
            match self.providers_for(spec.task.providers.as_ref(), arguments, Some(&spec))? {
                Resolved::Providers(providers) => *providers,
                Resolved::Refused(answer) => return Ok(answer),
            };
        let (decided, decision) = if providers.is_empty() {
            (spec.clone(), None)
        } else {
            let ctx = Ctx::new()
                .with_memory_limit(memory.unwrap_or(self.session.limits().call_memory_bytes));
            match crate::providers::decide(&ctx, &spec, &providers) {
                Ok(decided) => decided,
                Err(error) => {
                    let failed = crate::guardrails::failed_document(&Ctx::new(), error, &spec);
                    return Ok(Answer::error(
                        serde_json::to_value(failed).map_err(|e| internal(&e))?,
                    ));
                }
            }
        };
        Ok(match self.session.plan(&decided, memory) {
            Ok(guarded) => {
                let mut document = serde_json::to_value(&guarded.plan).map_err(|e| internal(&e))?;
                if let Some(object) = document.as_object_mut() {
                    object.insert(
                        "uncertainty_report".into(),
                        serde_json::to_value(explain::uncertainty::for_plan(&guarded.plan))
                            .map_err(|e| internal(&e))?,
                    );
                    object.insert(
                        "guardrails".into(),
                        serde_json::to_value(&guarded.admission).map_err(|e| internal(&e))?,
                    );
                    if let Some(decision) = &decision {
                        object.insert(
                            "decisions".into(),
                            json!([serde_json::to_value(decision).map_err(|e| internal(&e))?]),
                        );
                    }
                }
                Answer::ok(document)
            }
            Err(Refusal::Guardrail(report)) => Answer::refusal(&report),
            Err(Refusal::Engine(error)) => {
                let failed = crate::guardrails::failed_document(&Ctx::new(), error, &spec);
                Answer::error(serde_json::to_value(failed).map_err(|e| internal(&e))?)
            }
        })
    }

    /// `graph`: a workflow graph given whole or read back from the session's
    /// store by id, priced or run under the guardrails. Like `query`, the
    /// store is the operator's (`serve --store`), never a path in the call.
    fn graph(&self, arguments: &Value) -> std::result::Result<Call, (i64, String)> {
        let internal = |e: serde_json::Error| (-32603, e.to_string());
        let request = graph_arguments(arguments)?;
        let spec = match request.source {
            GraphSource::Document(spec) => *spec,
            GraphSource::Recorded(id) => {
                let Some(path) = self.store.as_ref() else {
                    return Ok(Call::Answer(Self::no_store(
                        "run a recorded graph from one",
                    )));
                };
                match crate::store::SqliteStore::open(path)
                    .and_then(|store| crate::graph::recorded(&store, &id))
                {
                    Ok(spec) => spec,
                    Err(error) => return Ok(Call::Answer(error_document(&error))),
                }
            }
        };
        if request.plan {
            return Ok(Call::Answer(
                match self.session.plan_graph(&spec, request.memory) {
                    Ok(plan) => Answer::ok(serde_json::to_value(&plan).map_err(internal)?),
                    Err(Refusal::Guardrail(report)) => Answer::refusal(&report),
                    Err(Refusal::Engine(error)) => error_document(&error),
                },
            ));
        }
        Ok(
            match self
                .session
                .admit_graph(&spec, request.memory, self.store.is_some())
            {
                Ok(ticket) => Call::Run(Box::new(PendingRun {
                    admitted: Admitted::Graph(Box::new(ticket)),
                    store: self.store.clone(),
                })),
                Err(Refusal::Guardrail(report)) => Call::Answer(Answer::refusal(&report)),
                Err(Refusal::Engine(error)) => Call::Answer(error_document(&error)),
            },
        )
    }

    /// `quantum`: one quantum document — compile, simulate, convert,
    /// prepare, estimate, solve, cost, embed, import a hardware result —
    /// run under the guardrails and recorded in the session's store, where
    /// `query` (with `quantum: true`) lists it and `explain` finds it by id.
    fn quantum(&self, arguments: &Value) -> std::result::Result<Call, (i64, String)> {
        let document = arguments.get("request").ok_or((
            -32602,
            "the quantum tool needs a `request` document (qemicore.quantum-request/1)".to_owned(),
        ))?;
        let request =
            crate::quantum::parse(&document.to_string()).map_err(|e| (-32602, e.to_string()))?;
        let memory = memory_argument(arguments)?;
        let overlap = match &request.task {
            crate::quantum::Task::Prepare(prepare) => {
                prepare.overlap.as_ref().and_then(|o| o.provider.clone())
            }
            _ => None,
        };
        let names = qemicore_common::schema::providers::ProvidersSpec {
            overlap,
            ..Default::default()
        };
        let providers = match self.providers_for(Some(&names), &json!({}), None)? {
            Resolved::Providers(providers) => *providers,
            Resolved::Refused(answer) => return Ok(Call::Answer(answer)),
        };
        Ok(
            match self.session.admit_document(memory, self.store.is_some()) {
                Ok(ticket) => Call::Run(Box::new(PendingRun {
                    admitted: Admitted::Quantum(Box::new(QuantumRun {
                        ticket,
                        request,
                        providers,
                    })),
                    store: self.store.clone(),
                })),
                Err(report) => Call::Answer(Answer::refusal(&report)),
            },
        )
    }

    fn no_store(what: &str) -> Answer {
        Answer::error(json!({
            "error": format!("this session has no store; start `qemicore serve --store <file.qdb>` to {what}")
        }))
    }

    fn explain(&self, arguments: &Value) -> std::result::Result<Answer, (i64, String)> {
        let internal = |e: serde_json::Error| (-32603, e.to_string());
        if let Some(run_id) = arguments.get("run_id").and_then(Value::as_str) {
            let Some(path) = self.store.as_ref() else {
                return Ok(Self::no_store("explain a run from one"));
            };
            return Ok(match explain::explain_run(path, run_id) {
                Ok(Some(explained)) => {
                    Answer::ok(serde_json::to_value(&explained).map_err(internal)?)
                }
                Ok(None) if let Ok(Some(document)) = crate::quantum::store::find(path, run_id) => {
                    Answer::ok(quantum_explanation(&document))
                }
                Ok(None) => Answer::error(json!({
                    "error": format!("no finished calculation with run id {run_id:?} in the session's store; `query` lists them")
                })),
                Err(error) => Answer::error(json!({"error": error.to_string()})),
            });
        }
        let code = arguments
            .get("code")
            .and_then(Value::as_str)
            .ok_or((-32602, "explain needs a `code` or a `run_id`".to_owned()))?;
        Ok(match explain::explain_code(code) {
            Some(explained) => Answer::ok(serde_json::to_value(&explained).map_err(internal)?),
            None => Answer::error(json!({
                "error": format!("unknown code {code:?}; `codes`, `capabilities` and `manual` list them")
            })),
        })
    }

    /// `query` reads the session's own store and nothing else. A `db`
    /// argument would let a caller name any path on the machine — a
    /// filesystem read primitive dressed as a chemistry tool; the operator
    /// chooses the file with `serve --store`.
    fn query(&self, arguments: &Value) -> std::result::Result<Answer, (i64, String)> {
        let Some(path) = self.store.as_ref() else {
            return Ok(Self::no_store("query one"));
        };
        if let Some(flag) = arguments.get("quantum") {
            return quantum_query(path, flag, arguments);
        }
        let request = crate::query::request_from_arguments(arguments)
            .map_err(|e| (-32602, format!("query arguments: {e}")))?;
        Ok(match crate::query::query(path, &request) {
            Ok(rows) => Answer::ok(json!({"results": rows, "count": rows.len()})),
            Err(error) => Answer::error(json!({"error": error.to_string()})),
        })
    }

    /// The `initialize` result for a requested protocol revision.
    #[must_use]
    pub fn initialize(params: &Value) -> Value {
        let requested = params
            .get("protocolVersion")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let version = PROTOCOL_VERSIONS
            .iter()
            .find(|v| **v == requested)
            .unwrap_or(&PROTOCOL_VERSIONS[0]);
        json!({
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": {"name": "qemicore", "version": env!("CARGO_PKG_VERSION")},
            "instructions": INSTRUCTIONS
        })
    }

    /// Answer one JSON-RPC message synchronously — a `run` executes inline,
    /// on a context the surface builds. `None` for a notification.
    #[must_use]
    pub fn handle(&self, message: &Value) -> Option<Value> {
        let id = message.get("id").cloned()?;
        let Some(method) = message.get("method").and_then(Value::as_str) else {
            return Some(error_response(&id, -32600, "invalid request: no method"));
        };
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        let result = match method {
            "initialize" => Ok(Self::initialize(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": tools()})),
            "tools/call" => self.tools_call(&params),
            _ => Err((-32601, format!("method not found: {method}"))),
        };
        Some(match result {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err((code, text)) => error_response(&id, code, &text),
        })
    }

    fn tools_call(&self, params: &Value) -> std::result::Result<Value, (i64, String)> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or((-32602, "tools/call needs a name".to_owned()))?;
        let arguments = params.get("arguments").cloned().unwrap_or(json!({}));
        let permit = match self.admit() {
            Ok(permit) => permit,
            Err(refusal) => return Ok(refusal.content()),
        };
        let answer = match self.call(name, &arguments)? {
            Call::Answer(answer) => answer,
            Call::Run(run) => {
                let ctx = run.context();
                run.execute(&ctx)
            }
        };
        drop(permit);
        Ok(answer.content())
    }
}

/// The schema of the `explain` answer for a stored quantum result.
pub const QUANTUM_EXPLANATION_SCHEMA: &str = "qemicore.explain-quantum/1";

/// What `explain` answers for a quantum result: what it is, by its id, and
/// the stored document itself.
fn quantum_explanation(document: &Value) -> Value {
    let hash = document
        .get("content_hash")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    json!({
        "schema": QUANTUM_EXPLANATION_SCHEMA,
        "run_id": crate::quantum::store::short(&hash),
        "content_hash": hash,
        "verb": document.pointer("/identity/task/verb").cloned().unwrap_or(Value::Null),
        "status": document.get("status").cloned().unwrap_or(Value::Null),
        "error_code": document.get("error_code").cloned().unwrap_or(Value::Null),
        "decisions": document.get("decisions").cloned().unwrap_or_else(|| json!([])),
        "stored": document,
    })
}

/// `query` with `quantum: true`: the quantum results in the store, newest
/// first, with `limit` the one other argument it takes.
fn quantum_query(
    path: &std::path::Path,
    flag: &Value,
    arguments: &Value,
) -> std::result::Result<Answer, (i64, String)> {
    if flag != &Value::Bool(true) {
        return Err((-32602, format!("quantum wants true, got {flag}")));
    }
    if let Some(other) = arguments
        .as_object()
        .and_then(|o| o.keys().find(|k| *k != "quantum" && *k != "limit"))
    {
        return Err((
            -32602,
            format!("a quantum query takes `limit` and nothing else, not {other:?}"),
        ));
    }
    let limit = match arguments.get("limit") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or((-32602, format!("limit wants a count, got {value}")))?,
        ),
    };
    Ok(match crate::quantum::store::list(path, limit) {
        Ok(rows) => Answer::ok(json!({"results": rows, "count": rows.len()})),
        Err(error) => Answer::error(json!({"error": error.to_string()})),
    })
}

/// The `planner` argument of `plan` and `run`: an outside agent's proposed
/// level, its identity and its model card.
fn planner_argument(
    arguments: &Value,
) -> std::result::Result<Option<Named<dyn crate::planner::WorkflowPlanner>>, (i64, String)> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Provider {
        id: String,
        version: String,
        #[serde(default)]
        model_card: Option<qemicore_common::provenance::model_card::ModelCard>,
    }
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Argument {
        provider: Provider,
        proposal: crate::planner::Proposal,
    }
    let Some(value) = arguments.get("planner").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let argument: Argument =
        serde_json::from_value(value.clone()).map_err(|e| (-32602, format!("planner: {e}")))?;
    let model_card = argument
        .provider
        .model_card
        .as_ref()
        .map(qemicore_common::provenance::model_card::ModelCard::reference)
        .transpose()
        .map_err(|e| (-32602, format!("planner.provider.model_card: {e}")))?;
    let identity = qemicore_common::provenance::record::ProviderIdentity {
        id: argument.provider.id,
        version: argument.provider.version,
        kind: qemicore_common::provenance::record::ProviderKind::External,
        model_card,
    };
    let name = crate::providers::external_name(&identity);
    let planner: Arc<dyn crate::planner::WorkflowPlanner> =
        Arc::new(crate::planner::Proposed::new(identity, argument.proposal));
    Named::new(name, planner)
        .map(Some)
        .map_err(|e| (-32602, format!("planner.provider: {e}")))
}

/// A JSON-RPC error response.
#[must_use]
pub fn error_response(id: &Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

/// The job and the memory request of a `plan` or `run` call.
fn job_arguments(arguments: &Value) -> std::result::Result<(JobSpec, Option<u64>), (i64, String)> {
    let job = arguments
        .get("job")
        .ok_or((-32602, "the tool needs a `job` document".to_owned()))?;
    let spec = JobSpec::from_json(&job.to_string()).map_err(|e| (-32602, e.to_string()))?;
    let memory = memory_argument(arguments)?;
    Ok((spec, memory))
}

/// The memory request of a call that runs something: `memory_gib`, in bytes.
fn memory_argument(arguments: &Value) -> std::result::Result<Option<u64>, (i64, String)> {
    let memory = match arguments.get("memory_gib") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .filter(|gib| *gib >= 1)
                .and_then(|gib| gib.checked_mul(1 << 30))
                .ok_or((
                    -32602,
                    format!("memory_gib wants a positive integer, got {value}"),
                ))?,
        ),
    };
    Ok(memory)
}

/// Where a `graph` call's document comes from.
enum GraphSource {
    /// Given in the call.
    Document(Box<GraphSpec>),
    /// Recorded in the session's store, by id or full hash.
    Recorded(String),
}

/// A `graph` call's arguments.
struct GraphRequest {
    source: GraphSource,
    plan: bool,
    memory: Option<u64>,
}

/// The arguments of a `graph` call: exactly one of `graph` and `id`, and the
/// optional `plan` and `memory_gib`.
fn graph_arguments(arguments: &Value) -> std::result::Result<GraphRequest, (i64, String)> {
    let source = match (arguments.get("graph"), arguments.get("id")) {
        (Some(document), None) => GraphSource::Document(Box::new(
            GraphSpec::from_json(&document.to_string()).map_err(|e| (-32602, e.to_string()))?,
        )),
        (None, Some(id)) => GraphSource::Recorded(
            id.as_str()
                .filter(|id| !id.is_empty())
                .ok_or((-32602, format!("id wants a graph id, got {id}")))?
                .to_owned(),
        ),
        (Some(_), Some(_)) => {
            return Err((
                -32602,
                "the graph tool takes a `graph` document or the `id` of a recorded one, not both"
                    .to_owned(),
            ));
        }
        (None, None) => {
            return Err((
                -32602,
                "the graph tool needs a `graph` document or the `id` of a graph recorded in the \
                 session's store"
                    .to_owned(),
            ));
        }
    };
    let plan = match arguments.get("plan") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(plan)) => *plan,
        Some(other) => return Err((-32602, format!("plan wants true or false, got {other}"))),
    };
    let memory = memory_argument(arguments)?;
    Ok(GraphRequest {
        source,
        plan,
        memory,
    })
}

/// The tools, as `tools/list` reports them.
#[must_use]
pub fn tools() -> Value {
    let job = json!({
        "type": "object",
        "description": "a job document, the same JSON `qemicore run --request` reads"
    });
    let memory = json!({"type": "integer", "minimum": 1, "description": "memory ceiling for this call in GiB; refused above the session's ceiling"});
    let planner = json!({
        "type": "object",
        "description": "an outside planner's proposal: the level you would run the job at, judged against the deterministic plan by the engine's never-worse check — accepted and run, or refused with the contract's level run in its place — and recorded with your identity and model card in `decisions`. A provider without a model card is not consulted. Its name, external:<id>@<version>, enters the job's identity.",
        "properties": {
            "provider": {"type": "object", "properties": {
                "id": {"type": "string"},
                "version": {"type": "string"},
                "model_card": {"type": "object", "description": "a qemicore.model-card.general/1 document"}
            }, "required": ["id", "version"]},
            "proposal": {"type": "object", "properties": {
                "method": {"type": "string"},
                "basis": {"type": "string"},
                "functional": {"type": "string"}
            }, "required": ["method", "basis"]}
        },
        "required": ["provider", "proposal"]
    });
    let mut query_schema = crate::query::arguments_schema();
    if let Some(properties) = query_schema
        .get_mut("properties")
        .and_then(Value::as_object_mut)
    {
        properties.insert(
            "quantum".into(),
            json!({"type": "boolean", "description": "list the quantum results in the store (the `quantum` tool's) instead: id, content hash, verb, status; takes `limit` and nothing else"}),
        );
    }
    json!([
        {
            "name": "capabilities",
            "description": "The engine as data: methods with parameters, defaults and ranges, properties, basis sets, Fock builds, the accuracy ladder's calibrated figures, error codes and which carry remediations, schema ids, and the guardrails with their defaults and the ceilings in force for this session.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "codes",
            "description": "The stable error-code catalogue with exit codes and meanings.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "manual",
            "description": "The structured manual: every command and tool with its arguments, every job field with its type, default and documentation, every property and method with its limits, every error, warning and guardrail code with its meaning, conditions and way through.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "session",
            "description": "This session's guardrail ceilings and what it has used of them: requests, calls in flight, jobs, run seconds, store bytes, refusals by code.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "plan",
            "description": "What a job would run without running it: run id, canonical spec, level and rationale, contract accounting, calibration applicability, basis size, memory verdict, predicted cost, an `uncertainty_report` (the dominant term with its share and what would reduce it, and the out-of-distribution verdict, as the result will give them) and `guardrails` (whether this session would admit the run now, and the refusal it would get). Nominal benchmark coverage is not certified job coverage. A refusal comes back as a failed result document with remediations.",
            "inputSchema": {"type": "object", "properties": {"job": job, "memory_gib": memory, "planner": planner}, "required": ["job"]}
        },
        {
            "name": "run",
            "x-progress": "send `_meta.progressToken` on the request to receive `notifications/progress` while the job runs; `notifications/cancelled` with the request's id cancels it, and the response is the CANCELLED result document",
            "description": "Run a job under the session's guardrails and return its result document with an `uncertainty_report` (dominant term, shares, ways to reduce it, out-of-distribution verdict) and, when a guardrail acted, a `guardrail` report. Refused before computing when the plan prices it above the remaining wall-time ceiling or it does not fit the memory ceiling, or when the session's jobs, store bytes or rate are spent (a typed guardrail report with remediation); cancelled with a complete CANCELLED result marked cancelled_by_guardrail at the wall-time ceiling otherwise.",
            "inputSchema": {"type": "object", "properties": {"job": job, "memory_gib": memory, "planner": planner}, "required": ["job"]}
        },
        {
            "name": "graph",
            "x-progress": "as for `run`: `_meta.progressToken` for `notifications/progress` while the graph runs, `notifications/cancelled` with the request's id to cancel it — the answer is then the graph's document with the steps not reached blocked by [cancelled]",
            "description": "Run a workflow graph — [[step]] jobs that read each other's results (a structure from an optimize, saddle or irc step, species from frequencies steps, an active space), a [network] of species and reactions, the [stationary] barrier workflow or the [vibronic] band — and return the graph's result document, the same one `qemicore graph` prints: every step with its run id, status, level, energy and job, the order, the dependencies, and what the network or workflow derived. Give the document as `graph` (the JSON `qemicore graph` reads), or the `id` of a graph recorded in the session's store to run it again from the store alone (`serve --store`; every step that succeeded is a cache hit). `plan: true` prices the steps without running them, as `qemicore graph --plan`. Under the session's guardrails: every step is a job against the job ceiling, the plan's summed step predictions are refused above the remaining wall-time ceiling and the run is cancelled at it otherwise, the largest step must fit the memory ceiling, and step and graph documents are metered against the store's growth; a refusal is a typed guardrail report, a graph the engine refuses an `error` document.",
            "inputSchema": {"type": "object", "properties": {
                "graph": {"type": "object", "description": "a graph document, the same JSON `qemicore graph` reads"},
                "id": {"type": "string", "description": "a graph recorded in the session's store, by the id `graph` and `query --graphs` report or its full hash"},
                "plan": {"type": "boolean", "description": "price the steps without running them"},
                "memory_gib": memory
            }}
        },
        {
            "name": "query",
            "description": "Finished results out of the session's store, filtered on the queryable columns — level, method, basis, formula, experiment, outcome, the dominant error term, the confidence basis, the total error itself, a result block that must be present, and the store's insertion sequence — so \"every result below 1 kcal/mol in experiment X\" is a filter rather than a parsing script. Each row carries its error terms and its sequence. Needs `serve --store`.",
            "inputSchema": query_schema
        },
        {
            "name": "explain",
            "description": "One of two things explained. A `code` (error, warning or guardrail): its meaning, the conditions that raise it, its exit code, and the way through. A `run_id`: a finished calculation in the session's store — what was asked, what ran, why that level, what was refused or warned with the ways through, the budget with its dominant term and applicability verdict, and the stored document.",
            "inputSchema": {"type": "object", "properties": {
                "code": {"type": "string", "description": "a code such as TARGET_UNREACHABLE, CALIBRATION_OUT_OF_DOMAIN or GUARDRAIL_RATE"},
                "run_id": {"type": "string", "description": "a run id as `run` and `query` report it, or the full content hash"}
            }}
        },
        {
            "name": "quantum",
            "x-progress": "`notifications/cancelled` with the request's id cancels it; the answer is then the request's CANCELLED result",
            "description": "Run one quantum document (the qemicore.quantum-request/1 JSON `qemicore circuit`, `simulate`, `convert`, `prepare`, `estimate`, `solve`, `cost`, `embed`, `import-results` and `measurement-programs` read): compile a circuit from a Hamiltonian, simulate one, convert formats, prepare an initial state with its overlap analysis (`overlap.provider` names an overlap estimator, recorded in `decisions`), estimate its properties, solve for its energy, write the grouped measurement and calibration programs of a Hamiltonian, or read hardware results back against their programs (readout-mitigated on request, one program or one Hamiltonian over several documents). The answer is the qemicore.quantum-result/1 document; its id is the first eight hex digits of `content_hash`. One job against the session's ceilings, its time enforced by cancellation; recorded in the session's store, where `query` with `quantum: true` lists it and `explain` with its id finds it.",
            "inputSchema": {"type": "object", "properties": {
                "request": {"type": "object", "description": "a qemicore.quantum-request/1 document: {schema, task: {verb, ...}}"},
                "memory_gib": memory
            }, "required": ["request"]}
        }
    ])
}
