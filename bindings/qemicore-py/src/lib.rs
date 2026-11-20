//! Python bindings.
//!
//! Two properties are contractual, and both are tested rather than asserted in
//! prose:
//!
//! 1. **The module imports in an environment with no quantum frameworks
//!    installed**. Qemicore's independence from Qiskit, Cirq and
//!    PennyLane is a claim about what a user must install, so the check is that
//!    `import qemicore` works in a bare interpreter — which is what
//!    `python/tests/test_bindings.py` does.
//! 2. **An extension trait is implementable from Python.** [`ProgressSink`] is
//!    the first: a caller passes any Python callable and the engine calls it
//!    during the calculation. That is the pattern PySCF grew its ecosystem
//!    on, and the interesting direction across the boundary — Python calling
//!    Rust is easy, Rust calling Python is the part that has to be designed.
//!    The adaptive decision sites follow it in [`providers`]: an
//!    initial guess, an active-space selector, a workflow planner, an overlap
//!    estimator and an error estimator, each implementable by a Python object
//!    that carries a model card, each run behind the engine's never-worse
//!    boundary and returned with its decision record.
//!
//! The agent surface's library operations — `capabilities`, `plan`, `query`,
//! `explain` — are in [`surface`], each the workflow's own function.
//!
//! # Why the surface is JSON in, JSON out
//!
//! `JobSpec` and `CalcResult` are serde types with versioned schemas, and
//! the schema is the contract. A hand-written typed Python API would be a
//! second, unversioned definition of the same documents, drifting from the
//! first every time a field is added — the exact failure the method-card gate
//! exists to prevent elsewhere in this workspace.
//!
//! So [`run`] takes a dict (or a JSON string) and returns a dict. A Python
//! caller gets ordinary Python data with no wrapper classes to learn, and the
//! schema stays the single definition.
//!
//! The typed façade lives in the Python layer, generated from the schema:
//! `qemicore.models`, written by `tools/py-models-gen` from the JSON Schema
//! that `schemars` derives from these same serde types. It crosses this
//! boundary as JSON text like everything else, and the only functions added
//! for it here are the report renderers ([`render_markdown`] and the graph
//! pair), so a model's notebook display is the CLI's report, rendered by the
//! CLI's code, rather than a second renderer in Python.
//!
//! # What is not here
//!
//! - **`FockContribution` from Python**, refused; [`providers`] says why.
//! - **The served surface's session** (guardrails, rate limits): a library
//!   caller is the operator; `qemicore serve` is where an untrusted caller
//!   is metered.
//! - **The agent tool interface** named in `pyproject.toml` as an extra: the
//!   served MCP surface is `qemicore serve`, and [`surface`] exposes its
//!   operations as functions. The ASE calculator shim is Python-side
//!   (`qemicore.ase`), because ASE is LGPL and is never linked into the Rust
//!   core.

mod providers;
mod surface;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use qemicore::common::ctx::{Ctx, Progress, ProgressSink};
use qemicore::common::report::markdown;
use qemicore::common::schema::graph::{GraphPlan, GraphResult};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use std::path::PathBuf;
use std::sync::Arc;

/// Bridges the engine's progress events to a Python callable.
///
/// This is the extension point. The engine holds a `dyn ProgressSink` and never
/// knows the implementation is on the other side of an FFI boundary.
///
/// The GIL is acquired per event rather than held across the calculation, which
/// is the only correct choice: holding it would block every other Python thread
/// for the duration of an SCF, and the events are emitted from the serial spine
/// so there is no contention to amortize.
///
/// A callback that raises is **not** allowed to fail the calculation. A
/// progress handler is telemetry, and a converged result thrown away because a
/// user's print statement raised would be a poor trade; the exception is
/// cleared and the run continues. This mirrors the reasoning in
/// `qemicore_common::report::jsonl`, where rendering an event cannot fail
/// either.
struct PyProgress {
    callback: Py<PyAny>,
}

impl ProgressSink for PyProgress {
    fn emit(&self, progress: &Progress) {
        Python::with_gil(|py| {
            let event = PyDict::new(py);
            let _ = event.set_item("stage", &progress.stage);
            if let Some(i) = progress.iteration {
                let _ = event.set_item("iteration", i);
            }
            if let Some(v) = progress.value.filter(|v| v.is_finite()) {
                let _ = event.set_item("value", v);
            }
            if let Some(f) = progress.fraction.filter(|f| f.is_finite()) {
                let _ = event.set_item("fraction", f);
            }
            if let Err(error) = self.callback.call1(py, (event,)) {
                // Cleared, not propagated. See the type docs.
                error.restore(py);
                PyErr::fetch(py);
            }
        });
    }
}

/// Run one job.
///
/// `spec` is the job document, as a `dict` or as a JSON string. The result
/// is returned as a `dict` with the same shape `result.json` has.
///
/// `progress` is an optional callable receiving one `dict` per progress event.
///
/// `store` is an optional path to a result store (`.qdb`), as `qemicore run
/// --db` takes: the job is answered from it when it holds the same request,
/// and recorded in it otherwise, so `query` and `explain` can find it by run
/// id later. The file is created when it does not exist.
///
/// A calculation that fails for a chemical or input reason returns a result
/// whose `status` is `"fail"` and whose `error` block names the code — it does
/// **not** raise. That is the contract: a refusal is a result, and a
/// caller sweeping ten thousand structures should not have to wrap each one in
/// a `try`. Only a failure to produce a document at all raises.
#[pyfunction]
#[pyo3(signature = (spec, progress = None, store = None))]
pub(crate) fn run(
    py: Python<'_>,
    spec: &Bound<'_, PyAny>,
    progress: Option<Py<PyAny>>,
    store: Option<PathBuf>,
) -> PyResult<PyObject> {
    run_providers(py, spec, progress, store, None)
}

/// [`run`] with `injected` providers deciding the job's adaptive steps, on
/// top of those the job names in `task.providers` (resolved by the
/// `qemicore` facade's registry: `"learned:v3"` at the guess, `"learned:v1"`
/// at the planner).
pub(crate) fn run_providers(
    py: Python<'_>,
    spec: &Bound<'_, PyAny>,
    progress: Option<Py<PyAny>>,
    store: Option<PathBuf>,
    injected: Option<qemicore::workflow::Providers>,
) -> PyResult<PyObject> {
    let text = document_text(py, spec)?;

    let spec = JobSpec::from_json(&text).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let mut ctx = Ctx::new();
    if let Some(callback) = progress {
        ctx = ctx.with_progress(Arc::new(PyProgress { callback }));
    }

    // `allow_threads` releases the GIL for the calculation, so a Python thread
    // is not frozen for the duration of an SCF. `PyProgress` reacquires it per
    // event, which is why it must not be held here; a Python provider
    // reacquires it per decision likewise.
    let result = py.allow_threads(|| {
        let named = qemicore::providers::resolve(&ctx, &spec)?;
        let providers = match injected {
            Some(injected) => named.merged(injected),
            None => named,
        };
        match &store {
            None => qemicore::workflow::execute_with(&ctx, &spec, &providers),
            Some(path) => {
                let mut store = qemicore::workflow::store::SqliteStore::open(path)?;
                qemicore::workflow::store::execute_cached_providers(
                    &ctx,
                    &spec,
                    Some(&mut store),
                    &providers,
                )
            }
        }
    });

    let document = match result {
        Ok(result) => result,
        Err(error) => {
            // A refusal before the run id exists is a failed document, as
            // `qemicore run` writes: the code and the way through reach the
            // caller as data rather than as an exception's message.
            let remediation = qemicore::workflow::remediation::for_error(&error, &spec);
            let mut failed = CalcResult::failed(
                qemicore::workflow::run_info(&ctx, "unknown", 0.0),
                String::new(),
                error,
            );
            failed.remediation = remediation;
            failed
        }
    };

    let text = document
        .to_json()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let json = py.import("json")?;
    Ok(json.call_method1("loads", (text,))?.unbind())
}

/// The engine version, which is the same string `qemicore about` prints.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// The published error-code catalogue, as a list of dicts.
///
/// Exposed because a Python caller sweeping structures needs to branch on
/// failure class, and the alternative is pattern-matching messages — the exact
/// thing the catalogue exists to make unnecessary.
#[pyfunction]
fn error_codes(py: Python<'_>) -> PyResult<PyObject> {
    let document = qemicore::workflow::code_catalogue_document();
    let text = serde_json::to_string(&document)
        .map_err(|e| PyRuntimeError::new_err(format!("cannot render the catalogue: {e}")))?;
    let json = py.import("json")?;
    Ok(json.call_method1("loads", (text,))?.unbind())
}

/// Accept a document as JSON text or as a `dict`, returning the text.
pub(crate) fn document_text(py: Python<'_>, document: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(text) = document.downcast::<PyString>() {
        return Ok(text.to_string());
    }
    let json = py.import("json")?;
    json.call_method1("dumps", (document,))?.extract::<String>()
}

/// Render a result document as the Markdown report `qemicore run --report`
/// writes, by the same function.
///
/// `result` is a `result.json` document, as JSON text or a `dict`. A document
/// that is not a result raises `ValueError`; nothing is rendered from a
/// document the engine could not have written.
#[pyfunction]
fn render_markdown(py: Python<'_>, result: &Bound<'_, PyAny>) -> PyResult<String> {
    let text = document_text(py, result)?;
    let result = CalcResult::from_json(&text).map_err(|e| PyValueError::new_err(e.to_string()))?;
    markdown::render(&result).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Render a graph result as the Markdown report `qemicore graph --report`
/// writes, by the same function.
#[pyfunction]
fn render_graph_markdown(py: Python<'_>, result: &Bound<'_, PyAny>) -> PyResult<String> {
    let text = document_text(py, result)?;
    let result = GraphResult::from_json(&text).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(markdown::graph::render(&result))
}

/// Render a graph plan (`qemicore graph --plan`) as Markdown.
#[pyfunction]
fn render_graph_plan_markdown(py: Python<'_>, plan: &Bound<'_, PyAny>) -> PyResult<String> {
    let text = document_text(py, plan)?;
    let plan: GraphPlan = serde_json::from_str(&text)
        .map_err(|e| PyValueError::new_err(format!("malformed graph plan JSON: {e}")))?;
    Ok(markdown::graph::render_plan(&plan))
}

/// The compiled module.
#[pymodule]
fn _qemicore(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(run, module)?)?;
    module.add_function(wrap_pyfunction!(version, module)?)?;
    module.add_function(wrap_pyfunction!(error_codes, module)?)?;
    module.add_function(wrap_pyfunction!(render_markdown, module)?)?;
    module.add_function(wrap_pyfunction!(render_graph_markdown, module)?)?;
    module.add_function(wrap_pyfunction!(render_graph_plan_markdown, module)?)?;
    module.add_function(wrap_pyfunction!(surface::capabilities, module)?)?;
    module.add_function(wrap_pyfunction!(surface::plan, module)?)?;
    module.add_function(wrap_pyfunction!(surface::query, module)?)?;
    module.add_function(wrap_pyfunction!(surface::explain, module)?)?;
    module.add_function(wrap_pyfunction!(surface::tools, module)?)?;
    module.add_function(wrap_pyfunction!(surface::unit_constants, module)?)?;
    module.add_function(wrap_pyfunction!(providers::decide_initial_guess, module)?)?;
    module.add_function(wrap_pyfunction!(providers::decide_active_space, module)?)?;
    module.add_function(wrap_pyfunction!(providers::decide_plan, module)?)?;
    module.add_function(wrap_pyfunction!(providers::decide_overlap, module)?)?;
    module.add_function(wrap_pyfunction!(providers::decide_error_estimate, module)?)?;
    module.add_function(wrap_pyfunction!(providers::run_with_providers, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
